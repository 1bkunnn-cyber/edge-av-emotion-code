"""Validated, immutable token artifacts with explicit split/backend provenance."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch.utils.data import Dataset

SCHEMA = 1
MODES = {'both': (1, 1), 'audio': (1, 0), 'video': (0, 1)}
SIMULATOR = 'thinker_venus_c_simulator'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def new_directory(path: Path) -> Path:
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def actor_id(clip_id: str) -> int:
    try:
        actor = int(clip_id.split('-')[-1])
    except ValueError as exc:
        raise ValueError('Expected RAVDESS clip ID ending in actor number') from exc
    if not 1 <= actor <= 24:
        raise ValueError('Actor outside RAVDESS range')
    return actor


def validate_rows(rows: list[dict]) -> None:
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicate clip IDs')
    actors: dict[int, str] = {}
    for row in rows:
        if row['subset'] not in ('training', 'validation', 'testing') or not 0 <= row['label'] < 8:
            raise ValueError('Invalid split or label')
        actor = actor_id(row['id'])
        if actor in actors and actors[actor] != row['subset']:
            raise ValueError('Actor leakage across splits')
        actors[actor] = row['subset']


def write_tokens(path: Path, audio: np.ndarray, video: np.ndarray,
                 rows: list[dict], provenance: dict) -> None:
    validate_rows(rows)
    for name, array, shape in [('audio', audio, (len(rows), 10, 64)),
                               ('video', video, (len(rows), 3, 64))]:
        if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f'Invalid {name} tokens')
    path.mkdir(parents=True, exist_ok=False)
    np.save(path/'audio.npy', audio, allow_pickle=False)
    np.save(path/'video.npy', video, allow_pickle=False)
    write_json(path/'manifest.json', dict(schema=SCHEMA, complete=True, rows=rows,
               provenance=provenance, files={n: sha256(path/n) for n in ('audio.npy', 'video.npy')}))


class Tokens(Dataset):
    def __init__(self, path: Path, subset: str, *, allow_test: bool = False):
        if subset == 'testing' and not allow_test:
            raise ValueError('Testing is locked; explicit frozen evaluation required')
        if subset not in ('training', 'validation', 'testing'):
            raise ValueError('Unknown split')
        self.path = path.resolve()
        self.manifest = read_json(self.path/'manifest.json')
        if self.manifest.get('schema') != SCHEMA or not self.manifest.get('complete'):
            raise ValueError('Incomplete or unsupported token cache')
        all_rows = self.manifest['rows']
        validate_rows(all_rows)
        for name in ('audio.npy', 'video.npy'):
            if sha256(self.path/name) != self.manifest['files'][name]:
                raise ValueError('Token integrity mismatch: ' + name)
        self.audio = np.load(self.path/'audio.npy', mmap_mode='r', allow_pickle=False)
        self.video = np.load(self.path/'video.npy', mmap_mode='r', allow_pickle=False)
        if self.audio.shape != (len(all_rows), 10, 64) or self.video.shape != (len(all_rows), 3, 64):
            raise ValueError('Token shape mismatch')
        if self.audio.dtype != np.float32 or self.video.dtype != np.float32:
            raise ValueError('Tokens must be float32 dequantized values')
        if not np.isfinite(self.audio).all() or not np.isfinite(self.video).all():
            raise ValueError('Nonfinite token cache')
        self.indices = [i for i, r in enumerate(all_rows) if r['subset'] == subset]
        self.rows = [all_rows[i] for i in self.indices]
        self.subset = subset
        if not self.rows:
            raise ValueError('Token cache has no rows for ' + subset)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        i = self.indices[index]
        return torch.from_numpy(self.audio[i].copy()), torch.from_numpy(self.video[i].copy()), self.rows[index]['label']


def training_pair(train: Tokens, validation: Tokens, *, smoke_test: bool = False) -> None:
    if (train.subset, validation.subset) != ('training', 'validation'):
        raise ValueError('Training requires training/validation splits')
    for dataset in (train, validation):
        if any(row['subset'] == 'testing' for row in dataset.manifest['rows']):
            raise ValueError('Training token caches must exclude testing rows')
        p = dataset.manifest['provenance']
        if p.get('backend') != SIMULATOR and not (smoke_test and p.get('backend') == 'synthetic'):
            raise ValueError('Production adaptation requires real C-simulator tokens')
    for key in ('checkpoint_sha256', 'encoder_sha256'):
        if not train.manifest['provenance'].get(key) or train.manifest['provenance'].get(key) != validation.manifest['provenance'].get(key):
            raise ValueError('Mismatched token provenance: ' + key)
    if {actor_id(r['id']) for r in train.rows} & {actor_id(r['id']) for r in validation.rows}:
        raise ValueError('Actor leakage')
