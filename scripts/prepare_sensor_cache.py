"""Build sensor-only Stage7/8 cache from prepared RAVDESS WAVs and face crops.

Annotations: face_crop.npy;audio.wav;label_1_to_8;training_or_validation_or_testing
Face arrays must contain the upstream 15 BGR crops [15,224,224,3]. Testing rows
are discarded before opening sensor files. No teacher or pretrained model is used.
"""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def normalize_audio(raw, mean, std):
    if raw.shape[-2:] != (10, 156) or mean.shape != (10,) or std.shape != (10,):
        raise ValueError('Expected MFCC [N,10,156] and ten training statistics')
    if not all(np.isfinite(x).all() for x in (raw, mean, std)) or np.any(std <= 0):
        raise ValueError('Nonfinite audio or invalid standard deviation')
    normalized = np.clip((raw - mean[None, :, None]) / (4 * std[None, :, None]), -1, 1).astype(np.float32)
    return np.pad(normalized[:, None], ((0, 0), (0, 0), (0, 0), (0, 4)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cc', default='gcc')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory')
    import cv2
    import librosa
    annotations = args.annotations.resolve()
    selected, rows = [], []
    for line in annotations.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        face, wav, label, subset = line.split(';')
        if subset == 'testing':
            continue
        if subset not in ('training', 'validation'):
            raise ValueError(f'Unknown split: {subset}')
        face, wav = Path(face), Path(wav)
        face = face if face.is_absolute() else annotations.parent / face
        wav = wav if wav.is_absolute() else annotations.parent / wav
        rows.append(dict(id=face.name.removesuffix('_facecroppad.npy'), label=int(label)-1, subset=subset))
        selected.append((face, wav))
    if len(rows) != 1175 or sum(r['subset'] == 'training' for r in rows) != 936 or sum(r['subset'] == 'validation' for r in rows) != 239:
        raise ValueError('Archived protocol requires 936 training / 239 validation clips; supply the frozen inclusion list')
    if len({r['id'] for r in rows}) != len(rows) or any(not 0 <= r['label'] < 8 for r in rows):
        raise ValueError('Duplicate clip or invalid label')
    actors = [{int(r['id'].split('-')[-1]) for r in rows if r['subset'] == s} for s in ('training', 'validation')]
    if actors[0] & actors[1] or any(not 1 <= actor <= 24 for group in actors for actor in group):
        raise ValueError('Invalid actors or actor leakage')
    frontend = ROOT / 'edge/frontend'
    args.output.mkdir(parents=True)
    raw = np.empty((len(rows), 10, 156), np.float32)
    faces = np.lib.format.open_memmap(args.output / 'faces.npy', mode='w+', dtype=np.uint8,
                                      shape=(len(rows), 3, 3, 112, 112))
    oracle_checks = []
    checked_labels = set()
    with tempfile.TemporaryDirectory() as scratch:
        library = Path(scratch) / 'audio.so'
        subprocess.run([args.cc, '-std=c99', '-O2', '-shared', '-fPIC',
                        str(frontend / 'edge_audio.c'), '-o', str(library), '-lm'], check=True)
        lib = ctypes.CDLL(str(library))
        lib.edge_audio_workspace_size.restype = ctypes.c_size_t
        size = lib.edge_audio_workspace_size()
        workspace = ctypes.create_string_buffer(size)
        call = lib.edge_audio_compute
        call.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                         ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        call.restype = ctypes.c_int
        zero, one, quantized = np.zeros(10, np.float32), np.ones(10, np.float32), np.empty((10, 160), np.int8)
        for i, (face_path, wav) in enumerate(selected):
            image = np.load(face_path, allow_pickle=False)
            if image.shape != (15, 224, 224, 3) or image.dtype != np.uint8:
                raise ValueError(f'Expected uint8 upstream BGR crops: {face_path}')
            faces[i] = np.stack([cv2.resize(image[j], (112, 112), interpolation=cv2.INTER_AREA)
                                  for j in (2, 7, 12)]).transpose(0, 3, 1, 2)
            y, sr = librosa.load(wav, sr=22050, mono=True)
            if y.shape != (79380,):
                raise ValueError(f'Expected prepared 3.6-second WAV: {wav}')
            y16 = librosa.resample(y, orig_sr=sr, target_sr=16000, res_type='soxr_hq')
            pcm = np.clip(np.rint(y16 * 32768), -32768, 32767).astype(np.int16)
            if pcm.shape != (57600,):
                raise ValueError('Expected exactly 57600 PCM16 samples')
            ret = call(workspace, size, pcm.ctypes.data, pcm.size, zero.ctypes.data,
                       one.ctypes.data, quantized.ctypes.data, raw[i].ctypes.data)
            if ret != 0:
                raise RuntimeError(f'C frontend failed: {ret}')
            if rows[i]['subset'] == 'validation' and rows[i]['label'] not in checked_labels:
                k = np.arange(79380, dtype=np.int64)
                j, fraction = k * 320 // 441, (k * 320 % 441).astype(np.float32) / 441
                matched = (pcm[j].astype(np.float32) * (1-fraction) +
                           pcm[np.minimum(j+1, 57599)].astype(np.float32) * fraction) / 32768
                reference = librosa.feature.mfcc(y=matched, sr=22050, n_mfcc=10)
                error = float(np.abs(raw[i] - reference).max())
                if error > .08:
                    raise RuntimeError(f'C MFCC oracle mismatch: {error}')
                oracle_checks.append(dict(id=rows[i]['id'], label=rows[i]['label'], max_raw_abs=error))
                checked_labels.add(rows[i]['label'])
            if (i+1) % 100 == 0:
                print(f'SENSOR_CACHE {i+1}/{len(rows)}', flush=True)
    faces.flush()
    del faces
    training = [i for i, row in enumerate(rows) if row['subset'] == 'training']
    mean, std = raw[training].mean((0, 2)), raw[training].std((0, 2)).clip(1e-5)
    np.save(args.output / 'audio.npy', normalize_audio(raw, mean, std), allow_pickle=False)
    protocol = dict(pcm_rate=16000, pcm_samples=57600, resample='soxr_hq 22050->16000; C rational linear 320/441 ->22050',
        mfcc='2048 FFT, hop512, center constant padding, periodic Hann,128 Slaney mels,10 ortho DCT-II,156 frames',
        normalization='training mean/std; divide by4; clip[-1,1]; right-pad4',
        frames=[2, 7, 12], visual_resize='OpenCV INTER_AREA 224->112; BGR; zero_one',
        oracle_checks=oracle_checks, teacher_files_opened=False, testing_accessed=False)
    meta = dict(rows=rows, training_indices=training, audio_mean=mean.tolist(), audio_std=std.tolist(),
                frame_size=112, visual_normalization='zero_one', audio_protocol=protocol)
    (args.output / 'index.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    provenance = dict(complete=True, training=936, validation=239, testing_accessed=False,
        teacher_files_opened=False, source_annotations_sha256=digest(annotations),
        frontend_sha256={n: digest(frontend / n) for n in ('edge_audio.c', 'edge_audio.h', 'edge_audio_tables.inc')},
        files={n: digest(args.output / n) for n in ('index.json', 'audio.npy', 'faces.npy')})
    (args.output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    print('SENSOR CACHE COMPLETE', len(rows), flush=True)


if __name__ == '__main__':
    main()
