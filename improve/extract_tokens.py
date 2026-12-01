"""Extract only requested splits; default excludes the old test actors entirely."""
from __future__ import annotations
import argparse
import contextlib
import os
from pathlib import Path
import sys
import numpy as np
import torch
from edge.model import EdgeStudent
from edge.train import Cached
from improve.data import SIMULATOR, read_json, sha256, validate_rows, write_tokens
from improve.runner import load_runner


def quantize_input(value: np.ndarray, scale: float) -> np.ndarray:
    return np.ascontiguousarray(np.clip(np.floor(value * scale + .5), -128, 127), dtype=np.int8)


def simulate_frame(runner_class: type, library: Path, resource: Path,
                   inputs: list[np.ndarray]) -> tuple[list[np.ndarray], dict]:
    runner = runner_class(str(library), 'venus')
    try:
        if not runner.load_model(thinker_res_path=str(resource)):
            raise RuntimeError('Thinker load_model failed')
        runner.run(inputs)
        outputs = [np.array(x, copy=True) for x in runner.get_output()]
        if len(outputs) != 2 or outputs[0].shape != (1, 64, 1, 10) or outputs[1].size != 64:
            raise ValueError('Unexpected encoder outputs; check frozen graph contract')
        if any(x.dtype != np.int8 for x in outputs):
            raise ValueError('Expected signed int8 encoder outputs')
        return outputs, dict(psram=int(runner.use_psram_size), share=int(runner.use_share_size))
    finally:
        runner.finalize()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'checkpoint', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--backend', choices=('simulator', 'fp32'), default='simulator')
    p.add_argument('--quant', type=Path)
    p.add_argument('--toolchain', type=Path)
    p.add_argument('--subsets', nargs='+', choices=('training', 'validation', 'testing'), default=['training', 'validation'])
    p.add_argument('--unlock-frozen-test', action='store_true')
    args = p.parse_args()
    if len(set(args.subsets)) != len(args.subsets):
        p.error('Repeated split')
    if 'testing' in args.subsets and not args.unlock_frozen_test:
        p.error('Testing is locked; freeze selection before explicit --unlock-frozen-test')
    for key in ('cache', 'checkpoint', 'output', 'quant', 'toolchain'):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).resolve())
    if args.output.exists():
        raise FileExistsError('Preserve prior extraction: ' + str(args.output))
    meta = read_json(args.cache/'index.json')
    validate_rows(meta['rows'])
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    provenance = dict(checkpoint_sha256=sha256(args.checkpoint), source_index_sha256=sha256(args.cache/'index.json'),
                      variant=checkpoint['config'].get('variant', 'tiny'), board_verified=False,
                      requested_subsets=args.subsets, testing_accessed='testing' in args.subsets)
    if args.backend == 'simulator':
        if args.quant is None or args.toolchain is None:
            p.error('simulator requires --quant and --toolchain')
        q = read_json(args.quant/'report.json')
        if q.get('checkpoint_sha256') != provenance['checkpoint_sha256']:
            raise ValueError('Quantized graph belongs to another checkpoint')
        scales = np.asarray(q['input_scales'] + q['output_scales'], dtype=float)
        if scales.shape != (4,) or not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError('Invalid quantization scales')
        if not np.allclose(np.log2(scales), np.rint(np.log2(scales)), atol=1e-8, rtol=0):
            raise ValueError('VENUS expects power-of-two scales')
        ThinkerRunner=load_runner(args.toolchain)
        resource = args.quant/'encoders.bin'
        library = args.toolchain/'bin/libthinker.so'
        provenance.update(backend=SIMULATOR, encoder_sha256=sha256(resource), input_scales=q['input_scales'],
                          output_scales=q['output_scales'], simulator_library_sha256=sha256(library),
                          runner_sha256=sha256(args.toolchain/'tools/tvalidator/thinker_runner.py'),
                          binding_sha256=sha256(args.toolchain/'tools/tvalidator/thinker_bind.py'),
                          quant_report_sha256=sha256(args.quant/'report.json'))
    else:
        model = EdgeStudent(provenance['variant']).eval()
        model.load_state_dict(checkpoint['model'], strict=True)
        provenance.update(backend='pytorch_fp32', encoder_sha256=provenance['checkpoint_sha256'])
    rows: list[dict] = []; audio_tokens: list[np.ndarray] = []; video_tokens: list[np.ndarray] = []
    # Simulator scratch files are confined to this extraction, not the project root.
    scratch = args.output.parent/(args.output.name+'-scratch')
    scratch.mkdir(parents=True, exist_ok=False)
    previous = Path.cwd()
    try:
        os.chdir(scratch)
        with (scratch/'simulator.log').open('w', encoding='utf-8') as log, contextlib.redirect_stdout(log), torch.no_grad():
            for subset in args.subsets:
                dataset = Cached(args.cache, subset)
                for i in range(len(dataset)):
                    a, v, label, _ = dataset[i]
                    if args.backend == 'fp32':
                        aa, vv = model.features(a[None], v[None])
                        aa, vv = aa.numpy()[0], vv.numpy()[0]
                    else:
                        visual = []; first_audio = None
                        for frame in range(3):
                            inputs = [quantize_input(x, s) for x, s in zip(
                                (a[None].numpy(), v[frame:frame+1].numpy()), q['input_scales'])]
                            out, memory = simulate_frame(ThinkerRunner, library, resource, inputs)
                            if first_audio is None:
                                first_audio = out[0].copy()
                            elif not np.array_equal(first_audio, out[0]):
                                raise ValueError('Audio tokens unexpectedly depend on face frame')
                            visual.append(out[1].reshape(64).astype(np.float32)/q['output_scales'][1])
                        aa = first_audio.reshape(64, 10).T.astype(np.float32)/q['output_scales'][0]
                        vv = np.stack(visual)
                        provenance['simulator_memory'] = memory
                    row = meta['rows'][dataset.ids[i]]
                    rows.append(dict(id=row['id'], label=int(label), subset=subset))
                    audio_tokens.append(aa.astype(np.float32)); video_tokens.append(vv.astype(np.float32))
                    if i % 50 == 0:
                        print(f'EXTRACT {subset} {i}/{len(dataset)}', file=sys.stderr, flush=True)
    finally:
        os.chdir(previous)
    write_tokens(args.output, np.stack(audio_tokens), np.stack(video_tokens), rows, provenance)
    print(f'TOKEN_EXTRACTION_COMPLETE rows={len(rows)} backend={provenance["backend"]} testing={provenance["testing_accessed"]}')


if __name__ == '__main__':
    main()
