"""Confirm six trained Stage9 candidates with actual Csim audio and compiled C fusion.

Requires the historical Linux vendor environment, GCC and user-owned artifacts.
No training process is started here. Fake-quant predictions are recorded separately.
"""
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train_stage9 import build_parser, load_experiment


def main():
    parser = build_parser(__doc__)
    parser.add_argument('--runs', type=Path, required=True, help='Completed Stage9 runs directory')
    parser.add_argument('--toolchain', type=Path, required=True)
    parser.add_argument('--runtime-library', type=Path)
    parser.add_argument('--cc', default='gcc')
    parser.add_argument('--case', choices=[f'{m}-{s}' for m in ('fp32', 'qat') for s in (7, 17, 27)],
                        help='Evaluate one completed run; default evaluates all six')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory')
    # Lazy imports keep --help available in the ordinary CPU environment.
    import numpy as np
    import onnx
    import torch
    import linger
    from edge.optimize_deployment import quantize_q7, require_outputs, sha256
    from edge.vendor_runtime import VendorRuntime
    from improve.data import Tokens, write_tokens
    from improve.evaluation import evaluate_fusion
    from improve.export_candidate import header
    from improve.export_stats_blend import head_header, verify_c
    torch.set_num_threads(2)
    factory = load_experiment(args)
    runtime = VendorRuntime(args.toolchain, args.runtime_library)
    meta = json.loads((args.cache / 'index.json').read_text(encoding='utf-8'))
    tokenmeta = json.loads((args.tokens / 'manifest.json').read_text(encoding='utf-8'))
    rows = meta['rows']
    from improve.data import validate_rows
    validate_rows(rows)
    validate_rows(tokenmeta['rows'])
    if len(rows) != 1175 or sum(r['subset'] == 'training' for r in rows) != 936 or sum(r['subset'] == 'validation' for r in rows) != 239:
        raise ValueError('Expected only 936 training / 239 validation rows')
    mapping = {r['id']: i for i, r in enumerate(tokenmeta['rows'])}
    if set(mapping) != {r['id'] for r in rows}:
        raise ValueError('Sensor and frozen-token ID sets differ')
    for row in rows:
        matched = tokenmeta['rows'][mapping[row['id']]]
        if (row['subset'], row['label']) != (matched['subset'], matched['label']):
            raise ValueError('Sensor and token label/split mismatch')
    if tokenmeta['provenance']['backend'] != 'thinker_venus_c_simulator':
        raise ValueError('Frozen visual tokens must originate from actual C simulation')
    for filename in ('audio.npy', 'video.npy'):
        if sha256(args.tokens / filename) != tokenmeta['files'][filename]:
            raise ValueError('Frozen token file hash mismatch')
    ids = [i for i, r in enumerate(rows) if r['subset'] == 'validation']
    selected_rows = [rows[i] for i in ids]
    a = np.array(np.load(args.cache / 'audio.npy', mmap_mode='r', allow_pickle=False)[ids])
    v = np.array(np.load(args.tokens / 'video.npy', mmap_mode='r', allow_pickle=False)
                 [[mapping[r['id']] for r in selected_rows]])
    if a.shape != (239, 1, 10, 160) or a.dtype != np.float32 or v.shape != (239, 3, 64) or v.dtype != np.float32 or not np.isfinite(v).all():
        raise ValueError('Invalid sensor/visual token interface')
    names = [args.case] if args.case else [f'{m}-{s}' for s in (7, 17, 27) for m in ('fp32', 'qat')]
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    completed = []
    for name in names:
        source = args.runs / name
        training = json.loads((source / 'report.json').read_text(encoding='utf-8'))
        if sha256(source / 'best.pth') != training['best_sha256']:
            raise ValueError(f'Checkpoint differs from selected run: {name}')
        _, q, head = factory['make']()
        checkpoint = torch.load(source / 'best.pth', map_location='cpu', weights_only=False)
        q.load_state_dict(checkpoint['audio'], strict=True)
        head.load_state_dict(checkpoint['fusion'], strict=True)
        q.eval(); head.eval()
        out = args.output / name
        out.mkdir()
        with torch.no_grad():
            q(torch.from_numpy(a[:1]))
            linger.onnx.export(q, (torch.from_numpy(a[:1]),), str(out / 'graph.onnx'),
                               opset_version=12, input_names=['audio'], output_names=['audio_tokens'])
        graph = onnx.load(str(out / 'graph.onnx'))
        attrs = lambda n: {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
        input_quant = next(n for n in graph.graph.node if n.op_type == 'Quant' and n.input[0] == 'audio')
        output_quant = next(n for n in graph.graph.node if n.op_type == 'Dequant' and n.output[0] == 'audio_tokens')
        if attrs(input_quant)['scale_x'] != 128 or attrs(output_quant)['scale_o'] != 4:
            raise ValueError('Fixed audio quantization contract changed')
        binary = runtime.pack(out)
        tokens = []
        for i in range(239):
            actual, memory = runtime.run(binary, [quantize_q7(a[i:i+1])], out / 'simulator',
                                         input_q=[7], output_q=[2])
            require_outputs(actual, [(1, 64, 1, 10)])
            tokens.append(actual[0].reshape(64, 10).T.astype(np.float32) / 4)
        audio = np.stack(tokens)
        with torch.no_grad():
            fake = torch.cat([factory['features'](q, b) for b in torch.from_numpy(a).split(32)]).numpy()
        token_path = out / 'tokens'
        write_tokens(token_path, audio, v, selected_rows, dict(backend='thinker_venus_c_simulator',
            checkpoint_sha256=sha256(source / 'best.pth'), encoder_sha256=sha256(binary),
            frozen_visual_manifest_sha256=sha256(args.tokens / 'manifest.json'),
            testing_accessed=False, board_verified=False))
        dataset = Tokens(token_path, 'validation')
        evaluated = evaluate_fusion(head, dataset)
        c = out / 'c'
        c.mkdir()
        (c / 'edge_weights.h').write_text(header(head.attention.state_dict()), encoding='utf-8')
        (c / 'edge_stats_weights.h').write_text(head_header(head.audio_head, head.video_head), encoding='utf-8')
        shutil.copy2(ROOT / 'edge/edge_fusion.c', c / 'edge_attention.c')
        shutil.copy2(ROOT / 'edge/edge_fusion.h', c / 'edge_fusion.h')
        shutil.copy2(ROOT / 'improve/edge_stats_blend.c', c / 'edge_fusion.c')
        verification = verify_c(head, dataset, c, args.cc)
        result = dict(name=name, method=training['method'], seed=training['seed'], success=True,
            results=evaluated['results'], fake_quant_results=training['results'],
            fake_vs_csim_max_lsb=float(np.max(np.abs(audio-fake)) * 4),
            fake_vs_csim_different_elements=int(np.count_nonzero(audio-fake)),
            c_verification=verification, checkpoint_sha256=sha256(source / 'best.pth'),
            audio_model_sha256=sha256(binary), audio_model_bytes=binary.stat().st_size,
            simulator_memory=memory, testing_accessed=False, board_verified=False)
        (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        completed.append(result)
        (args.output / 'completed.json').write_text(json.dumps(completed, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print('ACTUAL_CSIM_AND_C_HEAD_COMPLETE', name, flush=True)


if __name__ == '__main__':
    main()
