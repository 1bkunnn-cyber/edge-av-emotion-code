"""Export Stage8 optimized graphs and optionally rerun actual Thinker C checks.

python -m edge.optimize_deployment --help
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx

from edge.graph_optimization import (extract_audio, int8_pairs, make_add_proof,
                                     prune_inactive_add, select_inactive_add)
from edge.split_encoders import split_graphs


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def quantize_q7(values):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite validation input')
    # Archived frontend conversion, including its tie direction (not np.rint).
    return np.ascontiguousarray(np.clip(np.floor(values * 128 + .5), -128, 127), dtype=np.int8)


def load_validation(cache):
    """Read only training/validation metadata and sensor arrays, never teacher logits."""
    cache = Path(cache)
    meta = json.loads((cache / 'index.json').read_text(encoding='utf-8'))
    rows = meta['rows']
    counts = {s: sum(r['subset'] == s for r in rows) for s in ('training', 'validation')}
    if len(rows) != 1175 or counts != dict(training=936, validation=239):
        raise ValueError('Archived protocol requires exactly 936 training and 239 validation rows')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate clip IDs')
    for row in rows:
        if type(row['label']) is not int or not 0 <= row['label'] < 8:
            raise ValueError('Expected labels 0..7')
    actors = [{int(r['id'].split('-')[-1]) for r in rows if r['subset'] == s}
              for s in ('training', 'validation')]
    if actors[0] & actors[1]:
        raise ValueError('Actor leakage')
    if any(not 1 <= actor <= 24 for group in actors for actor in group):
        raise ValueError('Actor outside RAVDESS range')
    if meta.get('visual_normalization') != 'zero_one':
        raise ValueError('Expected visual_normalization=zero_one')
    audio = np.load(cache / 'audio.npy', mmap_mode='r', allow_pickle=False)
    faces = np.load(cache / 'faces.npy', mmap_mode='r', allow_pickle=False)
    if audio.shape != (1175, 1, 10, 160) or audio.dtype != np.float32:
        raise ValueError('Expected float32 audio [1175,1,10,160]')
    if faces.shape != (1175, 3, 3, 112, 112) or faces.dtype != np.uint8:
        raise ValueError('Expected uint8 BGR faces [1175,3,3,112,112]')
    return rows, [i for i, r in enumerate(rows) if r['subset'] == 'validation'], audio, faces


def require_outputs(outputs, shapes):
    if len(outputs) != len(shapes) or any(x.dtype != np.int8 or x.shape != shape
                                         for x, shape in zip(outputs, shapes)):
        raise RuntimeError(f'Unexpected simulator output interface; expected INT8 {shapes}')


def require_equal(left, right):
    if len(left) != len(right) or any(a.dtype != b.dtype or a.shape != b.shape or
                                     not np.array_equal(a, b) for a, b in zip(left, right)):
        raise RuntimeError('Vendor output mismatch; no equivalence certificate can be issued')


def verify_validation(runtime, binaries, cache, output):
    rows, ids, audio, faces = load_validation(cache)
    stage_hash = [hashlib.sha256(), hashlib.sha256()]
    audio_hash = [hashlib.sha256(), hashlib.sha256()]
    memory = {}
    shapes = [(1, 64, 1, 10), (1, 116, 14, 14)]
    for count, i in enumerate(ids, 1):
        a = quantize_q7(audio[i:i+1])
        reference_audio = None
        for frame in range(3):
            v = quantize_q7(faces[i, frame:frame+1].astype(np.float32) / np.float32(255))
            results = []
            for j, name in enumerate(('stage0-baseline', 'stage0-inactive')):
                values, usage = runtime.run(binaries[name], [a, v], output / 'validation' / name,
                                            input_q=[7, 7], output_q=[2, 7])
                require_outputs(values, shapes)
                results.append(values)
                memory[name] = usage
                for value in values:
                    stage_hash[j].update(value.tobytes())
            require_equal(*results)
            if reference_audio is not None:
                require_equal([reference_audio], [results[0][0]])
            reference_audio = results[0][0]
        standalone, usage = runtime.run(binaries['audio-only'], [a], output / 'validation/audio-only',
                                        input_q=[7], output_q=[2])
        require_outputs(standalone, [shapes[0]])
        require_equal([reference_audio], standalone)
        memory['audio-only'] = usage
        audio_hash[0].update(reference_audio.tobytes())
        audio_hash[1].update(standalone[0].tobytes())
        if count % 40 == 0:
            print(f'VALIDATION_EXACT {count}/{len(ids)}', flush=True)
    return dict(clips=len(ids), frames=3 * len(ids), max_lsb=0,
                stage0_outputs=['audio_tokens', 'stage2_bridge'],
                stage0_output_sha256=[h.hexdigest() for h in stage_hash],
                audio_output_sha256=[h.hexdigest() for h in audio_hash],
                simulator_memory=memory, source_index_sha256=sha256(Path(cache) / 'index.json'),
                validation_ids_sha256=hashlib.sha256('\n'.join(rows[i]['id'] for i in ids).encode()).hexdigest(),
                testing_accessed=False, teacher_logits_opened=False, board_verified=False,
                scope='Stage0 audio and visual bridge, plus independent audio; suffix graphs unchanged')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Full frozen encoders-int8.onnx')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--add-node', help='Unique QAdd node name; never infer a different branch')
    parser.add_argument('--expected-source-sha256', help='Optional immutable model identity check')
    parser.add_argument('--verify-vendor', action='store_true', help='Pack and execute actual vendor C runtime')
    parser.add_argument('--toolchain', type=Path)
    parser.add_argument('--runtime-library', type=Path)
    parser.add_argument('--cache', type=Path, help='Required for full 239-clip vendor validation')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; choose a new directory to preserve prior evidence')
    if args.verify_vendor and (args.toolchain is None or args.cache is None):
        parser.error('--verify-vendor requires --toolchain and --cache')
    if not args.verify_vendor and any(x is not None for x in (args.toolchain, args.runtime_library, args.cache)):
        parser.error('SDK/cache options require --verify-vendor')
    source = args.source.resolve()
    source_hash = sha256(source)
    if args.expected_source_sha256 and args.expected_source_sha256.lower() != source_hash:
        parser.error('Source SHA256 differs from the requested model')
    model = onnx.load(str(source))
    _, target, certificate = select_inactive_add(model, args.add_node)
    for name in ('audio', 'face'):
        quant = [n for n in model.graph.node if n.op_type == 'Quant' and list(n.input) == [name]]
        if len(quant) != 1:
            raise ValueError(f'Expected one input Quant for {name}')
        attributes = {a.name: onnx.helper.get_attribute_value(a) for a in quant[0].attribute}
        if attributes.get('scale_x') != 128 or attributes.get('data_bits') != 8:
            raise ValueError(f'Expected signed Q7 input for {name}')
    proof, _ = make_add_proof(model, args.add_node)
    stages = split_graphs(model, split_tail=True, add_node=target.name)
    inactive, _ = prune_inactive_add(stages[0], target.name)
    audio = extract_audio(model)
    # Stale intermediate value_info in historical exports is filtered by the slicer.
    graphs = {'proof': proof, 'stage0-baseline': stages[0],
              'stage0-inactive': inactive, 'audio-only': audio,
              **{f'stage{i}': graph for i, graph in enumerate(stages[1:], 1)}}
    for graph in graphs.values():
        onnx.checker.check_model(graph, check_custom_domain=False)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    report = dict(source_onnx_sha256=source_hash, complete=False, graph_exported=False,
                  vendor_requested=args.verify_vendor, certificate=certificate,
                  validation_verified=False, board_verified=False, graphs={})

    def receipt():
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    receipt()
    try:
        for name, graph in graphs.items():
            folder = args.output / name
            folder.mkdir()
            onnx.save(graph, str(folder / 'graph.onnx'))
            report['graphs'][name] = dict(sha256=sha256(folder / 'graph.onnx'),
                nodes=len(graph.graph.node), initializers=len(graph.graph.initializer),
                inputs=[x.name for x in graph.graph.input], outputs=[x.name for x in graph.graph.output])
        report['graph_exported'] = True
        receipt()
        if args.verify_vendor:
            from edge.vendor_runtime import VendorRuntime
            runtime = VendorRuntime(args.toolchain, args.runtime_library)
            # Verify the actual QAdd implementation before packing the pruned candidate.
            binary = runtime.pack(args.output / 'proof')
            x, y = int8_pairs()
            actual, _ = runtime.run(binary, [x, y], args.output / 'proof',
                                    input_q=[7, 27], output_q=[7])
            require_outputs(actual, [x.shape])
            require_equal(actual, [x])
            report['certificate'].update(vendor_verified=True, vendor_pairs=65536)
            receipt()
            binaries = {name: runtime.pack(args.output / name) for name in graphs if name != 'proof'}
            for name, binary in binaries.items():
                report['graphs'][name].update(binary_sha256=sha256(binary), bytes=binary.stat().st_size)
            report['validation'] = verify_validation(runtime, binaries, args.cache, args.output)
            report['validation_verified'] = True
        report['complete'] = True
        receipt()
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        receipt()
        raise
    print('VENDOR VALIDATION PASSED' if args.verify_vendor else
          'GRAPH EXPORT PASSED; vendor equivalence and board execution remain unverified')


if __name__ == '__main__':
    main()
