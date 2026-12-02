"""Pack and evaluate 12 completed Stage7 runs with actual vendor Csim tokens."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'toolchain', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--quant-python', type=Path, default=Path(sys.executable), help='Historical Linger environment')
    parser.add_argument('--eval-python', type=Path, default=Path(sys.executable), help='PyTorch + Thinker environment')
    parser.add_argument('--case', choices=[f'{m}-{s}' for m in ('joint', 'aux', 'ogm_ge', 'pmr') for s in (7, 17, 27)])
    args = parser.parse_args()
    args.work, args.output, args.toolchain = args.work.resolve(), args.output.resolve(), args.toolchain.resolve()
    if args.output.exists():
        parser.error('Choose a new output directory')
    metadata = json.loads((args.work / 'cache/index.json').read_text(encoding='utf-8'))
    rows = metadata['rows']
    if len(rows) != 1175 or sum(r['subset'] == 'training' for r in rows) != 936 or sum(r['subset'] == 'validation' for r in rows) != 239:
        parser.error('Expected only 936 training / 239 validation rows')
    names = [args.case] if args.case else [f'{m}-{s}' for s in (7, 17, 27) for m in ('joint', 'aux', 'ogm_ge', 'pmr')]
    args.output.mkdir(parents=True)
    completed = []

    def call(python, module, parameters, log):
        with log.open('x', encoding='utf-8') as stream:
            subprocess.run([str(python.resolve()), str(ROOT / 'scripts/stage7_module.py'), module, *parameters],
                           cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True,
                           env={**os.environ, 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})

    for name in names:
        source = args.work / 'runs' / name
        trained = json.loads((source / 'report.json').read_text(encoding='utf-8'))
        checkpoint = (source / 'best.pth').resolve()
        if digest(checkpoint) != trained['best_sha256']:
            raise ValueError(f'Selected checkpoint changed: {name}')
        case = args.output / name
        case.mkdir()
        common = ['--cache', str(args.work / 'cache'), '--checkpoint', str(checkpoint), '--toolchain', str(args.toolchain)]
        call(args.quant_python, 'edge.quantize', common + ['--output', str(case / 'quant')], case / 'quantize.log')
        call(args.eval_python, 'improve.extract_tokens', common + ['--quant', str(case / 'quant'),
             '--subsets', 'validation', '--output', str(case / 'tokens')], case / 'extract.log')
        call(args.eval_python, 'improve.evaluate', ['--checkpoint', str(checkpoint), '--tokens', str(case / 'tokens'),
             '--output', str(case / 'evaluation')], case / 'evaluate.log')
        evaluated = json.loads((case / 'evaluation/report.json').read_text(encoding='utf-8'))
        quant = json.loads((case / 'quant/report.json').read_text(encoding='utf-8'))
        if evaluated['checkpoint_sha256'] != digest(checkpoint) or evaluated['testing_accessed']:
            raise ValueError('Evaluation identity/split mismatch')
        result = dict(name=name, method=trained['method'], seed=trained['seed'], success=True,
            checkpoint_sha256=digest(checkpoint), fp32=trained['results'], quantized=evaluated['results'],
            quant_report_sha256=digest(case / 'quant/report.json'),
            token_manifest_sha256=digest(case / 'tokens/manifest.json'),
            resources=dict(bytes=quant['resource_bytes'], input_scales=quant['input_scales'], output_scales=quant['output_scales']),
            testing_accessed=False, board_verified=False)
        (case / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        completed.append(result)
        (args.output / 'completed.json').write_text(json.dumps(completed, indent=2) + '\n', encoding='utf-8')
        print('REAL_QUANT_COMPLETE', name, flush=True)


if __name__ == '__main__':
    main()
