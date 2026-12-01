"""Run archived fixed-scale QAT with explicit external inputs (vendor SDK required)."""
import argparse
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('output', 'cache', 'quant', 'tokens', 'checkpoint', 'heads', 'deployed-head-checkpoint'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    required = [args.cache/'index.json', args.cache/'audio.npy', args.quant/'venus.yaml',
                args.quant/'encoders-quant.pth', args.tokens/'manifest.json',
                args.tokens/'video.npy', args.checkpoint, args.deployed_head_checkpoint]
    for path in required:
        if not path.is_file(): parser.error(f'Missing input: {path}')
    if args.output.exists(): parser.error('Choose a new --output directory')
    # Patch only the archived script's input/output paths, preserving its training logic.
    source = (ROOT/'experiments/stage9_train.py').read_text(encoding='utf-8')
    old = "Path('/root/av-emotion-stage5-20261101/stats-candidate/candidate.pth')"
    if old not in source: raise RuntimeError('Archived source path marker changed')
    source = source.replace(old, 'DEPLOYED_HEAD_CHECKPOINT')
    globals_ = {'__name__': 'stage9_training', '__file__': str(ROOT/'experiments/stage9_train.py')}
    exec(compile(source, globals_['__file__'], 'exec'), globals_)
    globals_.update(ROOT=args.output.resolve(), PROJECT=ROOT, CACHE=args.cache.resolve(),
                    QUANT=args.quant.resolve(), TOKENS=args.tokens.resolve(),
                    INIT=args.checkpoint.resolve(), HEADS=args.heads.resolve(),
                    DEPLOYED_HEAD_CHECKPOINT=args.deployed_head_checkpoint.resolve())
    args.output.mkdir(parents=True)
    globals_['main']()

if __name__ == '__main__': main()
