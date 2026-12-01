"""Run the archived Stage7 GPU experiment using a user-supplied work directory."""
import argparse
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True,
                        help='Contains init.pth, protocol.json and cache/. Must have no runs/.')
    args = parser.parse_args()
    work = args.work.resolve()
    for name in ('init.pth', 'protocol.json', 'cache/index.json', 'cache/audio.npy',
                 'cache/faces.npy', 'cache/provenance.json'):
        if not (work/name).is_file(): parser.error(f'Missing input: {work/name}')
    if (work/'runs').exists(): parser.error('Choose a fresh work directory; runs/ already exists')
    spec = importlib.util.spec_from_file_location('stage7_training', ROOT/'experiments/stage7_train.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not module.torch.cuda.is_available(): parser.error('Archived Stage7 requires a CUDA GPU')
    module.ROOT = work
    module.main()

if __name__ == '__main__': main()
