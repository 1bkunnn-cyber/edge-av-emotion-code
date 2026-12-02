"""Run the vendor pipeline with Stage7's actual model and sensor-only cache factory."""
import argparse
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('module', choices=['edge.quantize', 'improve.extract_tokens', 'improve.evaluate'])
    args, remainder = parser.parse_known_args()
    if '--checkpoint' not in remainder:
        parser.error('Forward --checkpoint plus the selected module arguments')
    import torch
    from improve.balanced import build_balanced
    from improve.supervised import DirectCache
    import edge.model
    import edge.train
    checkpoint = Path(remainder[remainder.index('--checkpoint') + 1])
    config = torch.load(checkpoint, map_location='cpu', weights_only=False)['config']
    edge.model.EdgeStudent = lambda variant: build_balanced({**config, 'variant': variant})

    class SensorCache(DirectCache):
        def __getitem__(self, index):
            a, v, y = super().__getitem__(index)
            return a, v, y, torch.zeros(8)

    edge.train.Cached = SensorCache
    sys.argv = [args.module, *remainder]
    runpy.run_module(args.module, run_name='__main__')


if __name__ == '__main__':
    main()
