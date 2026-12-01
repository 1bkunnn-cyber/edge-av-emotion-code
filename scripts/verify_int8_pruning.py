"""Exhaustive INT8 Add identity check for explicit vendor quantization multipliers."""
import argparse
import numpy as np

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--main-multiplier', type=float, default=128.)
    p.add_argument('--local-multiplier', type=float, default=134217728.)
    p.add_argument('--output-multiplier', type=float, default=128.)
    a = p.parse_args()
    scales = np.array([a.main_multiplier, a.local_multiplier, a.output_multiplier])
    if not np.isfinite(scales).all() or np.any(scales<=0):p.error('Positive finite scales required')
    vals = np.arange(-128,128,dtype=np.int32)
    main, local = np.meshgrid(vals,vals,indexing='ij')
    total = main/a.main_multiplier + local/a.local_multiplier
    actual = np.clip(np.rint(total*a.output_multiplier),-128,127)
    error = int(np.abs(actual-main).max())
    print(f'pairs={actual.size}, max_lsb={error}, local_bound_output_lsb={128*a.output_multiplier/a.local_multiplier}')
    if error:raise SystemExit('Not an identity for the supplied scales')
    print('PASS: mathematical round-to-even simulation. Vendor C execution is a separate check.')

if __name__ == '__main__':main()
