#!/usr/bin/env python3
"""Write a llama-quantize tensor-type file assigning MXFP4 to real 2D weights.

This is intended for small dense draft models such as DFlash2.  The stock
MXFP4_MOE file type is not appropriate there: it quantizes only MoE expert
tensors to MXFP4 and leaves all dense draft projections at Q8_0.
"""

import argparse
import sys

import gguf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('output')
    ap.add_argument('--type', default='MXFP4')
    args = ap.parse_args()

    reader = gguf.GGUFReader(args.model)
    rows = []
    skipped = []
    for tensor in reader.tensors:
        ndim = len(tensor.shape)
        if ndim == 2:
            rows.append(f'{tensor.name} {args.type}\n')
        else:
            skipped.append((tensor.name, list(tensor.shape)))
    if not rows:
        raise SystemExit('no 2D tensors found')
    with open(args.output, 'w') as f:
        f.writelines(rows)
    print(f'wrote {len(rows)} tensor overrides to {args.output}; skipped {len(skipped)} non-2D tensors')


if __name__ == '__main__':
    main()
