"""Convert a per-image output file of this repository (.npz with `labels` and `probs` or `logits`) into the input
CSV of procedure/adoption_check.py.

  python procedure/from_npz.py <outputs.npz> <input.csv>
"""
import csv
import os
import sys

import numpy as np


def main(src, dst):
    z = np.load(src, allow_pickle=False)
    if 'probs' in z.files:
        probs = z['probs'].astype(np.float64)
    else:
        lg = z['logits'].astype(np.float64)
        e = np.exp(lg - lg.max(1, keepdims=True))
        probs = e / e.sum(1, keepdims=True)
    labels = z['labels'].astype(int)
    ids = [os.path.basename(str(p)) for p in z['images']] if 'images' in z.files else [str(i) for i in range(len(labels))]
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    with open(dst, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'grade'] + [f'p{j}' for j in range(probs.shape[1])])
        for i, y, p in zip(ids, labels, probs):
            w.writerow([i, y] + [f'{v:.6g}' for v in p])
    print(f'{len(labels)} images -> {dst}')


if __name__ == '__main__':
    main(*sys.argv[1:3])
