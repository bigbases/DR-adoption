"""E19 reproduction check (prereg §3): the ResNet-50 / ViT rows of E19 must equal E18 (seeds do not depend on the
model list). Reads only; writes $DR_OUT/analyses/E19/reproduce_e18/summary.csv.

  python experiments/E19_retfound/reproduce_e18.py [--e18 DIR --e19 DIR]   (defaults: the real folders)
"""
import os as _os  # release: path settings (see README, Paths)
PROJ_ROOT = _os.environ.get('DR_PROJ', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

FILES = ['task1/summary/per_target.csv', 'task1/summary/per_cell.csv',
         'task2/coefs_per_model.csv', 'task2/coefs_per_cell.csv',
         'task3/rl_per_job.csv', 'task3/rl_per_cell.csv', 'task3/ddr_per_job.csv', 'task3/ddr_per_cell.csv',
         'task5/per_target.csv', 'task5/per_cell.csv']


def compare(a, b):
    b = b[b['backbone'] != 'retfound']
    keys = [c for c in a.columns if a[c].dtype == object or c in ('setting', 'backbone', 'head')]
    a = a.sort_values(keys, kind='stable').reset_index(drop=True)
    b = b[a.columns].sort_values(keys, kind='stable').reset_index(drop=True)
    out = dict(n_e18=len(a), n_e19=len(b), same_columns=True)
    if len(a) != len(b):
        return {**out, 'note': 'row counts differ'}
    num = [c for c in a.columns if c not in keys]
    x, y = a[num].to_numpy(float), b[num].to_numpy(float)
    both_nan = np.isnan(x) & np.isnan(y)
    d = np.where(both_nan, 0.0, np.abs(x - y))
    d = np.where(np.isnan(d), np.inf, d)   # nan on one side only
    str_mis = int(sum((a[c].fillna('') != b[c].fillna('')).sum() for c in keys))
    return {**out, 'max_abs_diff': float(d.max()) if d.size else 0.0, 'n_numeric_differ': int((d > 0).sum()),
            'n_text_mismatch': str_mis}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--e18', default=DR_OUT + '/analyses/E18')
    ap.add_argument('--e19', default=DR_OUT + '/analyses/E19')
    a = ap.parse_args()
    folder = os.path.join(a.e19, 'reproduce_e18')
    os.makedirs(folder, exist_ok=True)
    rows = []
    for f in FILES:
        A = pd.read_csv(os.path.join(a.e18, f), low_memory=False)
        Bf = pd.read_csv(os.path.join(a.e19, f), low_memory=False)
        if set(A.columns) != set(Bf.columns):
            rows.append(dict(file=f, same_columns=False))
            continue
        rows.append(dict(file=f, **compare(A, Bf)))
    pd.DataFrame(rows).to_csv(os.path.join(folder, 'summary.csv'), index=False)
    json.dump(dict(time=time.strftime('%Y-%m-%d %H:%M:%S %Z'), e18=a.e18, e19=a.e19), open(
        os.path.join(folder, 'manifest.json'), 'w'), indent=1)
    print(pd.DataFrame(rows).to_string())


if __name__ == '__main__':
    main()
