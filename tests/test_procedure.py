"""Checks that procedure/adoption_check.py computes the same quantities as the analysis code of the paper.

  python tests/test_procedure.py

The reference functions are taken from analysis/step1_diagnosis.py and analysis/rq1_lastlayer_pilot.py without
importing those modules (they set server paths at import time).
"""
import ast
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'procedure'))
import adoption_check as ac  # noqa: E402


def load_function(path, name):
    tree = ast.parse(open(os.path.join(ROOT, path)).read())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {'np': np}
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), ns)
    return ns[name]


def synthetic(n=600, seed=1):
    rng = np.random.default_rng(seed)
    y = rng.choice(5, n, p=[0.55, 0.15, 0.18, 0.07, 0.05])
    logits = rng.normal(0, 1, (n, 5)) + 1.6 * (np.arange(5)[None, :] == y[:, None])
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    p = np.round(p, 3)  # ties, as with real outputs
    p /= p.sum(1, keepdims=True)
    return y, p


def main():
    ref_spec85 = load_function('analysis/step1_diagnosis.py', 'spec85')
    ref_refer = load_function('analysis/rq1_lastlayer_pilot.py', 'specmatched_refer')
    y, p = synthetic()
    pos = y >= 2
    rng = np.random.default_rng(7)
    groups = rng.integers(0, 250, len(y))
    for g in (None, groups):
        W = ac.boot_weights(len(y), g, 200, np.random.default_rng(3))
        for score in (p @ np.arange(5), p[:, 2:].sum(1)):
            a, b = ac.spec85(score, pos, W), ref_spec85(score, pos, W)
            assert np.allclose(a, b, equal_nan=True), 'spec85 differs'
            assert (ac.specmatched_refer(score, pos, W) == ref_refer(score, pos, W)).all(), 'audit threshold differs'
    # end-to-end run on a synthetic CSV
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, 'in.csv')
        prof = np.where(pos, rng.choice(['MA', 'no MA'], len(y), p=[0.9, 0.1]), rng.choice(['none', 'MA'], len(y), p=[0.8, 0.2]))
        with open(src, 'w') as f:
            f.write('image_id,patient_id,grade,profile,' + ','.join(f'p{j}' for j in range(5)) + '\n')
            for i in range(len(y)):
                f.write(f'img{i},pt{groups[i]},{y[i]},{prof[i]},' + ','.join(f'{v:.6f}' for v in p[i]) + '\n')
        out = os.path.join(d, 'report')
        subprocess.run([sys.executable, os.path.join(ROOT, 'procedure', 'adoption_check.py'), '--input', src,
                        '--out', out, '--n-boot', '300'], check=True)
        for fn in ('report.md', 'step1.json', 'step2.csv'):
            assert os.path.exists(os.path.join(out, fn)), fn
    print('all checks passed')


if __name__ == '__main__':
    main()
