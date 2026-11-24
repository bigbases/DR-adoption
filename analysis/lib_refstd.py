"""reference_standard shared helpers: prereg / lock checks, inputs (RLDR C/E grades, IDRiD exclusions), recal_benchmark module access.

CPU only; set OMP/MKL/OPENBLAS_NUM_THREADS=1 in the environment (checked here).
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = PROJ_ROOT
import rq1_recal_benchmark as B  # noqa: E402  (unchanged; FC / PDB / softmax / coral_probs)
FC, PDB = B.FC, B.PDB

SSD = DR_OUT
OUT = os.path.join(SSD, 'results', 'reference_standard')
PREREG = os.path.join(OUT, 'README_prereg_frozen.md')
PREREG_SHA = 'da60759f6d51816e9162df185a3a0255ea39ff65e7aede3fa11496ab27bd8cc7'
AMEND1 = os.path.join(OUT, 'README_prereg_amendment1.md')
AMEND1_SHA = 'ab9af6096ac3650a52f933f3b1a92db696970e88aad794d4786ffee99b22111f'
GDR = os.path.join(PROJ, 'datasets', 'GDRBench')
GRADES_CSV = os.path.join(PROJ, 'datasets', '_downloads', 'retinal_lesions_raw', 'retinal-lesions-v20191227',
                          'retinal-lesions-v20191227', 'dr_grades.csv')
EXCL_CSV = os.path.join(SSD, 'results', 'deploy_lesion', 'task5', 'idrid_exclusions.csv')
DOMS = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
K = 5
N_BOOT = 2000
SEED = 20261001
MIN_N = 5  # a boundary between grades k-1 and k needs >= MIN_N images of each


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S KST')


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def check_env():
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        assert os.environ.get(v) == '1', f'{v} must be 1'
    assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == '', 'CUDA_VISIBLE_DEVICES must be empty'


def check_prereg():
    assert sha(PREREG) == PREREG_SHA, 'prereg file changed'
    assert sha(AMEND1) == AMEND1_SHA, 'amendment 1 changed'


def lock(task_dir, real):
    """Real runs: refuse a second run of the same task; write ran.json. Synthetic runs: no lock."""
    os.makedirs(task_dir, exist_ok=True)
    if not real:
        return
    p = os.path.join(task_dir, 'ran.json')
    assert not os.path.exists(p), f'{p} exists: task already ran once'
    json.dump(dict(start=now(), prereg_sha256=PREREG_SHA, amendment1_sha256=AMEND1_SHA, argv=sys.argv), open(p, 'w'), indent=1)


def manifest(task_dir, start, extra=None):
    d = dict(start=start, end=now(), prereg_sha256=PREREG_SHA, amendment1_sha256=AMEND1_SHA, argv=sys.argv,
             script_sha256={os.path.basename(f): sha(f) for f in
                            [os.path.abspath(sys.argv[0]), os.path.join(HERE, 'lib_refstd.py')]})
    d.update(extra or {})
    json.dump(d, open(os.path.join(task_dir, 'manifest.json'), 'w'), indent=1, default=str)


def write_csv(path, header, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ------------------------------------------------------------------ inputs
def split_rows(t, part):
    out = []
    for l in open(os.path.join(GDR, 'splits', f'{t}_{part}.txt')):
        if l.strip():
            p, y = l.split()
            out.append((p, int(y)))
    return out


def domain_table(t):
    """Relative paths, labels and split names in all_domains.npz order (train then crossval)."""
    tr, cv = split_rows(t, 'train'), split_rows(t, 'crossval')
    rows = tr + cv
    return (np.array([p for p, _ in rows]), np.array([y for _, y in rows]),
            np.array(['train'] * len(tr) + ['crossval'] * len(cv)))


def exclusions():
    rows = list(csv.DictReader(open(EXCL_CSV)))
    ex = {r['gdr_path'] for r in rows if r['exclude_all_analyses'].strip().lower() in ('1', 'true', 'yes')}
    assert len(ex) == 6, ex
    return ex


def rel_path(p):
    """'.../GDRBench/images/IDRID/nodr/x.jpg' or 'IDRID/nodr/x.jpg' -> 'IDRID/nodr/x.jpg'."""
    p = str(p).replace('\\', '/')
    parts = p.split('/')
    for i, s in enumerate(parts):
        if s in DOMS:
            return '/'.join(parts[i:])
    raise ValueError(p)


def rldr_grades():
    """C (consensus) and E (EyePACS) grades in GDRBench RLDR order; asserts C == GDRBench RLDR label."""
    g = {r['image id']: (int(r['our label']), int(r['kaggle label'])) for r in csv.DictReader(open(GRADES_CSV))}
    paths, y, split = domain_table('RLDR')
    ids = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    assert len(ids) == len(set(ids)) == len(g) == 1593
    C = np.array([g[i][0] for i in ids])
    E = np.array([g[i][1] for i in ids])
    assert np.array_equal(C, y), 'GDRBench RLDR label != Retinal-Lesions consensus'
    return paths, C, E


def expected_grade(logits, head):
    p = B.softmax(logits.astype(np.float64)) if head == 'ce' else B.coral_probs(logits)
    return p @ np.arange(K)


def estimable(y):
    """Boundary k (between grades k-1 and k) is estimable iff both grades have >= MIN_N images."""
    n = np.bincount(y, minlength=K)
    return np.array([n[k - 1] >= MIN_N and n[k] >= MIN_N for k in range(1, K)])
