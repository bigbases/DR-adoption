"""Shared pieces for the review analyses E28-E31: model cells, saved-score loaders, unit structures.
Saved scores only (E19 / E26 per_image, E14 / E26 NMC.npz); original modules imported unchanged.

Cells (S2 = multi-site GDRNet lodo, CE):
  main      ResNet-50 seed 42  (E19 per_image; NMC E14 outputs 20260901_GDRNet_ce_resnet50_lodo-*)
  vit       ViT-B/16 seed 42   (E19 per_image; NMC E14 outputs 20260930_GDRNet_ce_vit_lodo-*)
  retfound  RETFound seed 42   (E19 per_image; NMC E14 outputs 20260930_GDRNet_ce_retfound_lodo-*)
  seed43, seed44  ResNet-50    (E26 e18_s43/44 per_image; NMC E26 outputs/s43, s44)
"""
import os as _os  # release: path settings (see README, Paths)
PROJ_ROOT = _os.environ.get('DR_PROJ', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
for d in ('E18_final', 'E21_nmc', 'E22_diag', 'E23_lastlayer', 'E24_lastlayer_all', 'E25_finetune'):
    sys.path.insert(0, os.path.join(PROJ, 'experiments', d))
import e18_common as C18  # noqa: E402
import e21_common as C21  # noqa: E402
import s2_analysis as S2A  # noqa: E402
import diag as D22  # noqa: E402
import lastlayer as L23  # noqa: E402
from e25_units import locked_grade  # noqa: E402

A = DR_OUT + '/analyses'
SIX = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
GDR5 = ['APTOS', 'DEEPDR', 'IDRID', 'MESSIDOR', 'RLDR']            # GDRBench mean excludes FGADR
THRESH_GROUP = ['APTOS', 'IDRID', 'MESSIDOR']                     # threshold-problem sites (request)
ORDER_SITES = ['RLDR', 'DDR', 'NMC', 'FGADR']
CELLS = {
    'main': dict(pi=f'{A}/E19/task1/per_image', bb='resnet50', nmc_dir=f'{A}/E14/outputs', date='20260901'),
    'vit': dict(pi=f'{A}/E19/task1/per_image', bb='vit', nmc_dir=f'{A}/E14/outputs', date='20260930'),
    'retfound': dict(pi=f'{A}/E19/task1/per_image', bb='retfound', nmc_dir=f'{A}/E14/outputs', date='20260930'),
    'seed43': dict(pi=f'{A}/E26/e18_s43/task1/per_image', bb='resnet50', nmc_dir=f'{A}/E26/outputs/s43', date='20261013'),
    'seed44': dict(pi=f'{A}/E26/e18_s44/task1/per_image', bb='resnet50', nmc_dir=f'{A}/E26/outputs/s44', date='20261013'),
}


def public_jobs(cell):
    """-> list of (site, model_source, per_image path): held-out GDRBench site and DDR for each lodo model."""
    c = CELLS[cell]
    out = []
    for t in SIX:
        out.append((t, f'lodo-{t}', os.path.join(c['pi'], f"S2__{c['bb']}__ce__lodo-{t}__{t}.npz")))
        out.append(('DDR', f'lodo-{t}', os.path.join(c['pi'], f"S2__{c['bb']}__ce__lodo-{t}__DDR.npz")))
    return out


def nmc_runs(cell):
    c = CELLS[cell]
    return [(f'lodo-{t}', f"{c['date']}_GDRNet_ce_{c['bb']}_lodo-{t}") for t in SIX]


def load_public(path):
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    y = z['y'].astype(int)
    return dict(z=z, meta=meta, y=y, pos=y >= 2, E=z['score_E'].astype(np.float64), P2=C18.p2(z['probs_pre']),
                refer0=locked_grade(z['probs_pre'], meta['head']) >= 2)


_NMC = {}


def nmc_set(B=2000):
    """E21 stage-2 main set (draws, patient weights, unit resampling) built once per process."""
    if 'sd' not in _NMC:
        S2A.G['B'] = B
        data = S2A.load_data()
        S2A.G['data'] = data
        _NMC.update(data=data, sd=S2A.build_set('main', data))
    return _NMC['data'], _NMC['sd']


def load_nmc(cell, run):
    data, sd = nmc_set()
    S2A.E14_OUT = CELLS[cell]['nmc_dir']
    E, P2, pred0 = (a[sd['idx']] for a in S2A.load_scores(run, data))
    return dict(E=E, P2=P2, refer0=pred0 >= 2, y=sd['y'], pos=sd['y'] >= 2)


def counts_from_index(R, U):
    return np.vstack([np.ones((1, U))] + [np.bincount(r, minlength=U)[None, :] for r in R]).astype(np.float64)


def ci(r):
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    return (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))) if len(r) else (np.nan, np.nan)


def check_env():
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        assert os.environ.get(v) == '1', v
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''


def prereg_ok(folder, sha):
    assert C21.sha(os.path.join(folder, 'README_prereg_frozen.md')) == sha, 'pre-registration changed'
