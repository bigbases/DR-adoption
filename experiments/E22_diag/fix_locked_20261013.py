"""Post-hoc correction (2026-10-13): locked (M0) prediction in E22 task 1 and E24 public rows.

Bug: E19 per_image `pred_M0` has shape (n_split, n) and holds the M0 grade only for that split's evaluation images
(-1 elsewhere). E22 task 1 and E24 used row 0 for every image, so images outside split 0's evaluation side counted as
'not referred' (DDR: all 8,659 calibration-candidate images). The locked grade is recomputed from the saved
probabilities (CE argmax; CORAL #{P(y>j) > 0.5}); it equals pred_M0 wherever pred_M0 is defined (0 mismatches of
4,247,781). Same weights, seeds and summaries as the original scripts. Original files are left unchanged.

  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python experiments/E22_diag/fix_locked_20261013.py [--procs 30]
"""
import os as _os  # release: path settings (see README, Paths)
PROJ_ROOT = _os.environ.get('DR_PROJ', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
import argparse
import csv
import json
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
for d in ('E18_final', 'E21_nmc', 'E22_diag', 'E23_lastlayer', 'E24_lastlayer_all', 'E25_finetune'):
    sys.path.insert(0, os.path.join(PROJ, 'experiments', d))
import e18_common as C18  # noqa: E402
import e21_common as C21  # noqa: E402
import diag as D22  # noqa: E402
import lastlayer as L23  # noqa: E402
import lastlayer_all as L24  # noqa: E402
from e25_units import locked_grade  # noqa: E402

OUT22 = DR_OUT + '/analyses/E22/correction_20261013'
OUT24 = DR_OUT + '/analyses/E24/correction_20261013'


def job(path):
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    s, bb, hd, src, t = meta['job']
    y = z['y'].astype(int)
    pos = y >= 2
    E = z['score_E'].astype(np.float64)
    P2 = C18.p2(z['probs_pre'])
    ref0 = locked_grade(z['probs_pre'], meta['head']) >= 2
    W = C18.img_weights(meta)
    # ---- E22 task 1 (all images)
    t1 = {}
    se, sp = D22.wsensspec(ref0[None, :], pos, W)
    t1['locked_sens'], t1['locked_spec'] = se[:, 0], sp[:, 0]
    t1['locked_rbacc'] = (se[:, 0] + sp[:, 0]) / 2
    for sc, v in (('E', E), ('P2', P2)):
        t1[f'spec_at_sens85|{sc}'] = D22.spec85(v, pos, W)
        t1[f'O_rbacc|{sc}'] = D22.best_rbacc(v, pos, W)
        t1[f'O_minus_locked|{sc}'] = t1[f'O_rbacc|{sc}'] - t1['locked_rbacc']
    m = dict(setting=s, backbone=bb, head=hd, source=src, target=t, set='-', fgadr_trained=src == 'FGADR')
    # ---- E24 locked level rows (k20, N, half units; same unit counts)
    code, di = meta['set_code'], meta['dom_idx']
    res24 = {}
    for amt in L24.AMT:
        if amt == 'N':
            units = [rep for rep in range(meta['n_split']) for _ in range(L24.N_DRAW_N)]
            rng = np.random.default_rng([L24.SEED, 5, code, di])
            counts = np.vstack([np.ones((1, len(units))),
                                rng.multinomial(len(units), np.full(len(units), 1 / len(units)), size=2000)]).astype(float)
        else:
            units = [rep for rep, li in C18.units(meta, amt)]
            counts = C18.unit_counts(len(units), code, di, amt)
        cache, acc = {}, {}
        for ui, rep in enumerate(units):
            if rep not in cache:
                ev = z['eval_mask'][rep]
                cache[rep] = L23.eval_rows(W[:, ev], None, pos[ev], ref0[ev])
            for k, v in cache[rep].items():
                acc.setdefault(k, np.full((2001, len(units)), np.nan))[:, ui] = v
        for k, M in acc.items():
            res24[('all', amt, 'locked', 'E[y]', k)] = L23.reduce(M, counts)
    return m, t1, res24


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=30)
    a = ap.parse_args()
    os.makedirs(OUT22, exist_ok=True)
    os.makedirs(OUT24, exist_ok=True)
    paths = D22.public_paths()
    with Pool(a.procs) as p:
        res = p.map(job, paths, chunksize=1)
    # E22: public rows recomputed in full (task 1); NMC rows unaffected (taken from the original file)
    rows = D22.site_rows([(m, t1, {}, {}) for m, t1, _ in res])
    rows += [r for r in csv.DictReader(open(DR_OUT + '/analyses/E22/diag_site.csv')) if r['target'] == 'NMC']
    C21.write_csv(os.path.join(OUT22, 'diag_site_corrected.csv'), rows)
    # E24: corrected locked level rows for public targets (model + group)
    cat22 = L24.e22_groups()
    fake = [(dict(setting=m['setting'], backbone=m['backbone'], head=m['head'], source=m['source'], target=m['target'],
                  fgadr=m['fgadr_trained'], set='-'), r24) for m, _, r24 in res]
    rows24 = L24.tidy([(mm, rr) for mm, rr in fake], 'all', cat22)
    C21.write_csv(os.path.join(OUT24, 'locked_corrected_public.csv'), rows24)
    json.dump(dict(time=C21.now(), script_sha256=C21.sha(os.path.abspath(__file__)), n_jobs=len(paths)),
              open(os.path.join(OUT22, 'manifest.json'), 'w'), indent=1)
    print('done', len(rows), len(rows24))


if __name__ == '__main__':
    main()
