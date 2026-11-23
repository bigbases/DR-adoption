"""E11 add-on: grade-weighted bias refit (M4b) and full-head refit (M5b).

Pre-registered in $DR_OUT/analyses/E11_calibration_benchmark/weighted/
README_prereg_frozen.md (sha256 checked below, together with the original
benchmark prereg). Same splits, draws, metrics and torch threads (1) as
analyze_calibration_benchmark.py, which is imported unchanged; M0-M3 and the
original M4/M5 are read from its per_target.json. Writes only under weighted/.

  weight of grade c in the labelled set: N / (G * n_c)   (image-mean weight = 1)
  M4b  CE: 5 biases, weighted CE (W fixed)   CORAL: 4 biases, weighted CORAL loss (s = w'f fixed)
  M5b  CE: W and b, weighted CE + 1e-3 |W|^2

Usage:
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python experiments/E11_calibration_benchmark/analyze_calibration_benchmark_weighted.py
"""
import os as _os  # release: path settings (see README, Paths)
PROJ_ROOT = _os.environ.get('DR_PROJ', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_calibration_benchmark as B   # noqa: E402  splits / draws / metrics / loaders (unchanged)
FCE = B.FCE

BASE = os.path.join(B.SSD, 'analyses', 'E11_calibration_benchmark')
ORIG = os.path.join(BASE, 'benchmark')
OUT = os.path.join(BASE, 'weighted')
PREREG_SHA = 'f36580bb9fedca053b8eb95faed21ad69d2dcecfc99648b324d9ccb2b2c6dcd2'
K = B.K
LABELS = B.LABELS
NEW = ['M4b', 'M5b']
B.OUT = OUT  # B.write_csv writes here


def grade_weights(y):
    n = np.bincount(y, minlength=K).astype(np.float64)
    wc = np.zeros(K)
    wc[n > 0] = len(y) / ((n > 0).sum() * n[n > 0])
    w = wc[y]
    assert abs(w.mean() - 1) < 1e-9
    return w


def fit_bias_ce_w(W_source, X, y, max_iter=200):
    """FCE.optimize_bias_only with per-image grade weights."""
    import torch
    import torch.nn.functional as F
    Wt = torch.tensor(W_source, dtype=torch.float32)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    wt = torch.tensor(grade_weights(y), dtype=torch.float32)
    b = torch.zeros(K, requires_grad=True)
    opt = torch.optim.LBFGS([b], lr=0.1, max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-11)

    def closure():
        opt.zero_grad()
        loss = (wt * F.cross_entropy(Xt @ Wt.t() + b, yt, reduction='none')).sum() / len(yt)
        loss.backward()
        return loss
    opt.step(closure)
    return b.detach().numpy()


def fit_full_ce_w(W_init, b_init, X, y, max_iter=300, wd=1e-3):
    """FCE.optimize_full_head with per-image grade weights."""
    import torch
    import torch.nn.functional as F
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    wt = torch.tensor(grade_weights(y), dtype=torch.float32)
    W = torch.tensor(W_init, dtype=torch.float32, requires_grad=True)
    b = torch.tensor(b_init, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=0.1, max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-11)

    def closure():
        opt.zero_grad()
        ce = (wt * F.cross_entropy(Xt @ W.t() + b, yt, reduction='none')).sum() / len(yt)
        loss = ce + wd * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach().numpy(), b.detach().numpy()


def fit_bias_coral_w(s, y, b0, max_iter=200):
    """B.fit_coral_bias with per-image grade weights."""
    import torch
    import torch.nn.functional as F
    S = torch.tensor(s, dtype=torch.float32)[:, None]
    lev = torch.tensor((y[:, None] > np.arange(K - 1)[None, :]).astype(np.float32))
    wt = torch.tensor(grade_weights(y), dtype=torch.float32)
    b = torch.tensor(b0, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([b], lr=0.1, max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-11)

    def closure():
        opt.zero_grad()
        loss = (wt * F.binary_cross_entropy_with_logits(S + b, lev, reduction='none').sum(1)).sum() / len(y)
        loss.backward()
        return loss
    opt.step(closure)
    return b.detach().numpy().astype(np.float64)


def fit_new(d, lab, ev, which):
    y, X = d['y'], d['X']
    out = {}
    if which == 'weighted':
        if d['head'] == 'ce':
            out['M4b'] = FCE.predict_ce(X[ev], d['W'], fit_bias_ce_w(d['W'], X[lab], y[lab]))
            Wf, bf = fit_full_ce_w(d['W'], d['b'], X[lab], y[lab])
            out['M5b'] = FCE.predict_ce(X[ev], Wf, bf)
        else:
            b = fit_bias_coral_w(d['s'][lab], y[lab], d['b'])
            out['M4b'] = ((d['s'][ev][:, None] + b[None, :]) > 0).sum(1)
    else:  # 'M4': original unweighted bias refit, for the split/thread consistency check
        if d['head'] == 'ce':
            out['M4'] = FCE.predict_ce(X[ev], d['W'], FCE.optimize_bias_only(d['W'], X[lab], y[lab]))
        else:
            b = B.fit_coral_bias(d['s'][lab], y[lab], d['b'])
            out['M4'] = ((d['s'][ev][:, None] + b[None, :]) > 0).sum(1)
    return out


def run_job(job, which='weighted'):
    import torch
    torch.set_num_threads(B.TORCH_THREADS)
    assert torch.get_num_threads() == B.TORCH_THREADS
    d = B.load_job(job)
    y = d['y']
    if d['head'] == 'coral':
        d['s'] = d['X'].astype(np.float64) @ d['w']
    code, di = B.SET_CODE[d['set']], B.DOMS.index(job[4])
    methods = (NEW if d['head'] == 'ce' else ['M4b']) if which == 'weighted' else ['M4']
    acc = {(m, lab): {k: [] for k in B.METRICS} for m in methods for lab in LABELS}
    for rep in range(B.N_SPLIT):
        cal, ev = B.make_split(y, code, di, rep)
        sets = [('half', [cal])] + [(f'k{k}', [B.draw_shots(y, cal, k, code, di, rep, dr)[0]
                                               for dr in range(B.N_DRAW)]) for k in B.KS]
        for lab, lst in sets:
            for item in lst:
                for m, p in fit_new(d, item, ev, which).items():
                    for k2, v in B.metrics(y[ev], p).items():
                        acc[m, lab][k2].append(v)
    allidx = np.arange(len(y))
    for m, p in fit_new(d, allidx, allidx, which).items():
        for k2, v in B.metrics(y, p).items():
            acc[m, 'insample'][k2].append(v)
    return dict(job=list(job), res={f'{m}|{lab}': {k: float(np.mean(v)) for k, v in r.items()}
                                    for (m, lab), r in acc.items()})


def run_m4(job):
    return run_job(job, 'M4')


def main():
    t0 = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
    assert sha(os.path.join(OUT, 'README_prereg_frozen.md')) == PREREG_SHA, 'add-on prereg changed'
    assert sha(os.path.join(ORIG, 'README_prereg_frozen.md')) == B.PREREG_SHA, 'original prereg changed'
    orig = {tuple(o['job']): o for o in json.load(open(os.path.join(ORIG, 'per_target.json')))}
    jobs = B.model_list()
    assert set(orig) == set(jobs)

    # same splits / draws / threads: unweighted M4 recomputed here == original per_target.json
    with Pool(1) as pool:
        m4 = pool.map(run_m4, [B.DET_JOB])[0]
    m4_same = all(m4['res'][k] == orig[B.DET_JOB]['res'][k] for k in m4['res'])
    B.write_csv('check_m4_matches_original.csv', ['job', 'n_keys', 'identical'],
                [['|'.join(B.DET_JOB), len(m4['res']), m4_same]])
    assert m4_same, 'M4 recomputation differs from the original run'

    with Pool(44) as pool:
        out = pool.map(run_job, jobs, chunksize=1)
    json.dump(out, open(os.path.join(OUT, 'per_target.json'), 'w'), indent=0)
    by = {tuple(o['job']): o for o in out}
    with Pool(1) as pool:
        again = pool.map(run_job, [B.DET_JOB])[0]
    det_same = json.dumps(again, sort_keys=True) == json.dumps(by[B.DET_JOB], sort_keys=True)
    B.write_csv('check_determinism.csv', ['job', 'torch_threads', 'identical_rerun'],
                [['|'.join(B.DET_JOB), B.TORCH_THREADS, det_same]])
    assert det_same, 'rerun differs'

    # merged view: original methods + M4b/M5b
    for j in jobs:
        by[j]['res'] = {**orig[j]['res'], **by[j]['res']}
    rows = []
    for o in out:
        for key, r in o['res'].items():
            m, lab = key.split('|')
            if m in NEW:
                rows += [[*o['job'], m, lab, k, v] for k, v in r.items()]
    B.write_csv('per_target_long.csv', ['setting', 'backbone', 'head', 'source', 'target', 'method', 'label',
                                        'metric', 'value'], rows)

    cells = sorted({B.cell_key(j) for j in jobs}, key=lambda c: (c[0], B.BBS.index(c[1]), c[2]))
    members = {c: [by[j] for j in jobs if B.cell_key(j) == c] for c in cells}
    master = []
    for c in cells:
        ms = members[c]
        for m in NEW:
            for lab in LABELS:
                key = f'{m}|{lab}'
                if key not in ms[0]['res']:
                    continue
                for met in B.METRICS:
                    v = np.array([o['res'][key][met] for o in ms])
                    d0 = v - np.array([o['res'][f'M0|{lab}'][met] for o in ms])
                    master.append([*c, m, lab, met, float(v.mean()), float(v.std()), len(v),
                                   float(d0.mean()), int((d0 > 0).sum())])
    B.write_csv('master_table_weighted.csv', ['setting', 'backbone', 'head', 'method', 'label', 'metric', 'mean',
                                              'sd', 'n_targets', 'mean_diff_vs_M0', 'n_pos_vs_M0'], master)

    def diffs(c, a, b, lab, met='bacc'):
        return np.array([o['res'][f'{a}|{lab}'][met] - o['res'][f'{b}|{lab}'][met] for o in members[c]])

    from scipy.stats import binomtest
    h2 = []
    for c in cells:
        for lab in ('k5', 'k20', 'half'):
            for a in ('M3', 'M2'):
                r = []
                for ref in ('M4', 'M4b'):
                    dd = diffs(c, a, ref, lab)
                    npos, nneg = int((dd > 0).sum()), int((dd < 0).sum())
                    p = float(binomtest(npos, npos + nneg, 0.5).pvalue) if c[0] == 'S1' and npos + nneg else None
                    m = float(dd.mean())
                    r += [m, npos, p, B.h2_verdict(m), B.borderline(m, (-0.01, 0.01))]
                h2.append([*c, lab, a, len(dd), *r])
    B.write_csv('H2b_side_by_side.csv',
                ['setting', 'backbone', 'head', 'label', 'boundary', 'n_targets',
                 'M4_mean_diff', 'M4_n_pos', 'M4_sign_p_S1', 'M4_verdict', 'M4_borderline',
                 'M4b_mean_diff', 'M4b_n_pos', 'M4b_sign_p_S1', 'M4b_verdict', 'M4b_borderline'], h2)

    h4 = []
    for c in cells:
        if c[2] != 'ce':
            continue
        for lab in LABELS[:-1]:
            best = max(('M1', 'M1q', 'M2', 'M3'),
                       key=lambda m: np.mean([o['res'][f'{m}|{lab}']['bacc'] for o in members[c]]))
            d5, d5b = diffs(c, 'M5', best, lab), diffs(c, 'M5b', best, lab)
            h4.append([*c, lab, best, float(d5.mean()), int((d5 > 0).sum()), float(d5b.mean()),
                       int((d5b > 0).sum()), len(d5)])
    B.write_csv('H4b_side_by_side.csv', ['setting', 'backbone', 'head', 'label', 'best_boundary_method',
                                         'M5_mean_diff', 'M5_n_pos', 'M5b_mean_diff', 'M5b_n_pos', 'n_targets'], h4)

    me = os.path.abspath(__file__)
    json.dump(dict(script=os.path.relpath(me, B.PROJ), script_sha256=sha(me),
                   base_script_sha256=sha(os.path.abspath(B.__file__)),
                   prereg='README_prereg_frozen.md', prereg_sha256=PREREG_SHA,
                   original_prereg_sha256=B.PREREG_SHA, torch_threads=B.TORCH_THREADS, seed=B.SEED,
                   n_split=B.N_SPLIT, n_draw=B.N_DRAW, ks=B.KS, n_jobs=len(out),
                   check_job='|'.join(B.DET_JOB), m4_matches_original=m4_same, determinism_identical=det_same,
                   start=t0, finish=time.strftime('%Y-%m-%d %H:%M:%S %Z')),
              open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1)
    for r in h2:
        print('H2b', r)
    for r in h4:
        print('H4b', r)


if __name__ == '__main__':
    main()
