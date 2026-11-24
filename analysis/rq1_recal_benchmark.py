"""recal_benchmark: one protocol for every post-hoc calibration on every saved model output.

Pre-registered in $DR_OUT/results/recal_benchmark/benchmark/
README_prereg_frozen.md (sha256 checked below). No training, no GPU; reads
existing outputs only.

  S1  single-source ERM, 3 backbones x {CORAL (last), CE (best)} x 6 sources, 5 targets each
  S2  GDRNet ResNet-50 LODO (last), 6 targets        (multisource ordinal_recalib target_outputs)
  S3  GDRNet ResNet-50 all-6 (last), 6 crossval sets (pooled per_domain_boundary outputs)

  E = sum_j j * p_j (CE softmax; CORAL p_j from cumulative sigmoid differences)
  target -> calibration half / evaluation half (grade-stratified), 20 splits
  label amount: k-shot (k per grade from the calibration half, 10 draws), half, in-sample
  M0 raw | M1 cuts .5/1.5/2.5/3.5 | M1q quantile cuts | M2 midpoint | M3 grid search
  M4 bias refit (CE: 5 biases, CE loss; CORAL: 4 biases, CORAL loss) | M5 CE full head

Usage:
  python analysis/rq1_recal_benchmark.py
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
from multiprocessing import Pool

import numpy as np

PROJ = PROJ_ROOT
import lib_recal_ordinal as FC          # noqa: E402  midpoint / oracle / quantile / predict (unchanged)
import lib_recal_ce as FCE            # noqa: E402  bias-only / full head (unchanged)
import lib_site_boundary as PDB   # noqa: E402  fit_c2 = vectorised FC.oracle_boundaries

SSD = DR_OUT
OUT = os.path.join(SSD, 'results', 'recal_benchmark', 'benchmark')
PREREG_SHA = '9a3b34bc839d99a6ab372e1d4629eaf505c6a8b17f233de1e32aa80434cf483f'
DOMS = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
BBS = ['resnet50', 'vit', 'retfound']
K = 5
SEED = 20260929
N_SPLIT = 20
N_DRAW = 10
KS = [1, 5, 10, 20]
LABELS = ['k1', 'k5', 'k10', 'k20', 'half', 'insample']
METHODS = ['M0', 'M1', 'M1q', 'M2', 'M3', 'M4', 'M5']
METRICS = ['bacc', 'f1', 'qwk', 'ref_sens', 'ref_spec', 'ref_bacc', 'ref_alarm']
ORDER = ['auc_cut1', 'auc_cut2', 'auc_cut3', 'auc_cut4', 'auc_mean', 'spearman']
SET_CODE = {'full': 0, 'crossval': 1}
TORCH_THREADS = 1   # LBFGS results depend on the thread count (step 0: up to ~0.007 on S1 CE)
LBFGS_NOISE = 0.007  # verdicts within this of a cut-off are flagged as borderline
DET_JOB = ('S2', 'resnet50', 'ce', 'lodo-IDRID', 'IDRID')  # rerun in a fresh process to check determinism


# ------------------------------------------------------------------ inputs
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def coral_probs(logits):
    c = 1 / (1 + np.exp(-logits.astype(np.float64)))
    p = np.empty((len(c), K))
    p[:, 0] = 1 - c[:, 0]
    p[:, 1:K - 1] = c[:, :-1] - c[:, 1:]
    p[:, K - 1] = c[:, -1]
    return p


def load_torch(p):
    import torch
    return {k: v.numpy() for k, v in torch.load(p, map_location='cpu').items()}


def model_list():
    """(setting, backbone, head, source, target, loader-args)."""
    jobs = []
    for bb in BBS:
        for head in ('coral', 'ce'):
            for src in DOMS:
                for t in DOMS:
                    if t != src:
                        jobs.append(('S1', bb, head, src, t))
    jobs += [('S2', 'resnet50', 'ce', f'lodo-{t}', t) for t in DOMS]
    jobs += [('S3', 'resnet50', 'ce', 'all6', t) for t in DOMS]
    return jobs


def load_job(job):
    setting, bb, head, src, t = job
    if setting == 'S1':
        rid = f"{'20260821_ERM_coral' if head == 'coral' else '20260911_ERM_ce'}_{bb}_single-{src}"
        f = np.load(os.path.join(SSD, 'runs', rid, 'all_domains.npz'))
        m = f['domains'] == [str(n) for n in f['domain_names']].index(t)
        X, L, y = f['feats'][m], f['logits'][m], f['labels'][m].astype(int)
        # outputs were written with CORAL = last head, CE = best head (checked in step 0)
        hd = load_torch(os.path.join(SSD, 'runs', rid, ('last' if head == 'coral' else 'best') + '_head.pth'))
        if head == 'coral':
            w, b = hd['fc.weight'].astype(np.float64), hd['biases'].astype(np.float64)
            assert np.abs(X @ w.T + b - L).max() < 1e-3
            return dict(y=y, X=X, logits=L, head='coral', w=w.ravel(), b=b, set='full', run=rid)
        W, b = hd['weight'], hd['bias']
        assert np.abs(X.astype(np.float64) @ W.T + b - L).max() < 1e-3
        return dict(y=y, X=X, logits=L, head='ce', W=W, b=b, set='full', run=rid)
    if setting == 'S2':
        rid = f'20260901_GDRNet_ce_resnet50_lodo-{t}'
        f = np.load(os.path.join(SSD, 'results', 'outputs_multisource', 'ordinal_recalib', 'target_outputs', rid + '.npz'))
        return dict(y=f['labels'].astype(int), X=f['feats'], logits=f['logits'], head='ce',
                    W=f['W'], b=f['b'], set='full', run=rid)
    f = np.load(os.path.join(SSD, 'results', 'outputs_pooled', 'per_domain_boundary', 'outputs', 'last_outputs.npz'))
    return dict(y=f[f'{t}/crossval/labels'].astype(int), X=f[f'{t}/crossval/feats'],
                logits=f[f'{t}/crossval/logits'], head='ce', W=f['W'], b=f['b'], set='crossval',
                run='20260909_GDRNet_ce_resnet50_all6/last')


# ------------------------------------------------------------------ splits
def make_split(y, set_code, dom_idx, rep):
    rng = np.random.default_rng([SEED, set_code, dom_idx, rep])
    cal = []
    for c in range(K):
        idx = rng.permutation(np.where(y == c)[0])
        cal.extend(idx[:len(idx) // 2])
    cal = np.sort(np.array(cal, int))
    ev = np.setdiff1d(np.arange(len(y)), cal)
    assert len(np.intersect1d(cal, ev)) == 0 and len(cal) + len(ev) == len(y)
    return cal, ev


def draw_shots(y, cal, k, set_code, dom_idx, rep, draw):
    rng = np.random.default_rng([SEED, set_code, dom_idx, rep, k, draw])
    shot, short = [], []
    for c in range(K):
        pool = cal[y[cal] == c]
        n = min(k, len(pool))
        if n < k:
            short.append((c, len(pool)))
        if n:
            shot.extend(rng.choice(pool, size=n, replace=False))
    shot = np.array(shot, int)
    assert np.isin(shot, cal).all()
    return shot, short


# ------------------------------------------------------------------ methods
def fit_coral_bias(s, y, b0, max_iter=200):
    """4 CORAL biases by the CORAL loss (sum of cumulative BCEs), s = w'f fixed."""
    import torch
    import torch.nn.functional as F
    S = torch.tensor(s, dtype=torch.float32)[:, None]
    lev = torch.tensor((y[:, None] > np.arange(K - 1)[None, :]).astype(np.float32))
    b = torch.tensor(b0, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([b], lr=0.1, max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-11)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(S + b, lev, reduction='none').sum(1).mean()
        loss.backward()
        return loss
    opt.step(closure)
    return b.detach().numpy().astype(np.float64)


def metrics(y, p):
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
    pos, ref = y >= 2, p >= 2
    sens, spec = float(ref[pos].mean()), float((~ref[~pos]).mean())
    return dict(bacc=float(balanced_accuracy_score(y, p)),
                f1=float(f1_score(y, p, average='macro', labels=list(range(K)), zero_division=0)),
                qwk=float(cohen_kappa_score(y, p, weights='quadratic', labels=list(range(K)))),
                ref_sens=sens, ref_spec=spec, ref_bacc=(sens + spec) / 2, ref_alarm=float(ref.mean()))


def order_metrics(E, y):
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    a = [float(roc_auc_score(y >= k, E)) for k in range(1, K)]
    return dict(auc_cut1=a[0], auc_cut2=a[1], auc_cut3=a[2], auc_cut4=a[3], auc_mean=float(np.mean(a)),
                spearman=float(spearmanr(E, y)[0]))


def label_free(d, E, ev, cal_unlab):
    """M0, M1, M1q predictions on ev (M1q cuts from unlabelled calibration E)."""
    return dict(M0=d['raw'][ev], M1=FC.predict_with_boundaries(E[ev], [0.5, 1.5, 2.5, 3.5]),
                M1q=FC.predict_with_boundaries(E[ev], FC.quantile_boundaries(E[cal_unlab])))


def labelled(d, E, lab, ev):
    """M2-M5 fitted on labelled index set lab, predicted on ev."""
    y, X = d['y'], d['X']
    out = dict(M2=FC.predict_with_boundaries(E[ev], FC.estimate_boundaries_midpoint(E[lab], y[lab])),
               M3=FC.predict_with_boundaries(E[ev], PDB.fit_c2(E[lab], y[lab])))
    if d['head'] == 'ce':
        out['M4'] = FCE.predict_ce(X[ev], d['W'], FCE.optimize_bias_only(d['W'], X[lab], y[lab]))
        Wf, bf = FCE.optimize_full_head(d['W'], d['b'], X[lab], y[lab])
        out['M5'] = FCE.predict_ce(X[ev], Wf, bf)
    else:
        b = fit_coral_bias(d['s'][lab], y[lab], d['b'])
        out['M4'] = ((d['s'][ev][:, None] + b[None, :]) > 0).sum(1)
    return out


# ------------------------------------------------------------------ one model x target
def run_job(job):
    import torch
    torch.set_num_threads(TORCH_THREADS)
    assert torch.get_num_threads() == TORCH_THREADS
    d = load_job(job)
    y = d['y']
    if d['head'] == 'ce':
        d['E'] = softmax(d['logits'].astype(np.float64)) @ np.arange(K)
        d['raw'] = d['logits'].argmax(1)
    else:
        d['E'] = coral_probs(d['logits']) @ np.arange(K)
        d['s'] = d['X'].astype(np.float64) @ d['w']
        d['raw'] = (d['logits'] > 0).sum(1)
    E = d['E']
    code, di = SET_CODE[d['set']], DOMS.index(job[4])

    acc = {(m, lab): {k: [] for k in METRICS} for m in METHODS for lab in LABELS}
    oq = {k: [] for k in ORDER}
    short = {k: 0 for k in KS}
    for rep in range(N_SPLIT):
        cal, ev = make_split(y, code, di, rep)
        for k, v in order_metrics(E[ev], y[ev]).items():
            oq[k].append(v)
        lf = {m: metrics(y[ev], p) for m, p in label_free(d, E, ev, cal).items()}
        sets = [('half', [cal])] + [(f'k{k}', [draw_shots(y, cal, k, code, di, rep, dr) for dr in range(N_DRAW)])
                                    for k in KS]
        for lab, lst in sets:
            for item in lst:
                if lab != 'half':
                    item, sh = item
                    short[int(lab[1:])] += len(sh)
                for m, r in lf.items():
                    for k2, v in r.items():
                        acc[m, lab][k2].append(v)
                for m, p in labelled(d, E, item, ev).items():
                    for k2, v in metrics(y[ev], p).items():
                        acc[m, lab][k2].append(v)
    allidx = np.arange(len(y))
    ins = {**label_free(d, E, allidx, allidx), **labelled(d, E, allidx, allidx)}
    for m, p in ins.items():
        for k2, v in metrics(y, p).items():
            acc[m, 'insample'][k2].append(v)
    res = {f'{m}|{lab}': {k: float(np.mean(v)) for k, v in r.items()} for (m, lab), r in acc.items() if r['bacc']}
    # grid-search check: vectorised fit == FC.oracle_boundaries on the in-sample fit
    fast, orig = PDB.fit_c2(E, y), FC.oracle_boundaries(E, y)
    return dict(job=list(job), run=d['run'], n=int(len(y)), n_eval=int(len(y) - len(y) // 2),
                res=res, order={k: float(np.mean(v)) for k, v in oq.items()},
                order_insample=order_metrics(E, y), short=short,
                grid_identical=bool(np.array_equal(np.asarray(fast), np.asarray(orig))))


# ------------------------------------------------------------------ aggregation / hypotheses
def cell_key(job):
    return tuple(job[:3])  # setting, backbone, head


def h1_verdict(diffs):
    m, n, npos = float(np.mean(diffs)), len(diffs), int(sum(x > 0 for x in diffs))
    need = int(np.ceil(2 * n / 3))
    if m >= 0.02 and npos >= need:
        v = 'meaningful gain without retraining'
    elif m >= 0.02:
        v = f'criterion not met (mean >= +0.02, positive {npos}/{n})'
    elif m >= 0:
        v = 'small gain'
    else:
        v = 'no gain'
    return m, npos, n, v, borderline(m, (0.0, 0.02))


def h2_verdict(m):
    if abs(m) <= 0.01:
        return 'equivalent'
    return 'ordinal boundary better' if m > 0 else 'bias correction better'


def borderline(m, cuts):
    near = [c for c in cuts if abs(m - c) <= LBFGS_NOISE]
    return f'borderline (criterion {"/".join(f"{c:+.2f}" for c in near)} ±{LBFGS_NOISE})' if near else ''


def write_csv(name, header, rows):
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    t0 = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    frozen = os.path.join(OUT, 'README_prereg_frozen.md')
    assert hashlib.sha256(open(frozen, 'rb').read()).hexdigest() == PREREG_SHA, 'prereg changed'
    # step 0: S1 CORAL / S2 / S3 match at 4 dp; S1 CE differs by LBFGS thread-count rounding only
    # (threads_recheck.csv; accepted by the user, recorded in the prereg)
    rp = os.path.join(SSD, 'results', 'recal_benchmark', 'reproduce')
    if os.path.exists(os.path.join(rp, 'reproduce_check.csv')):
        rep = {r['setting']: r['all_match_4dp'] for r in csv.DictReader(open(os.path.join(rp, 'reproduce_check.csv')))}
        assert all(v == 'yes' for k, v in rep.items() if not k.startswith('S1 CE')), 'step 0 not passed'
        assert all(r['all_match_4dp'] == 'yes' for r in csv.DictReader(open(os.path.join(rp, 'threads_recheck.csv'))))
    else:
        print('step 0 (reproduction of the pilot results) not available: skipped')

    # S1 and S2 share the full-domain splits: same images in the same order
    ref = {}
    for job in model_list():
        if job[0] in ('S1', 'S2'):
            y = load_job(job)['y']
            ref.setdefault(job[4], y)
            assert np.array_equal(ref[job[4]], y), job

    jobs = model_list()
    with Pool(44) as pool:
        out = pool.map(run_job, jobs, chunksize=1)
    by = {tuple(o['job']): o for o in out}
    json.dump(out, open(os.path.join(OUT, 'per_target.json'), 'w'), indent=0)
    # determinism: same input, fresh process, same numbers
    with Pool(1) as pool:
        again = pool.map(run_job, [DET_JOB])[0]
    det_same = json.dumps(again, sort_keys=True) == json.dumps(by[DET_JOB], sort_keys=True)
    write_csv('check_determinism.csv', ['job', 'torch_threads', 'identical_rerun'],
              [['|'.join(DET_JOB), TORCH_THREADS, det_same]])
    assert det_same, 'rerun differs'

    # per-target long table
    rows = []
    for o in out:
        s, bb, hd, src, t = o['job']
        for key, r in o['res'].items():
            m, lab = key.split('|')
            rows += [[s, bb, hd, src, t, m, lab, k, v] for k, v in r.items()]
    write_csv('per_target_long.csv', ['setting', 'backbone', 'head', 'source', 'target', 'method', 'label',
                                      'metric', 'value'], rows)

    cells = sorted({cell_key(o['job']) for o in out}, key=lambda c: (c[0], BBS.index(c[1]), c[2]))
    members = {c: [o for o in out if cell_key(o['job']) == c] for c in cells}

    # master table: mean, sd (ddof=0) across targets, and (method - M0) sign count
    master = []
    for c in cells:
        ms = members[c]
        for m in METHODS:
            for lab in LABELS:
                key = f'{m}|{lab}'
                if key not in ms[0]['res']:
                    continue
                for met in METRICS:
                    v = np.array([o['res'][key][met] for o in ms])
                    d0 = v - np.array([o['res'][f'M0|{lab}'][met] for o in ms])
                    master.append([*c, m, lab, met, float(v.mean()), float(v.std()), len(v),
                                   float(d0.mean()), int((d0 > 0).sum())])
    write_csv('master_table.csv', ['setting', 'backbone', 'head', 'method', 'label', 'metric', 'mean', 'sd',
                                   'n_targets', 'mean_diff_vs_M0', 'n_pos_vs_M0'], master)

    # order quality (label-free): per cell, eval-half average and in-sample
    oq = []
    for c in cells:
        for basis, key in (('eval_half_mean', 'order'), ('insample', 'order_insample')):
            for met in ORDER:
                v = np.array([o[key][met] for o in members[c]])
                oq.append([*c, basis, met, float(v.mean()), float(v.std()), len(v)])
    write_csv('order_quality.csv', ['setting', 'backbone', 'head', 'basis', 'metric', 'mean', 'sd', 'n_targets'], oq)

    def diffs(c, a, b, lab, met='bacc'):
        return np.array([o['res'][f'{a}|{lab}'][met] - o['res'][f'{b}|{lab}'][met] for o in members[c]])

    # H1
    h1 = []
    for c in cells:
        m, npos, n, v, bl = h1_verdict(diffs(c, 'M3', 'M0', 'half'))
        h1.append([*c, m, npos, n, v, bl])
    write_csv('H1_M3_minus_M0_half.csv', ['setting', 'backbone', 'head', 'mean_diff', 'n_pos', 'n_targets', 'verdict',
                                          'borderline'], h1)

    # H2
    from scipy.stats import binomtest
    h2 = []
    for c in cells:
        for lab in ('k5', 'k20', 'half'):
            for a in ('M3', 'M2'):
                dd = diffs(c, a, 'M4', lab)
                npos, nneg = int((dd > 0).sum()), int((dd < 0).sum())
                p = float(binomtest(npos, npos + nneg, 0.5).pvalue) if c[0] == 'S1' and npos + nneg else None
                m = float(dd.mean())
                h2.append([*c, lab, f'{a}-M4', m, npos, len(dd), p, h2_verdict(m), borderline(m, (-0.01, 0.01))])
    write_csv('H2_boundary_vs_bias.csv', ['setting', 'backbone', 'head', 'label', 'contrast', 'mean_diff', 'n_pos',
                                          'n_targets', 'sign_test_p_S1_only', 'verdict', 'borderline'], h2)

    # H3
    h3 = [[r[0], r[3], r[4], r[5]] for r in h1 if r[0] in ('S2', 'S3')]
    write_csv('H3_S2_vs_S3.csv', ['setting', 'mean_M3_minus_M0_half', 'n_pos', 'n_targets'], h3)

    # H4 (CE cells only): M5 - best boundary method (highest across-target mean bAcc among M1, M1q, M2, M3)
    h4 = []
    for c in cells:
        if c[2] != 'ce':
            continue
        for lab in LABELS[:-1]:
            best = max(('M1', 'M1q', 'M2', 'M3'),
                       key=lambda m: np.mean([o['res'][f'{m}|{lab}']['bacc'] for o in members[c]]))
            dd = diffs(c, 'M5', best, lab)
            h4.append([*c, lab, best, float(dd.mean()), int((dd > 0).sum()), len(dd)])
    write_csv('H4_M5_minus_best_boundary.csv', ['setting', 'backbone', 'head', 'label', 'best_boundary_method',
                                                'mean_diff', 'n_pos', 'n_targets'], h4)

    # k-shot shortfall and grid check
    write_csv('kshot_shortfall.csv', ['setting', 'backbone', 'head', 'source', 'target', 'k', 'n_grade_draws_short',
                                      'of_grade_draws'],
              [[*o['job'], k, o['short'][k], N_SPLIT * N_DRAW * K] for o in out for k in KS if o['short'][k]])
    write_csv('check_grid_fast_vs_original.csv', ['setting', 'backbone', 'head', 'source', 'target', 'identical'],
              [[*o['job'], o['grid_identical']] for o in out])

    me = os.path.abspath(__file__)
    json.dump(dict(script=os.path.relpath(me, REPO), script_sha256=hashlib.sha256(open(me, 'rb').read()).hexdigest(),
                   prereg='README_prereg_frozen.md', prereg_sha256=PREREG_SHA, seed=SEED, n_split=N_SPLIT,
                   n_draw=N_DRAW, ks=KS, torch_threads=TORCH_THREADS, lbfgs_noise=LBFGS_NOISE,
                   determinism_job='|'.join(DET_JOB), determinism_identical=det_same, runs=sorted({o['run'] for o in out}), n_jobs=len(out),
                   grid_all_identical=all(o['grid_identical'] for o in out),
                   start=t0, finish=time.strftime('%Y-%m-%d %H:%M:%S %Z')),
              open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1)
    for r in h1:
        print('H1', r)
    for r in h2:
        print('H2', r)
    for r in h4:
        print('H4', r)


if __name__ == '__main__':
    main()
