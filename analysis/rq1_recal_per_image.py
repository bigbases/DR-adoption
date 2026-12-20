"""per_image_lesion task 1: rerun the recal_benchmark benchmark (M0-M5) and the weighted add-on (M4b, M5b) with
per-image outputs saved, check the rerun against the recal_benchmark files, and add image-level
bootstrap CIs. CPU only, torch threads = 1, no training.

Everything that defines the recal_benchmark protocol is imported unchanged from
analysis/rq1_recal_benchmark.py (splits B.make_split, k-shot draws B.draw_shots,
M0-M5 via the same FC/FCE/PDB calls as B.labelled, M4b/M5b via the weighted script's
fit functions, metrics B.metrics, seed 20260929, 20 splits x 10 draws, k = 1/5/10/20).
Both recal_benchmark prereg files are sha256-checked before running.

Models and targets come from config_models_recal_benchmark.json. The default config reproduces the
recal_benchmark job list exactly (asserted); new models (backbones ViT-B/16 / RETFound GDRNet) or a new
domain (DDR, appended to `domains` so existing seeds do not move) are added there.

Stages
  run    fit every method, save per-image npz per job + per_target.json (same layout as recal_benchmark)
  check  compare per_target.json with recal_benchmark benchmark/ and weighted/ per_target.json
  boot   image-level bootstrap (2,000, percentile) of bAcc / referral sens / spec / bAcc,
         method - M0 differences from the same resamples; per job and per cell
         (setting x backbone x head, mean over targets; never across backbones)

Bootstrap: one multinomial resample weight vector per replicate over all images of the
target set (seeded by set and domain, so every model on the same target shares it);
each split's evaluation half uses those weights. Fitted boundaries/heads are held
fixed (only evaluation-image variability is covered). insample is not bootstrapped.

Usage:
  env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python analysis/rq1_recal_per_image.py all [--config C] [--out DIR] [--procs 40]
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = PROJ_ROOT
import rq1_recal_benchmark as B            # noqa: E402  (unchanged)
import rq1_recal_benchmark_weighted as WT  # noqa: E402  (unchanged; sets B.OUT, unused here)
FC, FCE, PDB = B.FC, B.FCE, B.PDB

SSD = B.SSD
recal_benchmark = os.path.join(SSD, 'results', 'recal_benchmark')
DEFAULT_CFG = os.path.join(HERE, 'config_models_recal_benchmark.json')
DEFAULT_OUT = os.path.join(SSD, 'results', 'per_image_lesion', 'task1')
GDR = os.path.join(PROJ, 'datasets', 'GDRBench')
K = B.K
LSETS = [('half', 0)] + [(f'k{k}', dr) for k in B.KS for dr in range(B.N_DRAW)]
LF = ['M0', 'M1', 'M1q']
LAB = {'ce': ['M2', 'M3', 'M4', 'M5', 'M4b', 'M5b'], 'coral': ['M2', 'M3', 'M4', 'M4b']}
PROB = ['M5', 'M5b']
BOOT_LABELS = ['half', 'k1', 'k5', 'k10', 'k20']
BOOT_METRICS = ['bacc', 'ref_sens', 'ref_spec', 'ref_bacc']
N_BOOT = 2000
BOOT_SEED = 20260930

CFG = None  # set in main / worker initializer


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def jkey(job):
    return '__'.join(job)


# ------------------------------------------------------------------ config -> jobs
def expand(cfg):
    doms = cfg['domains']
    jobs = []
    for ei, e in enumerate(cfg['models']):
        if e['loader'] == 'single_source_npz':
            for bb in e['backbones']:
                for hd in e['heads']:
                    for src in e['sources']:
                        tg = [t for t in doms if t != src] if e['targets'] == 'all_but_source' else e['targets']
                        jobs += [dict(job=(e['setting'], bb, hd, src, t), entry=ei) for t in tg]
        else:
            jobs += [dict(job=(e['setting'], e['backbone'], e['head'], e['source'].format(t=t), t), entry=ei)
                     for t in e['targets']]
    return jobs


def split_images(t):
    paths, ys = [], []
    for part in ('train', 'crossval'):
        for l in open(os.path.join(GDR, 'splits', f'{t}_{part}.txt')):
            if l.strip():
                p, y = l.split()
                paths.append(os.path.join(GDR, 'images', p))
                ys.append(int(y))
    return np.array(paths), np.array(ys)


def load(jd):
    setting, bb, hd, src, t = jd['job']
    e = CFG['models'][jd['entry']]
    L = e['loader']
    if L == 'single_source_npz':
        rid = e['run'][hd].format(bb=bb, src=src)
        f = np.load(os.path.join(SSD, 'runs', rid, 'all_domains.npz'))
        m = f['domains'] == [str(n) for n in f['domain_names']].index(t)
        X, lg, y = f['feats'][m], f['logits'][m], f['labels'][m].astype(int)
        hdw = B.load_torch(os.path.join(SSD, 'runs', rid, e['head_ckpt'][hd] + '_head.pth'))
        imgs, ys = split_images(t)
        assert np.array_equal(ys, y), 'split-file order != npz order'
        if hd == 'coral':
            w, b = hdw['fc.weight'].astype(np.float64), hdw['biases'].astype(np.float64)
            assert np.abs(X @ w.T + b - lg).max() < 1e-3
            return dict(y=y, X=X, logits=lg, head='coral', w=w.ravel(), b=b, set='full', run=rid, images=imgs)
        W, b = hdw['weight'], hdw['bias']
        assert np.abs(X.astype(np.float64) @ W.T + b - lg).max() < 1e-3
        return dict(y=y, X=X, logits=lg, head='ce', W=W, b=b, set='full', run=rid, images=imgs)
    if L == 'target_outputs_npz':
        rid = e['run'].format(t=t)
        f = np.load(e['path'].format(run=rid, t=t))
        return dict(y=f['labels'].astype(int), X=f['feats'], logits=f['logits'], head='ce', W=f['W'], b=f['b'],
                    set='full', run=rid, images=np.array([str(p) for p in f['images']]))
    if L == 'all6_crossval_npz':
        f = np.load(e['path'])
        return dict(y=f[f'{t}/crossval/labels'].astype(int), X=f[f'{t}/crossval/feats'],
                    logits=f[f'{t}/crossval/logits'], head='ce', W=f['W'], b=f['b'], set='crossval',
                    run=e['run'], images=np.array([str(p) for p in f[f'{t}/crossval/images']]))
    if L == 'backbones_outputs':  # prepared for backbones / DDR, not run in per_image_lesion
        rid = e['run'].format(t=t)
        f = np.load(e['path'].format(run=rid, t=t))
        sel = np.ones(len(f['labels']), bool) if e['set'] == 'full' else np.array([str(s) == 'crossval' for s in f['split']])
        X, lg, y = f['feats'][sel], f['logits'][sel], f['labels'][sel].astype(int)
        imgs = np.array([str(p) for p in f['images'][sel]])
        if str(f['head']) == 'coral':
            w, b = f['w'].astype(np.float64).ravel(), f['biases'].astype(np.float64)
            assert np.abs((X.astype(np.float64) @ w)[:, None] + b[None, :] - lg).max() < 1e-3
            return dict(y=y, X=X, logits=lg, head='coral', w=w, b=b, set=e['set'], run=rid, images=imgs)
        return dict(y=y, X=X, logits=lg, head='ce', W=f['W'], b=f['b'], set=e['set'], run=rid, images=imgs)
    raise ValueError(L)


def prepare(d):
    if d['head'] == 'ce':
        d['probs_pre'] = B.softmax(d['logits'].astype(np.float64))
        d['raw'] = d['logits'].argmax(1)
    else:
        d['probs_pre'] = B.coral_probs(d['logits'])
        d['s'] = d['X'].astype(np.float64) @ d['w']
        d['raw'] = (d['logits'] > 0).sum(1)
    d['E'] = d['probs_pre'] @ np.arange(K)
    return d


# ------------------------------------------------------------------ fitting (same calls as recal_benchmark)
def fit_all(d, E, lab, ev):
    """B.labelled + WT.fit_new('weighted'), keeping M5/M5b probabilities."""
    y, X = d['y'], d['X']
    out = dict(M2=FC.predict_with_boundaries(E[ev], FC.estimate_boundaries_midpoint(E[lab], y[lab])),
               M3=FC.predict_with_boundaries(E[ev], PDB.fit_c2(E[lab], y[lab])))
    pr = {}
    if d['head'] == 'ce':
        out['M4'] = FCE.predict_ce(X[ev], d['W'], FCE.optimize_bias_only(d['W'], X[lab], y[lab]))
        for m, fit in (('M5', FCE.optimize_full_head), ('M5b', WT.fit_full_ce_w)):
            if m == 'M5b':
                out['M4b'] = FCE.predict_ce(X[ev], d['W'], WT.fit_bias_ce_w(d['W'], X[lab], y[lab]))
            Wf, bf = fit(d['W'], d['b'], X[lab], y[lab])
            lg = X[ev] @ Wf.T + bf                      # = FCE.predict_ce before argmax
            out[m] = lg.argmax(axis=1)
            pr[m] = B.softmax(lg.astype(np.float64))
    else:
        b = B.fit_coral_bias(d['s'][lab], y[lab], d['b'])
        out['M4'] = ((d['s'][ev][:, None] + b[None, :]) > 0).sum(1)
        b = WT.fit_bias_coral_w(d['s'][lab], y[lab], d['b'])
        out['M4b'] = ((d['s'][ev][:, None] + b[None, :]) > 0).sum(1)
    return out, pr


def run_job(jd, out_dir=None):
    import torch
    torch.set_num_threads(B.TORCH_THREADS)
    assert torch.get_num_threads() == B.TORCH_THREADS
    job = jd['job']
    d = prepare(load(jd))
    if jd.get('check_recal_bench_loader'):
        ref = B.load_job(job)
        for k in ('y', 'X', 'logits'):
            assert np.array_equal(ref[k], d[k]), (job, k)
    y, E = d['y'], d['E']
    code, di = B.SET_CODE[d['set']], CFG['domains'].index(job[4])
    methods = LF + LAB[d['head']]
    cal0, ev0 = B.make_split(y, code, di, 0)
    R, NL, ne = B.N_SPLIT, len(LSETS), len(ev0)
    S = dict(idx_cal=np.zeros((R, len(cal0)), np.int32), idx_eval=np.zeros((R, ne), np.int32))
    for k in B.KS:
        S[f'shots_k{k}'] = np.full((R, B.N_DRAW, K * k), -1, np.int32)
    for m in LF:
        S[f'pred_{m}'] = np.zeros((R, ne), np.int8)
    for m in LAB[d['head']]:
        S[f'pred_{m}'] = np.zeros((R, NL, ne), np.int8)
    for m in PROB if d['head'] == 'ce' else []:
        S[f'prob_{m}'] = np.zeros((R, NL, ne, K), np.float32)

    acc = {(m, lab): {k: [] for k in B.METRICS} for m in methods for lab in B.LABELS}
    oq = {k: [] for k in B.ORDER}
    short = {k: 0 for k in B.KS}
    for rep in range(R):
        cal, ev = B.make_split(y, code, di, rep)
        assert len(ev) == ne and len(cal) == len(cal0)
        S['idx_cal'][rep], S['idx_eval'][rep] = cal, ev
        for k, v in B.order_metrics(E[ev], y[ev]).items():
            oq[k].append(v)
        lfp = B.label_free(d, E, ev, cal)
        for m, p in lfp.items():
            S[f'pred_{m}'][rep] = p
        lf = {m: B.metrics(y[ev], p) for m, p in lfp.items()}
        for li, (lab, dr) in enumerate(LSETS):
            if lab == 'half':
                item = cal
            else:
                item, sh = B.draw_shots(y, cal, int(lab[1:]), code, di, rep, dr)
                short[int(lab[1:])] += len(sh)
                S[f'shots_{lab}'][rep, dr, :len(item)] = item
            for m, r in lf.items():
                for k2, v in r.items():
                    acc[m, lab][k2].append(v)
            out, pr = fit_all(d, E, item, ev)
            for m, p in out.items():
                S[f'pred_{m}'][rep, li] = p
                for k2, v in B.metrics(y[ev], p).items():
                    acc[m, lab][k2].append(v)
            for m, p in pr.items():
                S[f'prob_{m}'][rep, li] = p
    allidx = np.arange(len(y))
    ins, ipr = fit_all(d, E, allidx, allidx)
    ins = {**B.label_free(d, E, allidx, allidx), **ins}
    for m, p in ins.items():
        S[f'ins_pred_{m}'] = p.astype(np.int8)
        for k2, v in B.metrics(y, p).items():
            acc[m, 'insample'][k2].append(v)
    for m, p in ipr.items():
        S[f'ins_prob_{m}'] = p.astype(np.float32)
    res = {f'{m}|{lab}': {k: float(np.mean(v)) for k, v in r.items()} for (m, lab), r in acc.items() if r['bacc']}
    for m in PROB if d['head'] == 'ce' else []:
        S[f'E_{m}'] = (S[f'prob_{m}'].astype(np.float64) @ np.arange(K)).astype(np.float32)
        S[f'ins_E_{m}'] = (S[f'ins_prob_{m}'].astype(np.float64) @ np.arange(K)).astype(np.float32)

    meta = dict(job=list(job), run=d['run'], head=d['head'], set=d['set'], set_code=code, dom_idx=di,
                n=int(len(y)), n_eval=int(ne), n_cal=int(len(cal0)), lsets=[f'{a}:{b}' for a, b in LSETS],
                methods_labelfree=LF, methods_labelled=LAB[d['head']], seed=B.SEED)
    od = out_dir or os.path.join(ARGS_OUT, 'per_image')
    os.makedirs(od, exist_ok=True)
    path = os.path.join(od, jkey(job) + '.npz')
    extra = {'s_coral': d['s'].astype(np.float32)} if d['head'] == 'coral' else {}
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), images=d['images'], y=y.astype(np.int8),
                        logits=d['logits'].astype(np.float32), score_E=E.astype(np.float32),
                        probs_pre=d['probs_pre'].astype(np.float32), raw=d['raw'].astype(np.int8), **extra, **S)
    return dict(job=list(job), run=d['run'], n=int(len(y)), n_eval=int(ne), res=res,
                order={k: float(np.mean(v)) for k, v in oq.items()}, order_insample=B.order_metrics(E, y),
                short=short, npz=path)


# ------------------------------------------------------------------ stages
ARGS_OUT = DEFAULT_OUT


def _init(cfg, out):
    global CFG, ARGS_OUT
    CFG, ARGS_OUT = cfg, out


def stage_run(cfg, out, procs):
    assert sha(os.path.join(recal_benchmark, 'benchmark', 'README_prereg_frozen.md')) == B.PREREG_SHA
    assert sha(os.path.join(recal_benchmark, 'weighted', 'README_prereg_frozen.md')) == WT.PREREG_SHA
    t0 = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    jobs = expand(cfg)
    default = cfg['domains'][:6] == B.DOMS
    recal_bench_jobs = set(B.model_list())
    for jd in jobs:
        jd['check_recal_bench_loader'] = tuple(jd['job']) in recal_bench_jobs and default
    if os.path.abspath(CFG_PATH) == DEFAULT_CFG:
        assert [tuple(j['job']) for j in jobs] == B.model_list(), 'default config != recal_benchmark job list'
    # images table per target set (S1/S2 share full-domain order: asserted in load via split files)
    with Pool(procs, initializer=_init, initargs=(cfg, out)) as pool:
        order = sorted(range(len(jobs)), key=lambda i: -len(split_images(jobs[i]['job'][4])[0]))
        res = pool.map(run_job, [jobs[i] for i in order], chunksize=1)
    res = [r for _, r in sorted(zip(order, res))]
    json.dump(res, open(os.path.join(out, 'per_target.json'), 'w'), indent=0)
    # determinism: first recal_benchmark check job again in a fresh process, into a scratch dir
    det = next((j for j in jobs if tuple(j['job']) == B.DET_JOB), jobs[0])
    scratch = os.path.join(out, '_det_rerun')
    with Pool(1, initializer=_init, initargs=(cfg, out)) as pool:
        again = pool.starmap(run_job, [(det, scratch)])[0]
    first = next(r for r in res if r['job'] == list(det['job']))
    a, b = np.load(first['npz']), np.load(again['npz'])
    same = all(np.array_equal(a[k], b[k]) for k in a.files) and set(a.files) == set(b.files) \
        and json.dumps(first['res'], sort_keys=True) == json.dumps(again['res'], sort_keys=True)
    os.remove(again['npz'])
    os.rmdir(scratch)
    me = os.path.abspath(__file__)
    json.dump(dict(script=os.path.relpath(me, REPO), script_sha256=sha(me), config=os.path.abspath(CFG_PATH),
                   config_sha256=sha(CFG_PATH), recal_bench_benchmark_script_sha256=sha(os.path.abspath(B.__file__)),
                   recal_bench_weighted_script_sha256=sha(os.path.abspath(WT.__file__)),
                   recal_bench_prereg_sha256=B.PREREG_SHA, recal_bench_weighted_prereg_sha256=WT.PREREG_SHA,
                   torch_threads=B.TORCH_THREADS, seed=B.SEED, n_split=B.N_SPLIT, n_draw=B.N_DRAW, ks=B.KS,
                   n_jobs=len(res), determinism_job='|'.join(det['job']), determinism_identical=bool(same),
                   start=t0, finish=time.strftime('%Y-%m-%d %H:%M:%S %Z')),
              open(os.path.join(out, 'manifest_run.json'), 'w'), indent=1)
    assert same, 'rerun in a fresh process differs'


def stage_check(out):
    new = {tuple(o['job']): o for o in json.load(open(os.path.join(out, 'per_target.json')))}
    b = {tuple(o['job']): o for o in json.load(open(os.path.join(recal_benchmark, 'benchmark', 'per_target.json')))}
    w = {tuple(o['job']): o for o in json.load(open(os.path.join(recal_benchmark, 'weighted', 'per_target.json')))}
    rows, worst = [], []
    for j, o in new.items():
        for src, ref in (('benchmark', b.get(j)), ('weighted', w.get(j))):
            if ref is None:
                continue
            for key, r in ref['res'].items():
                for met, v in r.items():
                    nv = o['res'][key][met]
                    worst.append((abs(nv - v), src, *j, key, met, v, nv))
            if src == 'benchmark':
                for blk in ('order', 'order_insample'):
                    for met, v in ref[blk].items():
                        worst.append((abs(o[blk][met] - v), src, *j, blk, met, v, o[blk][met]))
                assert ref['short'] == {str(k): v for k, v in o['short'].items()} or ref['short'] == o['short']
                assert ref['n'] == o['n']
    diffs = np.array([x[0] for x in worst])
    by = {}
    for x in worst:
        g = (x[1], x[2], x[4], x[7].split('|')[0])  # file, setting, head, method
        m = by.setdefault(g, [0, 0.0, 0])
        m[0] += 1
        m[1] = max(m[1], x[0])
        m[2] += x[0] == 0
    with open(os.path.join(out, 'reproduce_check.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['recal_bench_file', 'setting', 'head', 'method_or_block', 'n_values', 'max_abs_diff', 'n_bit_identical'])
        for g, (n, mx, ne) in sorted(by.items()):
            wr.writerow([*g, n, mx, ne])
    worst.sort(key=lambda x: -x[0])
    with open(os.path.join(out, 'reproduce_worst.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['abs_diff', 'recal_bench_file', 'setting', 'backbone', 'head', 'source', 'target', 'key', 'metric',
                     'recal_bench', 'rerun'])
        wr.writerows(worst[:200])
    s = dict(n_values=int(len(diffs)), max_abs_diff=float(diffs.max()), n_nonzero=int((diffs > 0).sum()),
             n_jobs_new=len(new), n_jobs_recal_bench=len(b))
    json.dump(s, open(os.path.join(out, 'reproduce_summary.json'), 'w'), indent=1)
    print('reproduce', s)
    return s


# ------------------------------------------------------------------ bootstrap
def boot_weights(n, code, di):
    rng = np.random.default_rng([BOOT_SEED, code, di])
    return rng.multinomial(n, np.full(n, 1.0 / n), size=N_BOOT).astype(np.float64)


def indicator(yv, p):
    pos, ref = yv >= 2, p >= 2
    cols = [(yv == c) & (p == c) for c in range(K)] + [yv == c for c in range(K)] + \
           [pos & ref, pos, ~pos & ~ref, ~pos]
    return np.column_stack(cols).astype(np.float64)


def from_counts(Rm):
    """Rm (..., 2K+4) weighted counts -> (..., 4) bacc, ref_sens, ref_spec, ref_bacc."""
    with np.errstate(invalid='ignore', divide='ignore'):
        rec = np.where(Rm[..., K:2 * K] > 0, Rm[..., :K] / Rm[..., K:2 * K], np.nan)
        bacc = np.nanmean(rec, -1)
        sens = Rm[..., 2 * K] / Rm[..., 2 * K + 1]
        spec = Rm[..., 2 * K + 2] / Rm[..., 2 * K + 3]
    return np.stack([bacc, sens, spec, (sens + spec) / 2], -1)


def boot_job(args):
    path, out = args
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    y = z['y'].astype(int)
    Wb = boot_weights(meta['n'], meta['set_code'], meta['dom_idx'])
    Wb = np.vstack([np.ones((1, meta['n'])), Wb])        # row 0 = point estimate (all weights 1)
    methods = meta['methods_labelfree'] + meta['methods_labelled']
    lsets = [s.split(':') for s in meta['lsets']]
    # acc[m][label] = list of (N_BOOT+1, 4) per rep x draw
    acc = {m: {lab: [] for lab in BOOT_LABELS} for m in methods}
    for rep in range(z['idx_eval'].shape[0]):
        ev = z['idx_eval'][rep]
        yv, We = y[ev], Wb[:, ev]
        preds, keys = [], []
        for m in meta['methods_labelfree']:
            preds.append(z[f'pred_{m}'][rep].astype(int))
            keys.append((m, None))
        for m in meta['methods_labelled']:
            for li in range(len(lsets)):
                preds.append(z[f'pred_{m}'][rep, li].astype(int))
                keys.append((m, li))
        A = np.hstack([indicator(yv, p) for p in preds])  # (n_eval, P*(2K+4))
        M = from_counts((We @ A).reshape(len(We), len(preds), 2 * K + 4))  # (B+1, P, 4)
        lfm = {k[0]: M[:, i] for i, k in enumerate(keys) if k[1] is None}
        for i, (m, li) in enumerate(keys):
            if li is None:
                continue
            lab = lsets[li][0]
            acc[m][lab].append(M[:, i])
            if m == meta['methods_labelled'][0]:
                for mm, v in lfm.items():
                    acc[mm][lab].append(v)
    rep_arr = np.full((len(methods), len(BOOT_LABELS), N_BOOT + 1, 4), np.nan)
    for a, m in enumerate(methods):
        for b_, lab in enumerate(BOOT_LABELS):
            rep_arr[a, b_] = np.mean(acc[m][lab], axis=0)
    op = os.path.join(out, 'boot', os.path.basename(path))
    np.savez_compressed(op, reps=rep_arr.astype(np.float64), methods=np.array(methods),
                        labels=np.array(BOOT_LABELS), metrics=np.array(BOOT_METRICS), meta=z['meta'])
    return dict(job=meta['job'], methods=methods, path=op)


def pct(a):
    return float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))


def stage_boot(out, procs):
    os.makedirs(os.path.join(out, 'boot'), exist_ok=True)
    res = json.load(open(os.path.join(out, 'per_target.json')))
    with Pool(procs) as pool:
        bj = pool.map(boot_job, [(r['npz'], out) for r in res], chunksize=1)
    # point estimate from saved per-image predictions must equal the rerun's per_target values
    point_diff, rows, cells = 0.0, [], {}
    for r, b in zip(res, bj):
        assert r['job'] == b['job']
        z = np.load(b['path'])
        reps, methods = z['reps'], list(z['methods'])
        for a, m in enumerate(methods):
            for bi, lab in enumerate(BOOT_LABELS):
                for mi, met in enumerate(BOOT_METRICS):
                    point_diff = max(point_diff, abs(reps[a, bi, 0, mi] - r['res'][f'{m}|{lab}'][met]))
        cells.setdefault(tuple(r['job'][:3]), []).append((r, reps, methods))
        rows += ci_rows(r['job'], reps, methods)
    hdr = ['setting', 'backbone', 'head', 'source', 'target', 'method', 'label', 'metric', 'point', 'lo95', 'hi95',
           'diff_vs_M0', 'diff_lo95', 'diff_hi95']
    write(os.path.join(out, 'ci_per_target.csv'), hdr, rows)
    crow = []
    for c, lst in cells.items():
        methods = lst[0][2]
        assert all(x[2] == methods for x in lst)
        mean = np.mean([x[1] for x in lst], axis=0)   # mean over targets, replicate-wise
        crow += [r[:3] + [len(lst)] + r[5:] for r in ci_rows(list(c) + ['(mean over targets)', ''], mean, methods)]
    write(os.path.join(out, 'ci_per_cell.csv'), hdr[:3] + ['n_targets'] + hdr[5:], crow)
    json.dump(dict(n_boot=N_BOOT, boot_seed=BOOT_SEED, max_abs_point_vs_per_target=point_diff,
                   finish=time.strftime('%Y-%m-%d %H:%M:%S %Z')),
              open(os.path.join(out, 'manifest_boot.json'), 'w'), indent=1)
    print('boot point check max diff', point_diff)
    assert point_diff < 1e-12, 'metrics from saved predictions != per_target'


def ci_rows(job, reps, methods):
    rows = []
    m0 = methods.index('M0')
    for a, m in enumerate(methods):
        for bi, lab in enumerate(BOOT_LABELS):
            for mi, met in enumerate(BOOT_METRICS):
                v = reps[a, bi, :, mi]
                dv = v - reps[m0, bi, :, mi]
                lo, hi = pct(v[1:])
                dlo, dhi = pct(dv[1:]) if m != 'M0' else ('', '')
                rows.append([*job, m, lab, met, float(v[0]), lo, hi, float(dv[0]) if m != 'M0' else '', dlo, dhi])
    return rows


def write(p, hdr, rows):
    with open(p, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)


CFG_PATH = DEFAULT_CFG

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'check', 'boot', 'all'])
    ap.add_argument('--config', default=DEFAULT_CFG)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--procs', type=int, default=40)
    a = ap.parse_args()
    CFG_PATH = a.config
    os.makedirs(a.out, exist_ok=True)
    _init(json.loads(open(a.config).read().replace('$DR_OUT', DR_OUT)), a.out)
    if a.stage in ('run', 'all'):
        stage_run(CFG, a.out, a.procs)
    if a.stage in ('check', 'all'):
        s = stage_check(a.out)
    if a.stage in ('boot', 'all'):
        stage_boot(a.out, a.procs)
