"""lastlayer_pilot: last-layer retraining on saved features as the prescription for the NMC ordering problem
(pre-registered: results/lastlayer_pilot/README_prereg_frozen.md). CPU only, threads 1, no backbone training or inference.

  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python analysis/rq1_lastlayer_pilot.py run [--procs 40]
  ... synthetic --out <scratch> [--nboot 200] [--models 0,20]   (random features; results discarded)
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import csv
import json
import os
import sys
import warnings
import zlib
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = PROJ_ROOT
import lib_public as PUB  # noqa: E402
import nmc_common as NMC  # noqa: E402
import rq3_nmc as NMCA  # noqa: E402
import step1_diagnosis as DIAG  # noqa: E402

OUT = DR_OUT + '/results/lastlayer_pilot'
PREREG = os.path.join(OUT, 'README_prereg_frozen.md')
PREREG_SHA = 'f8736d16602332c92a50aba23995878fc5a13d462759ca5f18ec2575364c2bec'
backbones = DR_OUT + '/results/backbones/outputs'
PER_IMAGE = DR_OUT + '/results/public_sites/task1/per_image'
CGRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
NLAB = ['k10', 'k20', 'half']
SEED = 20261013
G = dict(B=2000, synthetic=False, out=OUT)


# ------------------------------------------------------------------ heads
def standardize(X, w):
    mu = (w[:, None] * X).sum(0) / w.sum()
    sd = np.sqrt((w[:, None] * (X - mu) ** 2).sum(0) / w.sum())
    sd[sd < 1e-6] = 1.0
    return mu, sd


def class_w(w, cls, k):
    out = w.copy()
    for c in range(k):
        m = cls == c
        if m.any():
            out[m] *= w.sum() / (k * w[m].sum())
    return out


def fit_lr(X, ybin, w, C):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=C, solver='lbfgs', max_iter=1000)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        m.fit(X, ybin.astype(int), sample_weight=class_w(w, ybin.astype(int), 2))
    conv = not any('converge' in str(x.message).lower() for x in wl)
    return (lambda Z: m.predict_proba(Z)[:, 1]), conv


def fit_ord(X, y, w, C):
    n, d = X.shape
    wc = class_w(w, y, 3)
    cum = np.array([(wc * (y <= j)).sum() / wc.sum() for j in (0, 1)]).clip(1e-3, 1 - 1e-3)
    lg = np.log(cum / (1 - cum))
    p0 = np.r_[np.zeros(d), lg[0], np.log(max(lg[1] - lg[0], 1e-3))]

    def f(p):
        beta, a, b = p[:d], p[d], p[d + 1]
        g = np.exp(b)
        eta = X @ beta
        u0, u1 = a - eta, a + g - eta
        s0, s1 = expit(u0), expit(u1)
        p1 = np.maximum(s1 - s0, 1e-12)
        ll = np.where(y == 0, log_expit(u0), np.where(y == 2, log_expit(-u1), np.log(p1)))
        d0, d1 = s0 * (1 - s0), s1 * (1 - s1)
        de = np.where(y == 0, -(1 - s0), np.where(y == 2, s1, -(d1 - d0) / p1))
        dt0 = np.where(y == 0, 1 - s0, np.where(y == 2, 0.0, -d0 / p1))
        dt1 = np.where(y == 0, 0.0, np.where(y == 2, -s1, d1 / p1))
        obj = -C * np.sum(wc * ll) + 0.5 * beta @ beta
        gb = -C * (X.T @ (wc * de)) + beta
        return obj, np.r_[gb, -C * np.sum(wc * (dt0 + dt1)), -C * np.sum(wc * dt1) * g]
    r = minimize(f, p0, jac=True, method='L-BFGS-B', options=dict(maxiter=1000))
    beta, a, g = r.x[:d], r.x[d], np.exp(r.x[d + 1])

    def score(Z):
        eta = Z @ beta
        s0, s1 = expit(a - eta), expit(a + g - eta)
        return (s1 - s0) + 2 * (1 - s1)
    return score, bool(r.success)


def fit_head(head, X, ystage, w, C):
    return fit_lr(X, ystage >= 2, w, C) if head == 'lr' else fit_ord(X, ystage, w, C)


def t_from(score, pos, w):
    o = np.argsort(-score[pos], kind='mergesort')
    cw = np.cumsum(w[pos][o])
    k = int(np.argmax(cw >= 0.85 * cw[-1] - 1e-12))
    return score[pos][o][k]


def wauc1(score, pos, w):
    return float(NMCA.wauc(score, pos, w[None, :])[0])


def train_unit(head, X, ystage, w, folds, nf):
    """-> (scorer on raw features, threshold t, chosen C, n converged-fail) or None if not estimable."""
    if folds is None or nf < 2:
        return None
    pos = ystage >= 2
    best, nfail = None, 0
    for C in CGRID:
        oof = np.zeros(len(ystage))
        for f in range(nf):
            tr, te = folds != f, folds == f
            mu, sd = standardize(X[tr], w[tr])
            sc, ok = fit_head(head, (X[tr] - mu) / sd, ystage[tr], w[tr], C)
            nfail += not ok
            oof[te] = sc((X[te] - mu) / sd)
        a = wauc1(oof, pos, w)
        if best is None or a > best[0] + 1e-12:
            best = (a, C, oof)
    _, C, oof = best
    t = t_from(oof, pos, w)
    mu, sd = standardize(X, w)
    sc, ok = fit_head(head, (X - mu) / sd, ystage, w, C)
    return (lambda Z: sc((Z - mu) / sd)), t, C, nfail + (not ok)


def folds_patients(seed, ystage, groups):
    present = sorted(set(ystage))
    nf = min([5] + [len(set(groups[ystage == s])) for s in present])
    if nf < 2:
        return None, nf
    rng = np.random.default_rng(seed)
    gmax = {}
    for g, s in zip(groups, ystage):
        gmax[g] = max(gmax.get(g, -1), s)
    fold_of = {}
    for s in sorted(set(gmax.values())):
        members = sorted(g for g in gmax if gmax[g] == s)
        for pos_, j in enumerate(rng.permutation(len(members))):
            fold_of[members[j]] = pos_ % nf
    return np.array([fold_of[g] for g in groups]), nf


# ------------------------------------------------------------------ evaluation helpers
def eval_rows(W, score, pos, refer):
    """W (B+1, n) eval weights; -> dict metric -> (B+1,)"""
    out = {}
    if score is not None:
        out['auc'] = NMCA.wauc(score, pos, W)
        s85 = DIAG.spec85(score, pos, W)
        out['spec85'] = s85
        out['pass'] = np.where(np.isfinite(s85), (s85 >= 0.825).astype(float), np.nan)
    if refer is not None:
        Wf = W.astype(np.float64)
        P, N = Wf @ pos, Wf @ ~pos
        with np.errstate(invalid='ignore', divide='ignore'):
            sens, spec = (Wf @ (refer & pos)) / P, (Wf @ (~refer & ~pos)) / N
        out.update(sens=sens, spec=spec, rbacc=(sens + spec) / 2,
                   success=np.where(np.isfinite(sens) & np.isfinite(spec),
                                    ((sens > 0.85) & (spec > 0.825)).astype(float), np.nan))
    return out


def specmatched_refer(score, pos, W):
    """(B+1, n) bool: refer if score > weighted 0.825-quantile of negative scores (per replicate)."""
    ns = score[~pos]
    o = np.argsort(ns, kind='mergesort')
    cw = np.cumsum(np.asarray(W, np.float64)[:, ~pos][:, o], 1)
    k = (cw >= 0.825 * cw[:, -1:] - 1e-9).argmax(1)
    q = ns[o][k]
    return score[None, :] > q[:, None]


def cat_rates(W, cat, refer2d):
    """refer2d (B+1, n) -> (B+1, ncat) referral rate per category."""
    Wf = np.asarray(W, np.float64)
    out = np.full((W.shape[0], len(NMCA.CATS)), np.nan)
    for c in range(len(NMCA.CATS)):
        m = cat == c
        if m.any():
            den = Wf[:, m].sum(1)
            with np.errstate(invalid='ignore', divide='ignore'):
                out[:, c] = (Wf[:, m] * refer2d[:, m]).sum(1) / den
    return out


def reduce(X, counts):
    """X (B+1, U) unit values, counts (B+1, U) -> point (row 0 mean), reps (B,)."""
    V = np.asarray(X, np.float64)
    ok = np.isfinite(V)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = (counts * np.where(ok, V, 0)).sum(1) / (counts * ok).sum(1)
    return float(r[0]), r[1:].astype(np.float32)


# ------------------------------------------------------------------ NMC job
def nmc_job(args):
    mi, s = args
    m = NMCA.model_list()[mi]
    sd = G['setd'][s]
    data = G['data']
    ix = sd['idx']
    if G['synthetic']:
        rng = np.random.default_rng(zlib.crc32(f'{m["run"]}{s}'.encode()))
        y = sd['y']
        feats = rng.normal(0, 1, (len(ix), 64)).astype(np.float32)
        feats[:, 0] += 1.2 * y
        E, P2, pred0 = (np.clip(y + rng.normal(0, 1, len(y)), 0, 4), None, np.minimum(np.clip(np.rint(y + rng.normal(0, 1, len(y))), 0, 4), 2))
        P2 = expit(E - 1.5)
    else:
        z = np.load(os.path.join(backbones, m['run'], 'NMC.npz'))
        assert np.array_equal(z['image_id'], data['image_id'])
        feats = z['feats'][ix].astype(np.float64)
        E_all, P2_all, pred0_all = NMCA.load_scores(m['run'], data)
        E, P2, pred0 = E_all[ix], P2_all[ix], pred0_all[ix]
    feats = np.asarray(feats, np.float64)
    y, pats, cat = sd['y'], sd['pats'], sd['cat']
    pos = y >= 2
    W2 = sd['W2']
    res, crec = {}, []
    split_cache = {}
    for lab in NLAB:
        U = sd['units'][lab]
        counts = S2A_counts(sd['R'][lab], len(U))
        acc = {}
        lp = {}
        for ui, u in enumerate(U):
            ev = u['ev']
            We = W2[:, ev]
            if u['split'] not in split_cache:
                split_cache[u['split']] = dict(locked=eval_rows(We, E[ev], pos[ev], pred0[ev] >= 2),
                                               t0score=eval_rows(We, P2[ev], pos[ev], None))
            sc_ = split_cache[u['split']]
            cal = u['cal']
            # nmc comparators
            thr = NMCA.m2_thr(E[cal], y[cal])
            m2 = eval_rows(We, None, pos[ev], (E[ev] >= thr[1]) if thr else np.zeros(ev.sum(), bool))
            if thr is None:
                m2 = {k: np.full(We.shape[0], np.nan) for k in m2}
            t0 = eval_rows(We, None, pos[ev], P2[ev] >= NMCA.t0_thr(P2[cal], y[cal]))
            put(acc, ('locked', 'E[y]'), sc_['locked'], ui, len(U))
            put(acc, ('T0', 'P2'), {**sc_['t0score'], **t0}, ui, len(U))
            put(acc, ('M2', 'E[y]'), m2, ui, len(U))
            # training sample
            if lab == 'half':
                cnt = {}
                for p in pats[cal]:
                    cnt[p] = cnt.get(p, 0) + 1
                w = np.array([1.0 / cnt[p] for p in pats[cal]])
            else:
                w = np.ones(len(cal))
            folds, nf = folds_patients([SEED, 1, NMCA.SETC[s], u['split'], NMCA.LCODE[lab], u['draw']], y[cal], pats[cal])
            for head in ('lr', 'ord'):
                tu = train_unit(head, feats[cal], y[cal], w, folds, nf)
                if tu is None:
                    crec.append(dict(refit_head=head, label=lab, C='', nf=nf, nonconv=''))
                    put(acc, ('retrained', head), None, ui, len(U), keys=('auc', 'spec85', 'pass', 'sens', 'spec', 'rbacc', 'success'))
                    continue
                scorer, t, C, nfail = tu
                sev = scorer(feats[ev])
                rr = eval_rows(We, sev, pos[ev], sev >= t)
                put(acc, ('retrained', head), rr, ui, len(U))
                for k in ('auc', 'spec85', 'rbacc', 'sens', 'spec'):
                    put(acc, ('d_vs_locked', head), {k: rr[k] - sc_['locked'][k]}, ui, len(U))
                put(acc, ('d_vs_M2', head), {'rbacc': rr['rbacc'] - m2['rbacc']}, ui, len(U))
                put(acc, ('d_vs_T0', head), {'rbacc': rr['rbacc'] - t0['rbacc']}, ui, len(U))
                crec.append(dict(refit_head=head, label=lab, C=C, nf=nf, nonconv=nfail))
                if head == 'lr' and lab in ('k20', 'half'):
                    ce = cat[ev]
                    for name, ref2d in (('retrained', np.repeat((sev >= t)[None, :], We.shape[0], 0)),
                                        ('locked', np.repeat((pred0[ev] >= 2)[None, :], We.shape[0], 0)),
                                        ('retrained_specmatched', specmatched_refer(sev, pos[ev], We)),
                                        ('locked_specmatched', specmatched_refer(E[ev], pos[ev], We))):
                        R_ = cat_rates(We, ce, ref2d)
                        for c, cname in enumerate(NMCA.CATS):
                            lp.setdefault((name, cname), np.full((We.shape[0], len(U)), np.nan))[:, ui] = R_[:, c]
        for (meth, head), d in acc.items():
            for k, X in d.items():
                res[('nmc', lab, meth, head, k)] = reduce(X, counts)
        for (name, cname), X in lp.items():
            res[('lesion', lab, name, 'lr', cname)] = reduce(X, counts)
    meta = dict(setting=m['setting'], backbone=m['backbone'], head=m['head'], source=m['source'], fgadr=m['fgadr'],
                target='NMC', set=s)
    return meta, res, crec


def put(acc, key, d, ui, U, keys=None):
    tgt = acc.setdefault(key, {})
    if d is None:
        for k in keys:
            tgt.setdefault(k, np.full((G['B'] + 1, U), np.nan))
        return
    for k, v in d.items():
        tgt.setdefault(k, np.full((G['B'] + 1, U), np.nan))[:, ui] = v


def S2A_counts(R, U):
    return np.vstack([np.ones((1, U))] + [np.bincount(r, minlength=U)[None, :] for r in R]).astype(np.float64)


# ------------------------------------------------------------------ DDR job
def ddr_job(mi):
    m = NMCA.model_list()[mi]
    job = {'S1': f"S1__{m['backbone']}__{m['head']}__{m['source']}__DDR", 'S2': f"S2__{m['backbone']}__ce__{m['source']}__DDR",
           'S3': f"S3__{m['backbone']}__ce__all6__DDR"}[m['setting']]
    z = np.load(os.path.join(PER_IMAGE, job + '.npz'))
    meta = json.loads(str(z['meta']))
    y = z['y'].astype(int)
    pos = y >= 2
    rel, ys, is_cal = PUB.ddr_set('DDR')
    assert np.array_equal(ys, y)
    if G['synthetic']:
        rng = np.random.default_rng(zlib.crc32(m['run'].encode()))
        feats = rng.normal(0, 1, (len(y), 64))
        feats[:, 0] += y
        E = np.clip(y + rng.normal(0, 1, len(y)), 0, 4)
        P2 = expit(E - 1.5)
        pred0 = np.clip(np.rint(E), 0, 4)
        pm2 = lambda li: pred0  # noqa: E731
    else:
        f = np.load(os.path.join(backbones, m['run'], 'DDR.npz'))
        idx = PUB.reorder([PUB.rel_of(q) for q in f['images']], rel)
        feats = f['feats'][idx].astype(np.float64)
        E = z['score_E'].astype(np.float64)
        P2 = PUB.p2(z['probs_pre'])
        pred0 = z['pred_M0'][0]
        pm2 = lambda li: z['pred_M2'][0, li]  # noqa: E731
    grp = ddr_groups(rel)
    W = PUB.img_weights(meta)[:G['B'] + 1]
    ev = z['eval_mask'][0]
    We = W[:, ev]
    locked = eval_rows(We, E[ev], pos[ev], pred0[ev] >= 2)
    t0s = eval_rows(We, P2[ev], pos[ev], None)
    res, crec = {}, []
    ls = PUB.lsets_of(meta)
    for lab in NLAB:
        ul = PUB.units(meta, lab)
        counts = PUB.unit_counts(len(ul), meta['set_code'], meta['dom_idx'], lab)[:G['B'] + 1]
        acc = {}
        for ui, (rep, li) in enumerate(ul):
            cal = PUB.labelled_items(z, meta, rep, li)
            draw = ls[li][1]
            put(acc, ('locked', 'E[y]'), locked, ui, len(ul))
            put(acc, ('M2', 'E[y]'), eval_rows(We, None, pos[ev], pm2(li)[ev] >= 2), ui, len(ul))
            t0 = eval_rows(We, None, pos[ev], P2[ev] >= DIAG.t0_thr(P2[cal], pos[cal]))
            put(acc, ('T0', 'P2'), {**t0s, **t0}, ui, len(ul))
            folds, nf = folds_patients([SEED, 2, PUB.LIDX[lab], draw], y[cal], grp[cal])
            tu = train_unit('lr', feats[cal], y[cal], np.ones(len(cal)), folds, nf)
            if tu is None:
                crec.append(dict(refit_head='lr', label=lab, C='', nf=nf, nonconv=''))
                continue
            scorer, t, C, nfail = tu
            sev = scorer(feats[ev])
            rr = eval_rows(We, sev, pos[ev], sev >= t)
            put(acc, ('retrained', 'lr'), rr, ui, len(ul))
            for k in ('auc', 'spec85', 'rbacc', 'sens', 'spec'):
                put(acc, ('d_vs_locked', 'lr'), {k: rr[k] - locked[k]}, ui, len(ul))
            crec.append(dict(refit_head='lr', label=lab, C=C, nf=nf, nonconv=nfail))
        for (meth, head), d in acc.items():
            for k, X in d.items():
                res[('ddr', lab, meth, head, k)] = reduce(X, counts)
    mm = dict(setting=m['setting'], backbone=m['backbone'], head=m['head'], source=m['source'], fgadr=m['fgadr'],
              target='DDR', set='-')
    return mm, res, crec


_GRP = None


def ddr_groups(rel):
    global _GRP
    if _GRP is None:
        g = {r['gdr_path']: (r['group'] or r['gdr_path']) for r in csv.DictReader(open(PUB.DDR_SPLIT))}
        _GRP = np.array([g[r] for r in rel])
    return _GRP


def run_any(job):
    return ddr_job(job[1]) if job[0] == 'ddr' else nmc_job(job[1:])


# ------------------------------------------------------------------ output
def groups_of(meta):
    if meta['setting'] == 'S1':
        return ['with FGADR-trained'] + ([] if meta['fgadr'] else ['without FGADR-trained'])
    return ['lodo mean of 6' if meta['setting'] == 'S2' else 'all6']


def ci(r):
    r = r[np.isfinite(r)]
    return (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))) if len(r) else (np.nan, np.nan)


def verdicts(meth, metric, est, lo, hi):
    if meth == 'd_vs_locked' and metric == 'spec85':
        return 'ordering improved' if lo > 0 else ('ordering worse' if hi < 0 else 'no difference')
    if meth == 'retrained' and metric == 'spec85':
        return 'target reachable' if lo >= 0.825 else 'target not reachable'
    return ''


def tidy(results, kind):
    rows, grp = [], {}
    for i, (meta, res, _) in enumerate(results):
        for key, (pt, reps) in res.items():
            if key[0] != kind:
                continue
            lo, hi = ci(reps)
            rows.append(dict(model_type=meta['setting'], backbone=meta['backbone'], head=meta['head'],
                             train_site_or_heldout=meta['source'], target=meta['target'], set=meta['set'],
                             label_amount=key[1], method=key[2], refit_head=key[3], metric=key[4], estimate=pt, lo=lo,
                             hi=hi, ci_type='split_inclusive_patient' if meta['target'] == 'NMC' else 'split_inclusive',
                             level='model', n_models=1, fgadr_flag=meta['fgadr'], verdict=verdicts(key[2], key[4], pt, lo, hi)))
        for g in groups_of(meta):
            grp.setdefault((meta['setting'], meta['backbone'], meta['head'], g, meta['target'], meta['set']), []).append(i)
    for g, ids in grp.items():
        keys = set.intersection(*[{k for k in results[i][1] if k[0] == kind} for i in ids])
        for key in sorted(keys, key=str):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                pt = float(np.nanmean([results[i][1][key][0] for i in ids]))
                reps = np.nanmean(np.stack([results[i][1][key][1] for i in ids]), 0)
            lo, hi = ci(reps)
            r = dict(model_type=g[0], backbone=g[1], head=g[2], train_site_or_heldout=g[3], target=g[4], set=g[5],
                     label_amount=key[1], method=key[2], refit_head=key[3], metric=key[4], estimate=pt, lo=lo, hi=hi,
                     ci_type='split_inclusive_patient' if g[4] == 'NMC' else 'split_inclusive', level='group',
                     n_models=len(ids), fgadr_flag=g[3], verdict=verdicts(key[2], key[4], pt, lo, hi))
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--procs', type=int, default=40)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--nboot', type=int, default=2000)
    ap.add_argument('--models', default='', help='synthetic only: comma list of model indices')
    a = ap.parse_args()
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        assert os.environ.get(v) == '1', v
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert NMC.sha(PREREG) == PREREG_SHA, 'pre-registration changed'
    if a.stage == 'synthetic':
        assert not a.out.startswith(OUT)
        G.update(synthetic=True, B=a.nboot, out=a.out)
        NMCA.G.update(synthetic=True, B=a.nboot)
        DIAG.G.update(synthetic=True, B=a.nboot)
    else:
        assert a.out == OUT and a.nboot == 2000 and not a.models
        for t in ('task1', 'task2'):
            p = os.path.join(OUT, t, 'ran.json')
            os.makedirs(os.path.dirname(p), exist_ok=True)
            assert not os.path.exists(p), f'{p} exists: already ran once'
            json.dump(dict(start=NMC.now(), prereg_sha256=PREREG_SHA, argv=sys.argv), open(p, 'w'))
    os.makedirs(G['out'], exist_ok=True)
    t0 = NMC.now()
    data = NMCA.load_data()
    NMCA.G['data'] = data
    G['data'] = data
    G['setd'] = {s: NMCA.build_set(s, data) for s in NMCA.SETS}
    mids = [int(x) for x in a.models.split(',')] if a.models else list(range(57))
    jobs = [('ddr', mi) for mi in mids] + [('nmc', mi, s) for mi in mids for s in NMCA.SETS]
    with Pool(a.procs) as pool:
        results = pool.map(run_any, jobs, chunksize=1)
    NMC.write_csv(os.path.join(G['out'], 'lastlayer_nmc.csv'), tidy(results, 'nmc'))
    NMC.write_csv(os.path.join(G['out'], 'lastlayer_lesion_profile.csv'), tidy(results, 'lesion'))
    NMC.write_csv(os.path.join(G['out'], 'lastlayer_ddr.csv'), tidy(results, 'ddr'))
    crow = []
    for meta, _, crec in results:
        for r in crec:
            crow.append(dict(model_type=meta['setting'], backbone=meta['backbone'], head=meta['head'],
                             source=meta['source'], fgadr=meta['fgadr'], target=meta['target'], set=meta['set'], **r))
    NMC.write_csv(os.path.join(G['out'], 'c_choice.csv'), crow)
    info = dict(start=t0, end=NMC.now(), prereg_sha256=PREREG_SHA, script_sha256=NMC.sha(os.path.abspath(__file__)),
                n_jobs=len(jobs), B=G['B'], synthetic=G['synthetic'],
                short_units={s: G['setd'][s]['short'] for s in NMCA.SETS})
    json.dump(info, open(os.path.join(G['out'], 'manifest.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(info, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
