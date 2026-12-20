"""nmc stage 2, tasks 1-4 (pre-registered: OUT/stage2/README_prereg_frozen.md). CPU only, threads 1.

  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python analysis/rq3_nmc.py q1|q3 [--procs 40]
  ... synthetic --out <scratch> [--nboot 200]   (random scores, real labels/splits; results discarded)

q1 = task 1 (locked-model diagnosis, no split). q3 = tasks 2-4 (local adjustment, pre-adjustment check, lesion
profile), one run because they share the calibration units.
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
import time
import warnings
import zlib
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import nmc_common as C  # noqa: E402

S2 = os.path.join(C.OUT, 'stage2')
PREREG = os.path.join(S2, 'README_prereg_frozen.md')
PREREG_SHA = '7d339ee772da6c7cd8b75623ad5736804ad91159cd41dce106bf7b1ef93a3040'
IMAGES_FINAL_SHA = '4b42a6959f320d596d53554bcf8b3d519ad481b635512c1a0be1858b5a744b17'
SPLITS_SHA = '56c7caf7573aec211f716994a93fe73cd2dd98daeba286557fefd2d7935fcc39'
BACKBONES_OUT = DR_OUT + '/results/backbones/outputs'
SIX = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
SETS = ['main', 'sens1', 'sens3']
SETC = {s: i for i, s in enumerate(SETS)}
LABELS = ['k5', 'k10', 'k20', 'half']
LCODE = {l: i for i, l in enumerate(LABELS)}
KVAL = {'k5': 5, 'k10': 10, 'k20': 20}
N_SPLIT, N_DRAW, N_AUX = 20, 10, 200
SEED = 20261011
CATS = ['PDR signs (5, 6)', 'no lesion (stage 0)', 'MA only', 'haemorrhage only', 'exudate only', 'CWS only', 'MA + haemorrhage only',
        '>=2 referable lesion types (1, 3, 4)', 'other (MA + exudate or one CWS type)']
G = dict(B=2000, synthetic=False, out=S2, data=None, setd=None)


# ------------------------------------------------------------------ models and data
def model_list():
    ids = ([f'20260930_GDRNet_ce_{bb}_lodo-{t}' for bb in ('vit', 'retfound') for t in SIX]
           + [f'20260930_GDRNet_ce_{bb}_all6' for bb in ('vit', 'retfound')]
           + [f'20260901_GDRNet_ce_resnet50_lodo-{t}' for t in SIX] + ['20260909_GDRNet_ce_resnet50_all6']
           + [f'20260821_ERM_coral_{bb}_single-{s}' for bb in ('resnet50', 'vit', 'retfound') for s in SIX]
           + [f'20260911_ERM_ce_{bb}_single-{s}' for bb in ('resnet50', 'vit', 'retfound') for s in SIX])
    out = []
    for r in ids:
        _, algo, head, bb, setting = r.split('_', 4)
        st = 'S1' if algo == 'ERM' else ('S3' if setting == 'all6' else 'S2')
        out.append(dict(run=r, setting=st, backbone=bb, head=head,
                        source=setting.replace('single-', ''), fgadr=setting in ('single-FGADR',)))
    assert len(out) == 57
    return out


def category(codes):
    dr = codes & C.DR_CODES
    if codes & C.PDR_CODES:
        return 0
    if not dr:
        return 1
    if dr == {2}:
        return 2
    if dr == {1}:
        return 3
    if dr == {3}:
        return 4
    if dr == {4}:
        return 5
    if dr == {1, 2}:
        return 6
    if len(dr & {1, 3, 4}) >= 2:
        return 7
    return 8


def load_data():
    p = os.path.join(S2, 'task0', 'images_final.csv')
    assert C.sha(p) == IMAGES_FINAL_SHA, 'images_final.csv changed'
    sp = os.path.join(C.OUT, 'task3', 'splits.csv')
    assert C.sha(sp) == SPLITS_SHA, 'splits.csv changed'
    rows = sorted(csv.DictReader(open(p)), key=lambda r: r['image_id'])
    split = {r['patient_serial']: [r[f's{k:02d}'] for k in range(N_SPLIT)] for r in csv.DictReader(open(sp))}
    d = dict(image_id=np.array([r['image_id'] for r in rows]), patient=np.array([r['patient_serial'] for r in rows]),
             stage=np.array([int(r['stage']) for r in rows]),
             cat=np.array([category(C.parse_label(r['label'])[0]) if r['label'] and C.parse_label(r['label'])[1]
                           else -1 for r in rows]))
    for s in SETS:
        d[f'in_{s}'] = np.array([r[f'in_{s}'] == 'True' for r in rows])
    d['split'] = split
    return d


def load_scores(run, data):
    """-> E (expected grade), P2 (P(grade>=2)), pred0 (locked stage 0/1/2) for every image (image_id order)."""
    if G['synthetic']:
        rng = np.random.default_rng(zlib.crc32(run.encode()))
        y = np.clip(data['stage'], 0, 2)
        E = np.clip(y * 1.2 + rng.normal(0, 0.9, len(y)) + rng.normal(0, 0.3), 0, 4)
        P2 = 1 / (1 + np.exp(-(E - 1.6) * 2))
        g = np.clip(np.rint(E + rng.normal(0, 0.3, len(y))), 0, 4).astype(int)
        return E, P2, np.minimum(g, 2)
    z = np.load(os.path.join(BACKBONES_OUT, run, 'NMC.npz'))
    assert np.array_equal(z['image_id'], data['image_id']), run
    head = str(z['head'])
    lg = z['logits']
    g = lg.argmax(1) if head == 'ce' else (lg > 0).sum(1)
    E = z['expected'].astype(np.float64)
    assert np.abs((z['probs'].astype(np.float64) * np.arange(5)).sum(1) - E).max() < 1e-4
    P2 = z['probs'][:, 2:].astype(np.float64).sum(1)
    return E, P2, np.minimum(g, 2)


# ------------------------------------------------------------------ per-set structures (model independent)
def patient_weights(pat_codes, n_pat, rng, B):
    cnt = np.vstack([np.ones(n_pat)] + [np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat) for _ in range(B)])
    return cnt[:, pat_codes].astype(np.float32)          # (B+1, N), row 0 = point estimate


def build_set(s, data):
    B = G['B']
    idx = np.nonzero(data[f'in_{s}'])[0]
    y = data['stage'][idx]
    pats = data['patient'][idx]
    up = sorted(set(pats))
    pc = np.array([up.index(p) for p in pats])
    sd = dict(idx=idx, y=y, pats=pats, pc=pc, n_pat=len(up), cat=data['cat'][idx])
    sd['W1'] = patient_weights(pc, len(up), np.random.default_rng([SEED, 1, SETC[s]]), B)
    sd['W2'] = patient_weights(pc, len(up), np.random.default_rng([SEED, 2, SETC[s]]), B)
    units = {l: [] for l in LABELS}
    short = {l: 0 for l in LABELS}
    for k in range(N_SPLIT):
        side = np.array([data['split'][p][k] for p in pats])
        ev = side == 'eval'
        cal_pos = np.nonzero(side == 'cal')[0]
        units['half'].append(dict(split=k, draw=0, cal=cal_pos, ev=ev))
        for l, kv in KVAL.items():
            for dr in range(N_DRAW):
                rng = np.random.default_rng([SEED, 4, SETC[s], k, kv, dr])
                chosen, is_short = [], False
                for st in (0, 1, 2):
                    pos_st = cal_pos[y[cal_pos] == st]
                    cand = sorted(set(pats[pos_st]))
                    perm = rng.permutation(len(cand))[:kv]
                    is_short |= len(cand) < kv
                    for j in perm:
                        imgs = pos_st[pats[pos_st] == cand[j]]
                        chosen.append(imgs[rng.integers(len(imgs))])
                short[l] += is_short
                units[l].append(dict(split=k, draw=dr, cal=np.array(sorted(chosen)), ev=ev))
    for l in LABELS:
        for u in units[l]:
            u['folds'], u['nf'] = folds_of(s, u, y, pats, l)
            u['aux'] = np.random.default_rng([SEED, 6, SETC[s], u['split'], LCODE[l], u['draw']]).integers(
                0, len(u['cal']), (N_AUX, len(u['cal'])))
    sd['units'], sd['short'] = units, short
    sd['R'] = {l: np.random.default_rng([SEED, 3, SETC[s], LCODE[l]]).integers(0, len(units[l]), (B, len(units[l])))
               for l in LABELS}
    return sd


def folds_of(s, u, y, pats, l):
    cal = u['cal']
    yc, pcal = y[cal], pats[cal]
    present = sorted(set(yc))
    nf = min([5] + [len(set(pcal[yc == st])) for st in present])
    if nf < 2:
        return None, nf
    rng = np.random.default_rng([SEED, 5, SETC[s], u['split'], LCODE[l], u['draw']])
    pmax = {}
    for p, st in zip(pcal, yc):
        pmax[p] = max(pmax.get(p, -1), st)
    fold_of_p = {}
    for st in (0, 1, 2):
        members = sorted(p for p in pmax if pmax[p] == st)
        perm = rng.permutation(len(members))
        for pos, j in enumerate(perm):
            fold_of_p[members[j]] = pos % nf
    return np.array([fold_of_p[p] for p in pcal]), nf


# ------------------------------------------------------------------ methods
def m2_thr(e, y):
    m = [e[y == st].mean() if (y == st).any() else np.nan for st in (0, 1, 2)]
    if not np.all(np.isfinite(m)):
        return None
    t01, t12 = (m[0] + m[1]) / 2, (m[1] + m[2]) / 2
    return min(t01, t12), t12


def m3_thr(e, y):
    u = np.unique(e)
    cands = np.concatenate([[-np.inf], (u[:-1] + u[1:]) / 2, [np.inf]])
    n = [int((y == st).sum()) for st in (0, 1, 2)]
    below = [np.searchsorted(np.sort(e[y == st]), cands, side='left').astype(np.int64) for st in (0, 1, 2)]
    f = [n[1] * n[2] if n[0] else 0, n[0] * n[2] if n[1] else 0, n[0] * n[1] if n[2] else 0]
    n = [max(x, 1) for x in n]
    A = below[0] * f[0] - below[1] * f[1]                       # r0(i) - c1(i), common denominator
    Bv = below[1] * f[1] + (n[2] - below[2]) * f[2]             # c1(j) + r2(j)
    pmax = np.maximum.accumulate(A)
    parg = np.zeros(len(A), int)
    best_i = 0
    for i in range(len(A)):
        if A[i] > A[best_i]:
            best_i = i
        parg[i] = best_i
    j = int(np.argmax(Bv + pmax))
    return cands[parg[j]], cands[j]


def stage_pred(e, thr):
    t01, t12 = thr
    return np.where(e >= t12, 2, np.where(e >= t01, 1, 0))


def t0_thr(p2, y):
    pos = np.sort(p2[y == 2])[::-1]
    if len(pos) == 0:
        return -np.inf
    m = -(-85 * len(pos) // 100)
    return pos[m - 1]


def rbacc(y, refer):
    pos = y == 2
    if not pos.any() or pos.all():
        return np.nan
    return (refer[pos].mean() + (~refer[~pos]).mean()) / 2


# ------------------------------------------------------------------ weighted metrics
def wrate(W, num, den):
    a = W @ num.T.astype(np.float32)
    b = W @ den.T.astype(np.float32)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(b > 0, a / b, np.nan)


def metric_block(W, y, EV, refer, pred3):
    """EV, refer: (U, N) bool; pred3 (U, N) or None. -> dict metric -> (B+1, U)."""
    pos = (y == 2)[None, :]
    sens = wrate(W, EV & pos & refer, EV & pos)
    spec = wrate(W, EV & ~pos & ~refer, EV & ~pos)
    out = dict(sens=sens, spec=spec, rbacc=(sens + spec) / 2)
    with np.errstate(invalid='ignore'):
        out['success'] = np.where(np.isfinite(sens) & np.isfinite(spec), ((sens > 0.85) & (spec > 0.825)).astype(float),
                                  np.nan)
    if pred3 is not None:
        rec = [wrate(W, EV & (y == st)[None, :] & (pred3 == st), EV & (y == st)[None, :]) for st in (0, 1, 2)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            out['bacc3'] = np.nanmean(np.stack(rec), 0)
    return out


def reduce_units(X, R):
    """X (B+1, U) -> point (mean over units of row 0), reps (B,) mean over resampled units."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        pt = float(np.nanmean(X[0]))
        reps = np.nanmean(X[1:][np.arange(R.shape[0])[:, None], R], 1)
    return pt, reps.astype(np.float32)


def wauc(score, pos, W):
    o = np.argsort(score, kind='mergesort')
    s, p, Wo = score[o], pos[o], W[:, o].astype(np.float64)
    start = np.r_[0, np.nonzero(np.diff(s))[0] + 1]
    gn = np.add.reduceat(Wo * ~p, start, axis=1)
    gp = np.add.reduceat(Wo * p, start, axis=1)
    less = np.cumsum(gn, 1) - gn
    with np.errstate(invalid='ignore', divide='ignore'):
        return (gp * (less + 0.5 * gn)).sum(1) / (gp.sum(1) * gn.sum(1))


# ------------------------------------------------------------------ workers
def q1_job(args):
    mi, s = args
    m = G['models'][mi]
    sd = G['setd'][s]
    E, P2, pred0 = load_scores(m['run'], G['data'])
    E, pred0, y, W = E[sd['idx']], pred0[sd['idx']], sd['y'], sd['W1']
    res = {}
    res['auc01'] = wauc(E, y >= 1, W)
    res['auc12'] = wauc(E, y >= 2, W)
    blk = metric_block(W, y, np.ones((1, len(y)), bool), (pred0 >= 2)[None, :], pred0[None, :])
    for k in ('sens', 'spec', 'rbacc', 'bacc3'):
        res[k] = blk[k][:, 0]
    return mi, s, {k: (float(v[0]), v[1:].astype(np.float32)) for k, v in res.items()}


def q3_job(args):
    mi, s = args
    m = G['models'][mi]
    sd = G['setd'][s]
    E_all, P2_all, pred0_all = load_scores(m['run'], G['data'])
    E, P2, pred0, y, W = E_all[sd['idx']], P2_all[sd['idx']], pred0_all[sd['idx']], sd['y'], sd['W2']
    N = len(y)
    out, extra = {}, {}
    ref0 = pred0 >= 2
    for l in LABELS:
        U = sd['units'][l]
        R = sd['R'][l]
        EV = np.stack([u['ev'] for u in U])
        refer = {'M0': np.repeat(ref0[None, :], len(U), 0)}
        pred3 = {'M0': np.repeat(pred0[None, :], len(U), 0)}
        for meth in ('M2', 'M3', 'T0'):
            refer[meth] = np.zeros((len(U), N), bool)
            pred3[meth] = np.zeros((len(U), N), np.int8)
        valid = {meth: np.ones(len(U), bool) for meth in ('M2', 'M3', 'T0')}
        chk_refer = np.zeros((len(U), N), bool)
        dec, actual, nck, gains, aux2 = np.zeros(len(U), bool), np.zeros(len(U)), 0, [], []
        for ui, u in enumerate(U):
            cal = u['cal']
            ec, yc = E[cal], y[cal]
            thr = m2_thr(ec, yc)
            if thr is None:
                valid['M2'][ui] = False
            else:
                pred3['M2'][ui] = stage_pred(E, thr)
                refer['M2'][ui] = E >= thr[1]
            thr3 = m3_thr(ec, yc)
            pred3['M3'][ui] = stage_pred(E, thr3)
            refer['M3'][ui] = E >= thr3[1]
            refer['T0'][ui] = P2 >= t0_thr(P2[cal], yc)
            # pre-adjustment check (M2, referral bAcc)
            adj, gain, lo = True, np.nan, np.nan
            if u['folds'] is None:
                nck += 1
            else:
                oof = np.zeros(len(cal), bool)
                for f in range(u['nf']):
                    te = u['folds'] == f
                    t = m2_thr(ec[~te], yc[~te])
                    oof[te] = (ref0[cal][te] if t is None else ec[te] >= t[1])
                gain = rbacc(yc, oof) - rbacc(yc, ref0[cal])
                if not np.isfinite(gain):
                    nck += 1
                else:
                    adj = gain > 0
                    g = np.array([rbacc(yc[ix], oof[ix]) - rbacc(yc[ix], ref0[cal][ix]) for ix in u['aux']])
                    lo = float(np.nanpercentile(g, 2.5)) if np.isfinite(g).any() else np.nan
            gains.append(gain)
            aux2.append(lo)
            dec[ui] = adj
            chk_refer[ui] = refer['M2'][ui] if adj else ref0
            actual[ui] = rbacc(y[u['ev']], refer['M2'][ui][u['ev']]) - rbacc(y[u['ev']], ref0[u['ev']]) \
                if valid['M2'][ui] else np.nan
        blocks = {}
        for meth in ('M0', 'M2', 'M3', 'T0'):
            ev = EV & (valid[meth][:, None] if meth != 'M0' else True)
            blocks[meth] = metric_block(W, y, ev, refer[meth], None if meth == 'T0' else pred3[meth])
        for meth, blk in blocks.items():
            for k, X in blk.items():
                out[('q3', l, meth, k)] = reduce_units(X, R)
                if meth != 'M0' and k in ('sens', 'spec', 'rbacc', 'bacc3'):
                    out[('q3', l, meth, 'd_' + k)] = reduce_units(X - blocks['M0'][k], R)
        # check
        cblk = metric_block(W, y, EV & valid['M2'][:, None], chk_refer, None)
        out[('check', l, 'M2', 'check')] = reduce_units(cblk['rbacc'], R)
        out[('check', l, 'M2', 'check_minus_adjust')] = reduce_units(cblk['rbacc'] - blocks['M2']['rbacc'], R)
        out[('check', l, 'M2', 'check_minus_fixed')] = reduce_units(cblk['rbacc'] - blocks['M0']['rbacc'], R)
        with np.errstate(invalid='ignore'):
            agree = (dec == (actual > 0))[np.isfinite(actual)]
        extra[('check', l)] = dict(agreement_rate=float(agree.mean()), adjust_rate=float(dec.mean()),
                                   n_not_checkable=int(nck), mean_expected_gain=float(np.nanmean(gains)),
                                   aux1_adjust_rate=float(np.nanmean(np.array(gains) > 0.02)),
                                   aux2_adjust_rate=float(np.nanmean(np.array(aux2) > 0)),
                                   n_units=len(U), n_invalid_M2=int((~valid['M2']).sum()))
        if l == 'k20':
            for ci in range(len(CATS)):
                cm = (sd['cat'] == ci)[None, :]
                for meth in ('M0', 'M2', 'M3', 'T0'):
                    ev = EV & cm & (valid[meth][:, None] if meth != 'M0' else True)
                    X = wrate(W, ev & refer[meth], ev)
                    out[('lesion', 'k20', meth, CATS[ci])] = reduce_units(X, R)
    return mi, s, out, extra


def _init(models, data, setd):
    G.update(models=models, data=data, setd=setd)


# ------------------------------------------------------------------ aggregation and output
def groups(models):
    gs = {}
    for i, m in enumerate(models):
        if m['setting'] == 'S1':
            gs.setdefault(('S1', m['backbone'], m['head'], 'with FGADR-trained'), []).append(i)
            if not m['fgadr']:
                gs.setdefault(('S1', m['backbone'], m['head'], 'without FGADR-trained'), []).append(i)
        else:
            gs.setdefault((m['setting'], m['backbone'], m['head'], 'lodo mean of 6' if m['setting'] == 'S2' else 'all6'),
                          []).append(i)
    return gs


def ci(reps):
    if not np.isfinite(reps).any():
        return np.nan, np.nan
    return float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))


def verdict(kind, metric, lo, hi):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 'not estimable'
    if kind == 'q3' and metric.startswith('d_'):
        return 'adjustment improves NMC referral' if lo > 0 else 'worse' if hi < 0 else 'no difference'
    if kind == 'check' and metric == 'check_minus_adjust':
        return 'check reduces loss' if lo > 0 else 'check increases loss' if hi < 0 else 'no difference'
    if kind == 'check' and metric == 'check_minus_fixed':
        return 'check better than fixed' if lo > 0 else 'check worse than fixed' if hi < 0 else 'no difference'
    return ''


def tidy_rows(kind, models, res, extra=None, n_units=None):
    rows = []
    gs = groups(models)
    keys = sorted({k for (mi, s), d in res.items() for k in d}, key=str)
    for s in SETS:
        for key in keys:
            lab, meth, metric = (key[1], key[2], key[3]) if kind != 'q1' else ('none', 'M0', key)
            nu = n_units.get(lab, '') if n_units else ''
            for mi, m in enumerate(models):
                if (mi, s) not in res or key not in res[(mi, s)]:
                    continue
                pt, reps = res[(mi, s)][key]
                lo, hi = ci(reps)
                rows.append(dict(model_type=m['setting'], backbone=m['backbone'], head=m['head'],
                                 train_site_or_heldout=m['source'], target='NMC', method=meth, label_amount=lab,
                                 metric=metric, estimate=pt, lo=lo, hi=hi, ci_type=CI_TYPE[kind], n_units=nu,
                                 fgadr_flag=m['fgadr'], set=s, level='model', n_models=1,
                                 verdict=verdict(kind, metric, lo, hi)))
            for g, mids in gs.items():
                if not all((mi, s) in res and key in res[(mi, s)] for mi in mids):
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    pt = float(np.nanmean([res[(mi, s)][key][0] for mi in mids]))
                    reps = np.nanmean(np.stack([res[(mi, s)][key][1] for mi in mids]), 0)
                lo, hi = ci(reps)
                r = dict(model_type=g[0], backbone=g[1], head=g[2], train_site_or_heldout=g[3], target='NMC', method=meth,
                         label_amount=lab, metric=metric, estimate=pt, lo=lo, hi=hi, ci_type=CI_TYPE[kind], n_units=nu,
                         fgadr_flag=g[3], set=s, level='group', n_models=len(mids), verdict=verdict(kind, metric, lo, hi))
                if extra is not None and kind == 'check':
                    ex = [extra[(mi, s)][('check', lab)] for mi in mids]
                    for f in ('agreement_rate', 'adjust_rate', 'aux1_adjust_rate', 'aux2_adjust_rate'):
                        r[f] = float(np.mean([e[f] for e in ex]))
                    r['n_not_checkable'] = int(sum(e['n_not_checkable'] for e in ex))
                rows.append(r)
    return rows


CI_TYPE = dict(q1='patient_bootstrap', q3='split_inclusive_patient', check='split_inclusive_patient',
               lesion='split_inclusive_patient')


def lock(folder):
    os.makedirs(folder, exist_ok=True)
    if G['synthetic']:
        return
    p = os.path.join(folder, 'ran.json')
    assert not os.path.exists(p), f'{p} exists: this task already ran once'
    json.dump(dict(start=C.now(), prereg_sha256=PREREG_SHA, argv=sys.argv), open(p, 'w'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['q1', 'q3', 'synthetic'])
    ap.add_argument('--procs', type=int, default=40)
    ap.add_argument('--out', default=S2)
    ap.add_argument('--nboot', type=int, default=2000)
    a = ap.parse_args()
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        assert os.environ.get(v) == '1', v
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert C.sha(PREREG) == PREREG_SHA, 'pre-registration changed'
    if a.stage == 'synthetic':
        assert not a.out.startswith(C.OUT)
        G.update(synthetic=True, B=a.nboot, out=a.out)
        stages = ['q1', 'q3']
    else:
        assert a.out == S2 and a.nboot == 2000
        stages = [a.stage]
    t0 = C.now()
    models = model_list()
    data = load_data()
    G['data'] = data
    setd = {s: build_set(s, data) for s in SETS}
    info = dict(start=t0, prereg_sha256=PREREG_SHA, script_sha256=C.sha(os.path.abspath(__file__)), B=G['B'],
                synthetic=G['synthetic'],
                sets={s: dict(n_images=int(len(sd['y'])), n_patients=sd['n_pat'],
                              stage_counts=np.bincount(sd['y'], minlength=3).tolist(),
                              short_units=sd['short'], n_units={l: len(sd['units'][l]) for l in LABELS},
                              not_checkable_folds={l: int(sum(u['folds'] is None for u in sd['units'][l]))
                                                   for l in LABELS})
                      for s, sd in setd.items()})
    jobs = [(mi, s) for mi in range(len(models)) for s in SETS]
    for st in stages:
        folder = os.path.join(G['out'], 'task1' if st == 'q1' else 'task2')
        lock(folder)
        _init(models, data, setd)   # fork: workers inherit G without pickling
        with Pool(a.procs) as pool:
            got = pool.map(q1_job if st == 'q1' else q3_job, jobs, chunksize=1)
        if st == 'q1':
            res = {(mi, s): r for mi, s, r in got}
            C.write_csv(os.path.join(G['out'], 'nmc_q1.csv'), tidy_rows('q1', models, res))
        else:
            res = {(mi, s): r for mi, s, r, _ in got}
            ext = {(mi, s): e for mi, s, _, e in got}
            nu = {l: len(setd['main']['units'][l]) for l in LABELS}
            for kind, fn in (('q3', 'nmc_q3.csv'), ('check', 'nmc_check.csv'), ('lesion', 'nmc_lesion_profile.csv')):
                sub = {k: {kk: v for kk, v in d.items() if kk[0] == kind} for k, d in res.items()}
                rows = tidy_rows(kind, models, sub, ext, nu)
                if kind == 'lesion':
                    cnt = {}
                    for s in SETS:
                        sd = setd[s]
                        for ci_, cname in enumerate(CATS):
                            msk = sd['cat'] == ci_
                            cnt[(s, cname)] = (int(msk.sum()), len(set(sd['pats'][msk])))
                    for r in rows:
                        n_img, n_pat = cnt[(r['set'], r['metric'])]
                        r.update(category_images=n_img, category_patients=n_pat,
                                 interpret='not interpreted (fewer than 20 images)' if n_img < 20 else '')
                C.write_csv(os.path.join(G['out'], fn), rows)
            json.dump({f'{models[mi]["run"]}|{s}': {str(k): v for k, v in e.items()} for (mi, s), e in ext.items()},
                      open(os.path.join(folder, 'check_extra_per_model.json'), 'w'), indent=0, ensure_ascii=False)
        info[f'{st}_end'] = C.now()
    json.dump(info, open(os.path.join(G['out'], f'manifest_{"_".join(stages)}.json'), 'w'), indent=1,
              ensure_ascii=False, default=str)
    print(json.dumps(info, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
