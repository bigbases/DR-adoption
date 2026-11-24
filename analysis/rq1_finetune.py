"""finetune step 3 (CPU, threads 1): evaluation and comparison of the fine-tuned runs (pre-registered).

  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python analysis/rq1_finetune.py [--procs 20]

Comparators on the same unit and evaluation images: locked (E[y]; refer = locked grade >= 2 from the saved
probabilities, see fix_locked_20261013), M2 and T0 on the N-sample, lastlayer last-layer retraining recomputed with lastlayer
functions and seeds on the same N-sample, backbone fine-tuning (random, check). Intervals: 5 units resampled
(multinomial, seed [20261015, 3, target]) x evaluation weights (public per_image_lesion, NMC nmc patients), 2,000 replicates.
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
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = PROJ_ROOT
import lib_public as PUB  # noqa: E402
import nmc_common as NMC  # noqa: E402
import rq3_nmc as NMCA  # noqa: E402
import step1_diagnosis as DIAG  # noqa: E402
import rq1_lastlayer_pilot as LLP  # noqa: E402
import rq1_lastlayer as LL  # noqa: E402
import rq1_finetune_units as U  # noqa: E402

OUT = DR_OUT + '/results/finetune'
PREREG_SHA = 'eb55c73a0f547fc2f819a1dc87fba454ae20b103901c690a3abd738de88fab81'
B = 2000
G = {}


def unit_job(args):
    key, model, target, u, conds = args
    un = dict(np.load(os.path.join(OUT, 'units', key + '.npz')))
    cal, ev = un['train_idx'], un['eval_idx']
    if target == 'NMC':
        sd, data = G['sd'], G['data']
        E, P2, pred0 = (a[sd['idx']] for a in NMCA.load_scores(model, data))
        y = sd['y']
        z = np.load(os.path.join(LLP.backbones, model, 'NMC.npz'))
        X = z['feats'][sd['idx']].astype(np.float64)
        pos = y >= 2
        W = sd['W2'][:, ev]
        thr = NMCA.m2_thr(E[cal], y[cal])
        m2ref = (E[ev] >= thr[1]) if thr else np.zeros(len(ev), bool)
        t0ref = P2[ev] >= NMCA.t0_thr(P2[cal], y[cal])
        cnt = {}
        for p in sd['pats'][cal]:
            cnt[p] = cnt.get(p, 0) + 1
        w = np.array([1.0 / cnt[p] for p in sd['pats'][cal]])
        folds, nf = LLP.folds_patients([20261014, 4, u, 0], y[cal], sd['pats'][cal])
        ref0 = pred0 >= 2
    else:
        z = np.load(U.per_image_job(model, target))
        meta = json.loads(str(z['meta']))
        y = z['y'].astype(int)
        pos = y >= 2
        E = z['score_E'].astype(np.float64)
        P2 = PUB.p2(z['probs_pre'])
        ref0 = U.locked_grade(z['probs_pre'], meta['head']) >= 2
        W = PUB.img_weights(meta)[:, ev]
        tb = PUB.FC.estimate_boundaries_midpoint(E[cal], y[cal])
        m2ref = E[ev] >= tb[1]
        t0ref = P2[ev] >= DIAG.t0_thr(P2[cal], pos[cal])
        cfg, jd = LL.jd_of(meta['job'])
        d, _ = PUB.load(cfg, jd)
        X = np.asarray(d['X'], np.float64)[d['keep']]
        assert np.array_equal(np.asarray(d['y'])[d['keep']], y)
        rep, dr = (0, u) if target == 'DDR' else (u, 0)
        groups = LLP.ddr_groups(PUB.ddr_set('DDR')[0]) if target == 'DDR' else np.arange(len(y))
        folds, nf = LLP.folds_patients([20261014, 3, meta['set_code'], meta['dom_idx'], rep, 1, dr], y[cal], groups[cal])
        w = np.ones(len(cal))
    assert np.array_equal(un['ref'].astype(bool), pos)
    pe = pos[ev]
    out = {}
    out['locked'] = LLP.eval_rows(W, E[ev], pe, ref0[ev])
    out['M2'] = LLP.eval_rows(W, None, pe, m2ref)
    out['T0'] = LLP.eval_rows(W, P2[ev], pe, t0ref)
    tu = LLP.train_unit('lr', X[cal], y[cal], w, folds, nf)
    scorer, t, C, _ = tu
    sll = scorer(X[ev])
    out['lastlayer_lastlayer'] = LLP.eval_rows(W, sll, pe, sll >= t)
    scs = {'locked': E[ev], 'lastlayer_lastlayer': sll}
    for c in conds:
        f = np.load(os.path.join(OUT, 'scores', f'{key}__{c}.npz'))
        assert np.array_equal(f['eval_idx'], ev)
        s = f['score'].astype(np.float64)
        out[f'finetune_{c}'] = LLP.eval_rows(W, s, pe, s >= float(f['threshold']))
        scs[f'finetune_{c}'] = s
    # lesion profile at matched specificity (RLDR, NMC)
    lesion = {}
    if target in ('RLDR', 'NMC'):
        cat = un['cat'][ev]
        sel = np.isin(cat, un['selected']) & pe
        notsel = ~np.isin(cat, un['selected']) & pe
        for name, s in scs.items():
            ref2d = LLP.specmatched_refer(s, pe, W)
            R_ = LLP.cat_rates(W, cat, ref2d)
            for ci, cname in enumerate(NMCA.CATS):
                lesion[(name, cname)] = R_[:, ci]
            Wf = np.asarray(W, np.float64)
            with np.errstate(invalid='ignore', divide='ignore'):
                lesion[(name, 'selected profiles (referable)')] = (Wf[:, sel] * ref2d[:, sel]).sum(1) / Wf[:, sel].sum(1)
                lesion[(name, 'other referable')] = (Wf[:, notsel] * ref2d[:, notsel]).sum(1) / Wf[:, notsel].sum(1)
    return key, model, target, u, out, lesion, dict(C=C, nf=nf), {NMCA.CATS[c]: int((un['cat'][ev] == c).sum()) for c in range(len(NMCA.CATS))}


DIFFS = [('finetune_random', 'locked', ('auc', 'spec85', 'rbacc', 'sens', 'spec')), ('finetune_random', 'M2', ('rbacc',)),
         ('finetune_random', 'T0', ('rbacc',)), ('finetune_random', 'lastlayer_lastlayer', ('spec85', 'rbacc', 'auc')),
         ('finetune_check', 'finetune_random', ('spec85', 'rbacc', 'auc')), ('finetune_check', 'locked', ('spec85',))]


def ci(r):
    r = r[np.isfinite(r)]
    return (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))) if len(r) else (np.nan, np.nan)


def verdict(meth, metric, lo, hi):
    if metric == 'spec85' and meth == 'finetune_random - locked':
        return 'ordering improved' if lo > 0 else ('ordering worse' if hi < 0 else 'no difference')
    if metric == 'spec85' and meth == 'finetune_random':
        return 'target reachable' if lo >= 0.825 else 'target not reachable'
    if metric == 'selected profiles (referable)' and meth == 'finetune_check - finetune_random':
        return 'check-based training improves the profile' if lo > 0 else ('worse' if hi < 0 else 'no difference')
    return ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=20)
    a = ap.parse_args()
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        assert os.environ.get(v) == '1', v
    assert NMC.sha(os.path.join(OUT, 'README_prereg_frozen.md')) == PREREG_SHA
    p = os.path.join(OUT, 'analysis_ran.json')
    assert not os.path.exists(p), 'analysis already ran once'
    json.dump(dict(start=NMC.now(), prereg_sha256=PREREG_SHA), open(p, 'w'))
    data = NMCA.load_data()
    NMCA.G['data'] = data
    G.update(data=data, sd=NMCA.build_set('main', data))
    runs = list(csv.DictReader(open(os.path.join(OUT, 'runs.csv'))))
    jobs = {}
    for r in runs:
        jobs.setdefault((r['key'], r['model'], r['target'], int(r['unit'])), []).append(r['condition'])
    with Pool(a.procs) as pool:
        res = pool.map(unit_job, [(*k, tuple(v)) for k, v in jobs.items()], chunksize=1)
    counts = {t: np.vstack([np.ones((1, 5)), np.random.default_rng([U.SEED, 3, U.TCODE[t]]).multinomial(5, np.full(5, .2), size=B)])
              for t in U.TCODE}
    # assemble per (model, target): (B+1, 5) per method/metric
    per = {}
    lp = {}
    rows = []
    for key, model, target, u, out, lesion, cc, ncat in res:
        mk = (model, target)
        for meth, d in out.items():
            for k, v in d.items():
                per.setdefault(mk, {}).setdefault((meth, k), np.full((B + 1, 5), np.nan))[:, u] = v
                rows.append(dict(level='unit', model=model, target=target, unit=u, method=meth, metric=k, estimate=float(v[0])))
        for (name, cname), v in lesion.items():
            lp.setdefault(mk, {}).setdefault((name, cname), np.full((B + 1, 5), np.nan))[:, u] = v
        rows.append(dict(level='unit', model=model, target=target, unit=u, method='lastlayer_lastlayer', metric='chosen_C',
                         estimate=cc['C']))
    for mk, d in list(per.items()):
        for a_, b_, mets in DIFFS:
            for k in mets:
                if (a_, k) in d and (b_, k) in d:
                    d[(f'{a_} - {b_}', k)] = d[(a_, k)] - d[(b_, k)]
    for mk, d in list(lp.items()):
        for k in [x[1] for x in d if x[0] == 'finetune_check']:
            d[('finetune_check - finetune_random', k)] = d[('finetune_check', k)] - d[('finetune_random', k)]

    def summarise(store, kind):
        out_rows = []
        groups = {}
        for (model, target) in store:
            setting = 'S3' if model.endswith('all6') else 'S2'
            groups.setdefault((setting, target), []).append((model, target))
            for (meth, k), M in store[(model, target)].items():
                pt, reps = LLP.reduce(M, counts[target])
                lo, hi = ci(reps)
                out_rows.append(dict(level='model', model_type=setting, model=model, target=target, method=meth, metric=k,
                                     estimate=pt, lo=lo, hi=hi, n_models=1, verdict=verdict(meth, k, lo, hi), kind=kind))
        for (setting, target), mks in groups.items():
            if len(mks) < 2:
                continue
            keys = set.intersection(*[set(store[m]) for m in mks])
            for key in sorted(keys):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    vals = [LLP.reduce(store[m][key], counts[target]) for m in mks]
                    pt = float(np.nanmean([v[0] for v in vals]))
                    reps = np.nanmean(np.stack([v[1] for v in vals]), 0)
                lo, hi = ci(reps)
                out_rows.append(dict(level='group', model_type=setting, model='lodo mean of 6', target=target, method=key[0],
                                     metric=key[1], estimate=pt, lo=lo, hi=hi, n_models=len(mks),
                                     verdict=verdict(key[0], key[1], lo, hi), kind=kind))
        return out_rows
    res_rows = rows + summarise(per, 'results')
    NMC.write_csv(os.path.join(OUT, 'finetune_results.csv'), res_rows)
    lrows = summarise(lp, 'lesion')
    NMC.write_csv(os.path.join(OUT, 'finetune_lesion_profile.csv'), lrows)
    json.dump(dict(end=NMC.now(), script_sha256=NMC.sha(os.path.abspath(__file__)), n_units=len(res)),
              open(os.path.join(OUT, 'analysis_manifest.json'), 'w'), indent=1)
    print('done', len(res_rows), len(lrows))


if __name__ == '__main__':
    main()
