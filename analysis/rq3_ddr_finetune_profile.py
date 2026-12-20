"""DDR lesion-profile referral rates of the fully fine-tuned models (finetune, random condition) next to the external
model, at specificity-matched thresholds, as lastlayer did for DDR (post hoc, added after the finetune results).
Plan: sha256 in preregistration/finetune_ddr_profile/prereg_record.json (plan not distributed). CPU only, saved scores only;
lastlayer_pilot / lastlayer / finetune_units functions unchanged.

  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python analysis/rq3_ddr_finetune_profile.py run [--procs 35]
  ... synthetic --out <scratch> [--nboot 200]   (random scores, results discarded)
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

import lib_public as C18  # noqa: E402
import nmc_common as C21  # noqa: E402
import rq3_nmc as S2A  # noqa: E402
import rq1_lastlayer_pilot as L23  # noqa: E402
import rq1_lastlayer as L24  # noqa: E402
import rq1_finetune_units as U  # noqa: E402

RESULTS = DR_OUT + '/results'
OUT = RESULTS + '/finetune_ddr_profile'
E25 = RESULTS + '/finetune'
E24_PROFILE = RESULTS + '/lastlayer/lastlayer_lesion_profile_public.csv'
E25_RESULTS = os.path.join(E25, 'finetune_results.csv')
PREREG_SHA = '205e114e43521dcc748ab70a6931c52c919644936a5f93adc0104a17ceef0937'
SIX = U.SIX
MODELS = [U.lodo(t) for t in SIX] + [U.ALL6]
METHODS = [('locked', 'locked'), ('finetune', 'full fine-tuning')]
MIN_N = 20
AVG = 'lodo mean of 6'
TOL = 1e-6
G = dict(B=2000, synthetic=False)


def short(run):
    return run.split('_')[-1]


def unit_job(args):
    run, u = args
    key = f'DDR__{short(run)}__u{u}'
    un = dict(np.load(os.path.join(E25, 'units', key + '.npz')))
    ev = un['eval_idx']
    f = np.load(os.path.join(E25, 'scores', f'{key}__random.npz'))
    assert np.array_equal(f['eval_idx'], ev)
    z = np.load(U.per_image_job(run, 'DDR'))
    meta = json.loads(str(z['meta']))
    y = z['y'].astype(int)
    pos = y >= 2
    assert np.array_equal(un['ref'].astype(bool), pos)
    E = z['score_E'].astype(np.float64)[ev]
    s = f['score'].astype(np.float64)
    if G['synthetic']:
        rng = np.random.default_rng(zlib.crc32(key.encode()))
        E = np.clip(y[ev] + rng.normal(0, 1.2, len(ev)), 0, 4)
        s = y[ev] + rng.normal(0, 1.0, len(ev))
    W = C18.img_weights(meta)[:G['B'] + 1][:, ev]
    pe = pos[ev]
    cats = L24.lesion_cats('DDR', np.array([str(p) for p in z['images']]))
    ce = cats[ev]
    out = {}
    for m, sc in (('locked', E), ('finetune', s)):
        out[(m, 'spec85')] = L23.eval_rows(W, sc, pe, None)['spec85']
        R_ = L23.cat_rates(W, ce, L23.specmatched_refer(sc, pe, W))
        for c, cname in enumerate(S2A.CATS):
            out[(m, cname)] = R_[:, c]
    ncat = {S2A.CATS[c]: int((ce == c).sum()) for c in range(len(S2A.CATS))}
    info = dict(n_eval=int(len(ev)), n_lesion_all=int((cats >= 0).sum()), n_lesion_eval=int((ce >= 0).sum()))
    return run, u, out, ncat, info


def summarise(res):
    counts = np.vstack([np.ones((1, 5)), np.random.default_rng([U.SEED, 3, U.TCODE['DDR']]).multinomial(
        5, np.full(5, .2), size=2000)])[:G['B'] + 1]
    per = {}
    for run, u, out, _, _ in res:
        for k, v in out.items():
            per.setdefault(run, {}).setdefault(k, np.full((G['B'] + 1, 5), np.nan))[:, u] = v
    red = {run: {k: L23.reduce(M, counts) for k, M in d.items()} for run, d in per.items()}
    lodo = [U.lodo(t) for t in SIX]
    avg = {}
    for k in red[lodo[0]]:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            pt = float(np.nanmean([red[r][k][0] for r in lodo]))
            reps = np.nanmean(np.stack([red[r][k][1] for r in lodo]), 0)
        avg[k] = (pt, reps)
    red[AVG] = avg
    return red


def prev_e25():
    out = {}
    for r in csv.DictReader(open(E25_RESULTS)):
        if r['target'] == 'DDR' and r['level'] in ('model', 'group') and r['metric'] == 'spec85' \
                and r['method'] in ('locked', 'finetune_random'):
            out[(r['model'], 'finetune' if r['method'] == 'finetune_random' else 'locked')] = \
                tuple(float(r[x]) for x in ('estimate', 'lo', 'hi'))
    return out


def prev_e24():
    """(model key, method, combination) -> (estimate, lo, hi); model key = run name or AVG."""
    out = {}
    for r in csv.DictReader(open(E24_PROFILE)):
        if r['target'] != 'DDR' or r['label_amount'] != 'N' or r['backbone'] != 'resnet50' or r['head'] != 'ce':
            continue
        if r['model_type'] == 'S2':
            key = AVG if r['level'] == 'group' else (U.lodo(r['train_site_or_heldout'].replace('lodo-', ''))
                                                     if r['level'] == 'model' else None)
        elif r['model_type'] == 'S3':
            key = U.ALL6 if r['level'] in ('model', 'group') else None
        else:
            continue
        if key is None:
            continue
        out.setdefault((key, r['method'], r['metric'], r['level']), tuple(float(r[x]) for x in ('estimate', 'lo', 'hi')))
    return out


def close(a, b):
    return (np.isnan(a) and np.isnan(b)) or abs(a - b) <= TOL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--procs', type=int, default=35)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--nboot', type=int, default=2000)
    a = ap.parse_args()
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        assert os.environ.get(v) == '1', v
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    plan = os.path.join(OUT, 'README_prereg_frozen.md')
    if os.path.exists(plan) or not os.path.exists(os.path.join(OUT, 'NOT_DISTRIBUTED.md')):   # plan not distributed: hash check skipped
        assert C21.sha(plan) == PREREG_SHA, 'pre-registration changed'
    if a.stage == 'synthetic':
        assert not a.out.startswith(RESULTS)
        G.update(synthetic=True, B=a.nboot)
    else:
        assert a.out == OUT and a.nboot == 2000
        lock = os.path.join(OUT, 'ran.json')
        assert not os.path.exists(lock), 'already ran once'
        json.dump(dict(start=C21.now(), prereg_sha256=PREREG_SHA, argv=sys.argv), open(lock, 'w'), indent=1)
    os.makedirs(a.out, exist_ok=True)
    t0 = C21.now()
    jobs = [(r, u) for r in MODELS for u in range(5)]
    with Pool(a.procs) as pool:
        res = pool.map(unit_job, jobs, chunksize=1)
    ncats = {json.dumps(n, ensure_ascii=False, sort_keys=True) for _, _, _, n, _ in res}
    infos = {json.dumps(i, sort_keys=True) for _, _, _, _, i in res}
    assert len(ncats) == 1 and len(infos) == 1, (ncats, infos)
    ncat, info = res[0][3], res[0][4]
    red = summarise(res)

    # ---- reproduction checks
    repro, checks = [], []
    p25, p24 = prev_e25(), prev_e24()
    for mk in MODELS + [AVG]:
        for m in ('finetune', 'locked'):
            pt, reps = red[mk][(m, 'spec85')]
            lo, hi = L23.ci(reps)
            ref = p25.get((mk, m))
            ok = ref is not None and all(close(x, y) for x, y in zip((pt, lo, hi), ref))
            checks.append(dict(check='finetune spec85', model=mk, method=m, value=(pt, lo, hi), reference=ref, ok=ok))
            if not ok:
                repro.append(f'finetune spec85 {mk} {m}: now {pt:.6f} [{lo:.6f}, {hi:.6f}] vs finetune {ref}')
        for cname in S2A.CATS:
            pt = red[mk][('locked', cname)][0]
            lvl = 'group' if mk == AVG else ('group' if mk == U.ALL6 else 'model')
            ref = p24.get((mk, 'locked_specmatched', cname, lvl))
            ok = ref is not None and close(pt, ref[0])
            checks.append(dict(check='lastlayer locked_specmatched point', model=mk, method='locked', combination=cname,
                               value=pt, reference=None if ref is None else ref[0], ok=ok))
            if not ok:
                repro.append(f'lastlayer locked {mk} {cname}: now {pt} vs lastlayer {None if ref is None else ref[0]}')

    # ---- output table
    rows = []
    for mk in [U.lodo(t) for t in SIX] + [AVG, U.ALL6]:
        for m, mname in METHODS:
            for cname in S2A.CATS:
                pt, reps = red[mk][(m, cname)]
                lo, hi = L23.ci(reps)
                n = ncat[cname]
                rows.append(dict(model=mk if mk == AVG else short(mk), n_models=6 if mk == AVG else 1, method=mname,
                                 combination=cname, refer_rate=pt, lo=lo, hi=hi, n_images_eval=n,
                                 reported=n >= MIN_N, note='' if n >= MIN_N else 'not reported (fewer than 20 evaluation images)'))
    C21.write_csv(os.path.join(a.out, 'ddr_finetune_profile.csv'), rows)
    C21.write_csv(os.path.join(a.out, 'repro_checks.csv'),
                  [dict(r, value=json.dumps(r['value']), reference=json.dumps(r['reference'])) for r in checks])

    # ---- report
    def fmt(pt, lo, hi):
        return 'NA' if not np.isfinite(pt) else f'{pt:.3f} [{lo:.3f}, {hi:.3f}]'
    L = ['# DDR lesion-profile referral rates of the fully fine-tuned models', '',
         '**Post hoc analysis.** The finetune plan computed lesion-profile referral rates at RLDR and NMC only; this DDR '
         'computation was added after the finetune results were known. Saved scores only, no training.', '']
    if G['synthetic']:
        L += ['**Check run on random scores. Results are not used.**', '']
    L += ['## Reproduction checks', '']
    if repro:
        L += [f'{len(repro)} values differ:', ''] + [f'- {x}' for x in repro] + ['']
    else:
        n25 = sum(c['check'] == 'finetune spec85' for c in checks)
        n24 = sum(c['check'] != 'finetune spec85' for c in checks)
        L += [f'- DDR spec@sens85 (full fine-tuning, locked) equals finetune_results.csv within 1e-6 in all {n25} cases.',
              f'- Locked lesion-profile referral rates equal lastlayer_lesion_profile_public.csv within 1e-6 in all {n24} cases.', '']
    for mk, lab in ((AVG, 'mean of 6'), (U.ALL6, 'all6')):
        pt, reps = red[mk][('finetune', 'spec85')]
        lo, hi = L23.ci(reps)
        L.append(f'- spec@sens85, full fine-tuning, {lab}: {fmt(pt, lo, hi)}')
    L += ['', '## Mean of 6 (lodo): referral rate by lesion profile, threshold at specificity 0.825', '',
          f'Thresholds were set on all {info["n_eval"]:,} evaluation images. Of the 754 images with lesion information, '
          f'{info["n_lesion_eval"]} are on the evaluation side. Intervals: 95% (evaluation weights x unit resampling, 2,000).', '',
          '| Lesion profile | Evaluation images | locked | full fine-tuning | last-layer (N) |', '|---|---:|---|---|---|']
    for cname in S2A.CATS:
        n = ncat[cname]
        if n == 0:
            continue
        if n < MIN_N:
            L.append(f'| {cname} | {n} | not reported | not reported | not reported |')
            continue
        cells = [fmt(red[AVG][('locked', cname)][0], *L23.ci(red[AVG][('locked', cname)][1])),
                 fmt(red[AVG][('finetune', cname)][0], *L23.ci(red[AVG][('finetune', cname)][1]))]
        ll = p24.get((AVG, 'retrained_specmatched', cname, 'group'))
        cells.append('NA' if ll is None else fmt(*ll))
        L.append(f'| {cname} | {n} | ' + ' | '.join(cells) + ' |')
    zero = [c for c in S2A.CATS if ncat[c] == 0]
    L += ['', f'Profiles without evaluation images: {", ".join(zero)}.' if zero else '',
          'Last-layer values are taken from lastlayer_lesion_profile_public.csv (DDR, S2 lodo mean, N, retrained_specmatched), '
          'with the intervals of its own unit resampling.', '',
          'Per-model values and all6 are in ddr_finetune_profile.csv.', '']
    open(os.path.join(a.out, 'report.md'), 'w').write('\n'.join(L))
    man = dict(start=t0, end=C21.now(), prereg_sha256=PREREG_SHA, script_sha256=C21.sha(os.path.abspath(__file__)),
               synthetic=G['synthetic'], B=G['B'], n_units=len(res), counts_seed=[U.SEED, 3, U.TCODE['DDR']],
               inputs=dict(finetune_results_sha=C21.sha(E25_RESULTS), lastlayer_profile_sha=C21.sha(E24_PROFILE),
                           ddr_features_sha=C21.sha(C18.DDR_FEATURES)),
               images=info, combination_images_eval=ncat, repro_messages=repro)
    json.dump(man, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(dict(repro_messages=repro, n_rows=len(rows), images=info), ensure_ascii=False))


if __name__ == '__main__':
    main()
