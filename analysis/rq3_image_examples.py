"""image_examples: visual case figures (pre-registered: results/image_examples/README_prereg_frozen.md). CPU only, threads 1, no training.

  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python analysis/rq3_image_examples.py

Task 1: site cases (APTOS / Retinal-Lesions / NMC): score distribution + ROC with target region and the operating points
of locked, midpoint, T0, last-layer retraining (lastlayer N, split 0 draw 0, recomputed deterministically) and backbone
retraining (finetune random, unit 0). Task 2: lesion-combination image examples (NMC, RL), median-closest rule.
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import json
import os
import sys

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

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

OUT = DR_OUT + '/results/image_examples'
PREREG_SHA = 'b0b6d3ad712d7046080df143c43b70686bce48c34c50b989d69e7927acc48828'
finetune = DR_OUT + '/results/finetune/scores'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#d9d8d4'
CAT_EN = ['PDR finding', 'no lesion', 'MA only', 'HE only', 'EX only', 'CWS only', 'MA+HE only',
          '>=2 referable lesion types', 'MA + EX or CWS']
SINGLE = [3, 4, 5]   # HE only, EX only, CWS only


def nmc_model():
    import csv
    rows = [r for r in csv.DictReader(open(DR_OUT + '/results/step1_diagnosis/correction_20261013/diag_site_corrected.csv'))
            if r['level'] == 'model' and r['target'] == 'NMC' and r['set'] == 'main' and r['score'] == 'E'
            and r['metric'] == 'spec_at_sens85' and r['model_type'] == 'S2' and r['backbone'] == 'resnet50']
    v = sorted((float(r['estimate']), r['train_site_or_heldout']) for r in rows)
    assert len(v) == 6
    med = (v[2][0] + v[3][0]) / 2
    order = ['lodo-' + t for t in U.SIX]
    best = min(v, key=lambda x: (abs(x[0] - med), order.index(x[1])))
    return best[1], med, v


def site_public(t):
    run = U.lodo(t)
    z = np.load(U.per_image_job(run, t))
    meta = json.loads(str(z['meta']))
    y = z['y'].astype(int)
    pos = y >= 2
    ev = np.nonzero(z['eval_mask'][0])[0]
    E = z['score_E'].astype(np.float64)
    P2 = PUB.p2(z['probs_pre'])
    locked = U.locked_grade(z['probs_pre'], meta['head']) >= 2
    ls = PUB.lsets_of(meta)
    li = ls.index(('k20', 0))
    m2ref = z['pred_M2'][0, li] >= 2
    cal20 = PUB.labelled_items(z, meta, 0, li)
    t0 = DIAG.t0_thr(P2[cal20], pos[cal20])
    tau12 = float(np.asarray(PUB.FC.estimate_boundaries_midpoint(E[cal20], y[cal20]))[1])
    code, di = meta['set_code'], meta['dom_idx']
    cal, _ = LL.n_draw_public(y, np.nonzero(z['cal_mask'][0])[0], np.random.default_rng([20261014, 1, code, di, 0, 0]))
    cfg, jd = LL.jd_of(meta['job'])
    d, _ = PUB.load(cfg, jd)
    X = np.asarray(d['X'], np.float64)[d['keep']]
    folds, nf = LLP.folds_patients([20261014, 3, code, di, 0, 1, 0], y[cal], np.arange(len(y))[cal])
    sc, tll, C, _ = LLP.train_unit('lr', X[cal], y[cal], np.ones(len(cal)), folds, nf)
    f = np.load(os.path.join(finetune, f'{t}__lodo-{t}__u0__random.npz'))
    assert np.array_equal(f['eval_idx'], ev)
    cats = LL.lesion_cats(t, np.array([str(p) for p in z['images']])) if t == 'RLDR' else np.full(len(y), -1)
    paths = np.array([os.path.join(U.GDR_IMG, str(p)) for p in z['images']])
    ids = np.array([os.path.splitext(os.path.basename(str(p)))[0] for p in z['images']])
    return dict(site=t, model=run, ev=ev, y=y, pos=pos, E=E, P2=P2, locked=locked, m2ref=m2ref, t0=t0, tau12=tau12,
                ll=sc(X[ev]), ll_t=tll, ft=f['score'].astype(np.float64), ft_t=float(f['threshold']), cats=cats,
                paths=paths, ids=ids, grade_name='grade')


def site_nmc(src):
    run = f'20260901_GDRNet_ce_resnet50_{src}'
    data = NMCA.load_data()
    NMCA.G['data'] = data
    sd = NMCA.build_set('main', data)
    E, P2, pred0 = (a[sd['idx']] for a in NMCA.load_scores(run, data))
    y, pats = sd['y'], sd['pats']
    pos = y >= 2
    half = {u['split']: u for u in sd['units']['half']}
    ev = np.nonzero(half[0]['ev'])[0]
    u20 = [u for u in sd['units']['k20'] if u['split'] == 0 and u['draw'] == 0][0]
    tau01, tau12 = NMCA.m2_thr(E[u20['cal']], y[u20['cal']])
    t0 = NMCA.t0_thr(P2[u20['cal']], y[u20['cal']])
    cal, _ = LL.n_draw_nmc(y, pats, half[0]['cal'], np.random.default_rng([20261014, 2, 0, 0]))
    cnt = {}
    for p in pats[cal]:
        cnt[p] = cnt.get(p, 0) + 1
    w = np.array([1.0 / cnt[p] for p in pats[cal]])
    X = np.load(os.path.join(LLP.backbones, run, 'NMC.npz'))['feats'][sd['idx']].astype(np.float64)
    folds, nf = LLP.folds_patients([20261014, 4, 0, 0], y[cal], pats[cal])
    sc, tll, C, _ = LLP.train_unit('lr', X[cal], y[cal], w, folds, nf)
    f = np.load(os.path.join(finetune, f'NMC__{src}__u0__random.npz'))
    assert np.array_equal(f['eval_idx'], ev)
    ids = data['image_id'][sd['idx']]
    return dict(site='NMC', model=run, ev=ev, y=y, pos=pos, E=E, P2=P2, locked=pred0 >= 2, m2ref=E >= tau12, t0=t0,
                tau12=tau12, ll=sc(X[ev]), ll_t=tll, ft=f['score'].astype(np.float64), ft_t=float(f['threshold']),
                cats=sd['cat'], paths=np.array([NMC.prep_path(i) for i in ids]), ids=ids, grade_name='stage')


def sens_spec(ref, pos):
    return float(ref[pos].mean()), float((~ref[~pos]).mean())


def task1(sites):
    rows = []
    fig, axes = plt.subplots(len(sites), 2, figsize=(10.5, 3.6 * len(sites)), gridspec_kw=dict(width_ratios=[1.15, 1]))
    for r, s in enumerate(sites):
        ev, pos = s['ev'], s['pos'][s['ev']]
        E = s['E'][ev]
        ax = axes[r, 0]
        bins = np.linspace(0, 4, 41)
        ax.hist(E[~pos], bins=bins, density=True, color='#c9c8c3', edgecolor='white', linewidth=0.6,
                label=f'non-referable (n={int((~pos).sum())})')
        ax.hist(E[pos], bins=bins, density=True, histtype='step', color=INK, linewidth=1.6,
                label=f'referable (n={int(pos.sum())})')
        ax.axvline(s['tau12'], color=BLUE, linestyle='--', linewidth=1.6, label='midpoint threshold (20/grade)')
        ax.set_xlabel('expected grade E[y] (received model)')
        ax.set_ylabel('density')
        ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
        ax.legend(frameon=False, fontsize=8, loc='upper right')
        ax.set_title(f"{s['title']} — score distribution", fontsize=10, loc='left')
        ax = axes[r, 1]
        ax.add_patch(plt.Rectangle((0, 0.85), 0.175, 0.15, color='#e6e5e1', zorder=0))
        ax.text(0.005, 0.855, 'target region', fontsize=7.5, color=MUTED, va='bottom')
        curves = [('received (locked)', E, BLUE), ('last-layer retrained', s['ll'], ORANGE),
                  ('backbone retrained', s['ft'], AQUA)]
        for name, sc, col in curves:
            fpr, tpr, _ = roc_curve(pos, sc)
            s85 = float(DIAG.spec85(sc, pos, np.ones((1, len(sc)), int))[0])
            auc = roc_auc_score(pos, sc)
            ax.plot(fpr, tpr, color=col, linewidth=2, label=f'{name} (spec@sens85 {s85:.2f})')
            rows.append(dict(site=s['site'], model=s['model'], kind='curve', method=name, auc=auc, spec_at_sens85=s85,
                             n_eval=len(ev), n_pos=int(pos.sum())))
            for a, b in zip(fpr, tpr):
                rows.append(dict(site=s['site'], kind='roc_point', method=name, fpr=float(a), tpr=float(b)))
        pts = [('received', s['locked'][ev], 'o', BLUE, True), ('midpoint', s['m2ref'][ev], 's', BLUE, False),
               ('T0', s['P2'][ev] >= s['t0'], '^', MUTED, True),
               ('last-layer', s['ll'] >= s['ll_t'], 'D', ORANGE, True), ('backbone', s['ft'] >= s['ft_t'], '*', AQUA, True)]
        handles = []
        for name, ref, mk, col, fill in pts:
            se, sp = sens_spec(ref, pos)
            handles.append(ax.scatter(1 - sp, se, marker=mk, s=130 if mk == '*' else 60, facecolor=col if fill else 'white',
                                      edgecolor=INK if fill else col, linewidths=0.8 if fill else 2, zorder=5,
                                      label=f'{name} decision'))
            rows.append(dict(site=s['site'], model=s['model'], kind='operating_point', method=name, sens=se, spec=sp,
                             n_eval=len(ev), n_pos=int(pos.sum())))
        ax.set_xlim(0, 0.6)
        ax.set_ylim(0.4, 1.0)
        ax.set_xlabel('1 − specificity')
        ax.set_ylabel('sensitivity')
        ax.grid(color=GRID, linewidth=0.6)
        lines = [h for h in ax.get_lines()]
        leg1 = ax.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=7.3, loc='lower right')
        ax.add_artist(leg1)
        ax.legend(handles=handles, frameon=False, fontsize=7.3, loc='center right', bbox_to_anchor=(1.0, 0.42))
        ax.set_title(f"{s['title']} — referral ROC", fontsize=10, loc='left')
    for ax in axes.ravel():
        for sp_ in ('top', 'right'):
            ax.spines[sp_].set_visible(False)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'fig_site_cases.{ext}'), dpi=300)
    plt.close(fig)
    NMC.write_csv(os.path.join(OUT, 'case_points.csv'), rows)


def pick(idx, score, k):
    if len(idx) == 0:
        return []
    med = np.median(score[idx])
    return sorted(idx, key=lambda i: (abs(score[i] - med), i))[:k]


def task2(s, tag):
    ev = s['ev']
    pos, cats = s['pos'], s['cats']
    lk = s['locked']
    ft = np.zeros(len(pos), bool)
    ftscore = np.full(len(pos), np.nan)
    ftscore[ev] = s['ft']
    ft[ev] = s['ft'] >= s['ft_t']
    E = s['E']
    cells = [('correct referral', ev[pos[ev] & lk[ev]], E, 2)]
    for c in SINGLE:   # one row in the figure: 'missed (single lesion type, no MA)'
        cells.append((f'missed: {CAT_EN[c]}', ev[pos[ev] & ~lk[ev] & (cats[ev] == c)], E, 1))
    cells += [('false referral', ev[~pos[ev] & lk[ev]], E, 2),
              ('fixed by backbone retraining', ev[pos[ev] & ~lk[ev] & ft[ev]], ftscore, 2),
              ('newly missed after retraining', ev[pos[ev] & lk[ev] & ~ft[ev]], ftscore, 2)]
    sel = []
    for name, idx, sc, k in cells:
        chosen = pick(list(idx), sc, k)
        for i in chosen:
            sel.append(dict(site=s['site'], model=s['model'], cell=name, n_in_cell=len(idx), image=str(s['ids'][i]),
                            grade_or_stage=int(s['y'][i]), lesion=CAT_EN[cats[i]] if cats[i] >= 0 else '',
                            locked_refer=bool(lk[i]), locked_E=round(float(E[i]), 3),
                            backbone_refer=bool(ft[i]), backbone_score=round(float(ftscore[i]), 3),
                            backbone_threshold=round(s['ft_t'], 3)))
        if len(chosen) < k:
            sel.append(dict(site=s['site'], cell=name, n_in_cell=len(idx), image='', note=f'{len(chosen)}/{k} available'))
    shown = [dict(r, row='missed (single lesion type, no MA)' if r['cell'].startswith('missed:') else r['cell'])
             for r in sel if r.get('image')]
    rows_names = list(dict.fromkeys(r['row'] for r in shown))
    ncol = max(sum(r['row'] == n for r in shown) for n in rows_names)
    fig, axes = plt.subplots(len(rows_names), ncol, figsize=(3.1 * ncol, 3.55 * len(rows_names)), squeeze=False)
    lookup = {str(i): p for i, p in zip(s['ids'], s['paths'])}
    for r, n in enumerate(rows_names):
        items = [x for x in shown if x['row'] == n]
        for c in range(ncol):
            ax = axes[r, c]
            ax.axis('off')
            if c >= len(items):
                continue
            x = items[c]
            im = Image.open(lookup[x['image']]).convert('RGB').resize((400, 400))
            ax.imshow(im)
            ax.set_title(n if c == 0 else '', fontsize=9, loc='left', color=INK)
            cap = (f"{x['image']} | {s['grade_name']} {x['grade_or_stage']}" + (f"\n{x['lesion']}" if x['lesion'] else '')
                   + f"\nreceived: {'refer' if x['locked_refer'] else 'no'} (E={x['locked_E']:.2f})"
                   + f"\nretrained: {'refer' if x['backbone_refer'] else 'no'} (p={x['backbone_score']:.2f})")
            ax.text(0.0, -0.02, cap, transform=ax.transAxes, fontsize=7, va='top', color=INK)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'fig_lesion_examples_{tag}.{ext}'), dpi=300)
    plt.close(fig)
    return sel


def main():
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        assert os.environ.get(v) == '1', v
    assert NMC.sha(os.path.join(OUT, 'README_prereg_frozen.md')) == PREREG_SHA
    lock = os.path.join(OUT, 'ran.json')
    assert not os.path.exists(lock), 'already made once'
    t0 = NMC.now()
    src, med, allv = nmc_model()
    a, rl, nm = site_public('APTOS'), site_public('RLDR'), site_nmc(src)
    a['title'] = 'APTOS (threshold problem)'
    rl['title'] = 'Retinal-Lesions (ordering problem)'
    nm['title'] = f'NMC (ordering problem; {src})'
    task1([a, rl, nm])
    sel = task2(nm, 'nmc') + task2(rl, 'rl')
    NMC.write_csv(os.path.join(OUT, 'selected_examples.csv'), sel)
    json.dump(dict(end=NMC.now(), script_sha256=NMC.sha(os.path.abspath(__file__)), nmc_model=src, nmc_median=med,
                   nmc_per_model=allv), open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1)
    json.dump(dict(start=t0, end=NMC.now(), prereg_sha256=PREREG_SHA), open(lock, 'w'))
    print('done', src, med)


if __name__ == '__main__':
    main()
