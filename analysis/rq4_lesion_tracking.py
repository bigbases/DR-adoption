"""public_sites_v1 task 2: within-grade lesion tracking of model scores (per_image_lesion 2-2 method), Retinal-Lesions (main) + DDR (appendix).

Scores come from the task-1 per-image files (CE: E = softmax @ 0..4; CORAL: s = w'f, no bias), standardized on the
analysis set. OLS z ~ grade dummies + standardized lesion features; percentile CIs from a case bootstrap shared by
all models. Cells average coefficients per replicate within (setting x backbone x head), never across backbones.

  $E python analysis/rq4_lesion_tracking.py run --procs 40
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import json
import os
import sys

import numpy as np

import lib_public as C  # noqa: E402

import rq4_lesion_weights as LF  # noqa: E402  (unchanged: load_table, design, grade_dummies, ols_fit)

import rq3_ddr_lesions as DL  # noqa: E402  (unchanged: design)

RL_SEED = 20260930
DDR_SEED = [20260930, 18, 2]
G = dict(out=C.OUT, synthetic=False)


def verdict(lo, hi):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 'not estimable'
    return 'tracks (+)' if lo > 0 else 'opposite (-)' if hi < 0 else 'unclear'


# ------------------------------------------------------------------ inputs
def ddr_main_rows():
    rows = [r for r in C.read_csv(C.DDR_FEATURES) if r['gdr_cls'] in ('identical', 'same_photo_altered')
            and r['gdr_group_conflict'] == 'False' and r['gdr_use'] == 'main']
    return rows


def rl_inputs(models):
    if G['synthetic']:
        rng = np.random.default_rng(1)
        m = models[0]
        ids = np.array(list(m['s']))
        y = np.array(m['y'])
        n = len(ids)
        X = rng.standard_normal((n, 18))
        return ids, y, X, [f'f{j}' for j in range(18)]
    ids, rows, y = LF.load_table()
    keep, names, X, steps = LF.design(rows, 'gt0')
    return np.array(ids), y['consensus'], X, names


def ddr_inputs(cnt_key, models):
    if G['synthetic']:
        rng = np.random.default_rng(2)
        m = models[0]
        sel = [i for i, g in enumerate(m['y']) if g >= 1][:120]
        paths = np.array(list(m['s']))[sel]
        y = np.array(m['y'])[sel]
        n = len(paths)
        X = rng.standard_normal((n, 12))
        return paths, y, X, [f'f{j}' for j in range(12)]
    rows = ddr_main_rows()
    assert len(rows) == 754, len(rows)
    paths = np.array([r['gdr_path'] for r in rows])
    y = np.array([int(r['off_grade']) for r in rows])
    keep, names, X, steps = DL.design(rows, cnt_key)
    return paths, y, X, names


def model_scores(per_image, target, key_of):
    """-> list of dict(job, key, s) for every task-1 job with this target; s indexed by key_of(image rel)."""
    out = []
    for f in sorted(os.listdir(per_image)):
        if not f.endswith(f'__{target}.npz'):
            continue
        z = np.load(os.path.join(per_image, f))
        meta = json.loads(str(z['meta']))
        s = z['s_coral'] if meta['head'] == 'coral' else z['score_E']
        out.append(dict(job=meta['job'], y=z['y'].astype(int).tolist(),
                        s=dict(zip((key_of(r) for r in z['images']), s.astype(np.float64)))))
    return out


def rl_key(rel):
    return os.path.splitext(os.path.basename(str(rel)))[0]


# ------------------------------------------------------------------ analysis
def ols_boot(D, X, Yz, Bi):
    Z = np.column_stack([D, X])
    coef, _ = LF.ols_fit(Z, Yz)
    q = D.shape[1]
    bc = np.empty((len(Bi), X.shape[1], Yz.shape[1]))
    for b, idx in enumerate(Bi):
        c, _ = LF.ols_fit(Z[idx], Yz[idx])
        bc[b] = c[q:]
    return coef[q:], bc


def is_main_s1(job):
    return not (job[0] == 'S1' and job[3] == 'FGADR')


def analyse(set_name, ids, y, X, names, models, D, Bi, variant):
    for m in models:
        assert all(i in m['s'] for i in ids), (set_name, m['job'])
    S = np.column_stack([[m['s'][i] for i in ids] for m in models])
    Yz = (S - S.mean(0)) / S.std(0)
    coef, bc = ols_boot(D, X, Yz, Bi)
    per = []
    for mi, m in enumerate(models):
        for j, nm in enumerate(names):
            lo, hi = C.pct(bc[:, j, mi])
            per.append({**dict(zip(C.JOBF, m['job'])), 'set': set_name, 'variant': variant, 'feature': nm,
                        'fgadr_trained': m['job'][3] == 'FGADR', 'beta_std': float(coef[j, mi]), 'lo': lo,
                        'hi': hi, 'ci_type': 'image', 'verdict': verdict(lo, hi)})
    # cells: (setting, backbone, head) x {FGADR-trained excluded (main), included (appendix)}
    cells = []
    groups = {}
    for mi, m in enumerate(models):
        s, bb, hd = m['job'][:3]
        if is_main_s1(m['job']):
            groups.setdefault((s, bb, hd, 'without FGADR-trained' if s == 'S1' else 'all models'), []).append(mi)
        if s == 'S1':
            groups.setdefault((s, bb, hd, 'with FGADR-trained'), []).append(mi)
    for (s, bb, hd, sub), idx in sorted(groups.items()):
        idx = np.array(idx)
        for j, nm in enumerate(names):
            v = bc[:, j, idx].mean(1)
            lo, hi = C.pct(v)
            cells.append(dict(set=set_name, variant=variant, setting=s, backbone=bb, head=hd, subset=sub,
                              n_models=len(idx), sources=';'.join(models[i]['job'][3] for i in idx), feature=nm,
                              beta_std=float(coef[j, idx].mean()), lo=lo, hi=hi, ci_type='image',
                              verdict=verdict(lo, hi)))
    return per, cells


def per_image_compare(per):
    p = os.path.join(C.per_image_lesion, 'task2', 'model_coefs.csv')
    ref = {}
    for r in C.read_csv(p):
        if r['version'] == 'gt0' and r['grade_control'] == 'consensus':
            src = r['source']
            ref[(r['backbone'], r['head'], src, r['feature'])] = float(r['beta_std'])
    out = []
    for r in per:
        k = (r['backbone'], r['head'], r['source'], r['feature'])
        if r['set'] == 'Retinal-Lesions' and k in ref:
            out.append(dict(setting=r['setting'], backbone=r['backbone'], head=r['head'], source=r['source'],
                            feature=r['feature'], beta_public_v1=r['beta_std'], beta_per_image=ref[k],
                            abs_diff=abs(r['beta_std'] - ref[k])))
    return out


def run(per_image, folder):
    per, cells, info = [], [], {}
    # Retinal-Lesions (main)
    rl = [m for m in model_scores(per_image, 'RLDR', rl_key) if m['job'][0] in ('S1', 'S2')]
    ids, y, X, names = rl_inputs(rl)
    for m in rl:   # consensus label must equal the GDRBench RLDR label of the same image
        ym = dict(zip(m['s'], m['y']))
        assert all(ym[i] == g for i, g in zip(ids, y)), m['job']
    Bi = np.random.default_rng(RL_SEED).integers(0, len(ids), (C.N_BOOT, len(ids)))
    a, b = analyse('Retinal-Lesions', ids, y, X, names, rl, LF.grade_dummies(y), Bi, 'gt0')
    per += a
    cells += b
    info['Retinal-Lesions'] = dict(n=len(ids), n_models=len(rl), n_features=len(names))
    # DDR (appendix): main = connected-component counts; sensitivity = box counts
    for variant, cnt_key in (('components', 'n'), ('boxes', 'boxes')):
        dm = model_scores(per_image, 'DDR', str)
        paths, y, X, names = ddr_inputs(cnt_key, dm)
        for m in dm:   # DDR official grade = GDRBench grade for all 754 (checked)
            ym = dict(zip(m['s'], m['y']))
            assert all(ym[p] == g for p, g in zip(paths, y)), m['job']
        D = np.column_stack([np.ones(len(y))] + [(y == c).astype(float) for c in (2, 3, 4)])
        Bi = np.random.default_rng(DDR_SEED).integers(0, len(paths), (C.N_BOOT, len(paths)))
        a, b = analyse('DDR', paths, y, X, names, dm, D, Bi, variant)
        per += a
        cells += b
        info[f'DDR_{variant}'] = dict(n=len(paths), n_models=len(dm), n_features=len(names),
                                      grades=[int((y == g).sum()) for g in range(1, 5)])
    ch = []
    base = {(c['setting'], c['backbone'], c['head'], c['subset'], c['feature']): c for c in cells
            if c['set'] == 'DDR' and c['variant'] == 'components'}
    for c in cells:
        if c['set'] == 'DDR' and c['variant'] == 'boxes':
            k = (c['setting'], c['backbone'], c['head'], c['subset'], c['feature'])
            if k in base and base[k]['verdict'] != c['verdict']:
                ch.append(dict(zip(('setting', 'backbone', 'head', 'subset', 'feature'), k),
                               components=base[k]['verdict'], boxes=c['verdict']))
    C.write_csv(os.path.join(folder, 'coefs_per_model.csv'), per)
    C.write_csv(os.path.join(folder, 'coefs_per_cell.csv'), cells)
    C.write_csv(os.path.join(folder, 'ddr_box_sensitivity_changes.csv'), ch or [dict(note='none')])
    if not G['synthetic']:
        cmp_ = per_image_compare(per)
        C.write_csv(os.path.join(folder, 'reproduce_per_image.csv'), cmp_)
        info['per_image_max_abs_diff'] = max((r['abs_diff'] for r in cmp_), default=None)
        info['per_image_n_compared'] = len(cmp_)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--out', default=C.OUT)
    a = ap.parse_args()
    C.check_prereg()
    if a.stage == 'synthetic':
        assert not a.out.startswith(C.SSD)
        G.update(out=a.out, synthetic=True)
    else:
        assert a.out == C.OUT
        C.check_inputs()
    folder = os.path.join(G['out'], 'task2')
    C.take_lock(folder, synthetic=G['synthetic'])
    t0 = C.now()
    info = run(os.path.join(G['out'], 'task1', 'per_image'), folder)
    json.dump(dict(start=t0, end=C.now(), prereg_sha256=C.PREREG_SHA, n_boot=C.N_BOOT, rl_seed=RL_SEED,
                   ddr_seed=DDR_SEED, script_sha256=C.sha(os.path.abspath(__file__)), **info),
              open(os.path.join(folder, 'manifest.json'), 'w'), indent=1)
    print('task2 done', info)


if __name__ == '__main__':
    main()
