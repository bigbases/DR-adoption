"""ddr_split: DDR official test split vs the rest (spec@sens85 0.654 vs 0.807). Pre-registered:
results/ddr_split/README_prereg_frozen.md. CPU only, saved scores and image files read only.

  $E python analysis/robust_ddr_split.py run [--procs 8]
  $E python analysis/robust_ddr_split.py synthetic --out <scratch> [--nboot 200]  (random scores, 40 images)
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import csv
import glob
import json
import os
import re
import sys
import warnings
import zlib
from collections import Counter
from multiprocessing import Pool

import numpy as np
from PIL import Image

import lib_review as R  # noqa: E402

OUT = f'{R.A}/ddr_split'
PREREG_SHA = '4d5cc72b54e908ceeec0f141020d7a61389655d683254956bd4aac0e3862de6d'
AMEND1_SHA = '8a03ccb5e09cefbfb9772fab78accc8cf6251790755018b8deb78f44e42b8a94'
DS = PROJ_ROOT + '/datasets'
RAW = f'{DS}/_downloads/DDR_raw/DDR-dataset/DR_grading'
PRE = f'{DS}/GDRBench/images'
SPLIT_CSV = f'{R.A}/deploy_lesion/task5/ddr_split.csv'
SIDES = ['train', 'valid', 'test', 'several splits', 'eval', 'rest (cal)', 'all']
G = dict(B=2000, synthetic=False)


# ------------------------------------------------------------------ statistics
def spec85_f(score, pos, W):
    """step1_diagnosis spec@sens85 with real-valued weights W (R, n)."""
    W = np.asarray(W, np.float64)
    ps = score[pos]
    o = np.argsort(-ps, kind='mergesort')
    cw = np.cumsum(W[:, pos][:, o], 1)
    tot = cw[:, -1]
    k = (cw >= 0.85 * tot[:, None] - 1e-9).argmax(1)
    t = ps[o][k]
    ns = score[~pos]
    o2 = np.argsort(ns, kind='mergesort')
    cn = np.cumsum(W[:, ~pos][:, o2], 1)
    totn = cn[:, -1]
    idx = np.searchsorted(ns[o2], t, side='left')
    below = np.where(idx > 0, cn[np.arange(W.shape[0]), np.maximum(idx - 1, 0)], 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where((tot > 0) & (totn > 0), below / totn, np.nan)


def thr85(score, pos, W):
    """(R,) referral threshold reaching sensitivity 0.85 on the weighted positives (step1_diagnosis rule)."""
    W = np.asarray(W, np.int64)
    ps = score[pos]
    o = np.argsort(-ps, kind='mergesort')
    cw = np.cumsum(W[:, pos][:, o], 1)
    k = (cw * 100 >= 85 * cw[:, -1:]).argmax(1)
    return ps[o][k]


def spec_at(score, neg, W, t):
    Wf = np.asarray(W, np.float64)[:, neg]
    with np.errstate(invalid='ignore', divide='ignore'):
        return (Wf * (score[neg][None, :] < t[:, None])).sum(1) / Wf.sum(1)


def sensspec(refer, pos, W):
    Wf = np.asarray(W, np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (Wf @ (refer & pos)) / (Wf @ pos), (Wf @ (~refer & ~pos)) / (Wf @ ~pos)


def wmean(v, W):
    Wf = np.asarray(W, np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (Wf @ v) / Wf.sum(1)


# ------------------------------------------------------------------ data
def split_table(images):
    rows = {r['gdr_path']: r for r in csv.DictReader(open(SPLIT_CSV))}
    tab = [rows[str(p)] for p in images]
    assert all(r['use'] == 'main' for r in tab)
    off = np.array([r['official_splits'] for r in tab])
    side = np.array([r['ddr_split'] for r in tab])
    masks = {'train': off == 'train', 'valid': off == 'valid', 'test': off == 'test',
             'several splits': np.char.find(off.astype(str), ';') >= 0,
             'eval': side == 'eval', 'rest (cal)': side == 'cal', 'all': np.ones(len(tab), bool)}
    return tab, masks


def fmt_of(name):
    if re.fullmatch(r'\d{3}-\d{4}-\d{3}\.jpg', name):
        return 'NNN-NNNN-NNN'
    if re.fullmatch(r'\d{17}\.jpg', name):
        return '17-digit number'
    return 'other'


_RAWIDX = {}


def raw_index():
    if not _RAWIDX:
        for p in glob.glob(f'{RAW}/*/*.jpg'):
            _RAWIDX.setdefault(os.path.basename(p), []).append(p)
    return _RAWIDX


def attr_one(args):
    gdr, official = args
    name = official.split(';')[0]
    rp = raw_index()[name][0]
    im = Image.open(rp)
    w, h = im.size
    ex = im.getexif()
    clean = lambda v: ''.join(ch for ch in str(v) if ch.isprintable()).strip()  # noqa: E731
    year = clean(ex.get(306, ''))[:4]
    a = np.asarray(Image.open(os.path.join(PRE, gdr)).convert('RGB'), np.float64)
    fov = a.mean(2) > 10
    lum = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])[fov]
    return dict(gdr_path=gdr, raw_dir=os.path.basename(os.path.dirname(rp)), width=w, height=h,
                resolution=f'{w}x{h}', file_bytes=os.path.getsize(rp), exif=len(ex) > 0,
                camera=f"{clean(ex.get(271, ''))} {clean(ex.get(272, ''))}".strip() if len(ex) else '',
                exif_year=year, fov_ratio=float(fov.mean()), brightness=float(lum.mean()) if lum.size else np.nan,
                name_format=fmt_of(name))


# ------------------------------------------------------------------ performance
def cell_weights(masks, y, fmt):
    """(format x grade) standardisation weights for the eval side (amendment 1)."""
    mc, me = masks['rest (cal)'], masks['eval']
    w = np.zeros(len(y))
    for f in set(fmt):
        for g in range(5):
            c = (fmt == f) & (y == g)
            pe, pc = (c & me).sum() / me.sum(), (c & mc).sum() / mc.sum()
            if pe > 0:
                w[c & me] = pc / pe
    return w


def perf_cell(cell, masks, y, W, fmt):
    """-> {model src: dict(metric key -> (B+1,))} for the 6 lodo models of a cell."""
    pos = y >= 2
    gp_cal = np.bincount(y[masks['rest (cal)']], minlength=5) / masks['rest (cal)'].sum()
    gp_ev = np.bincount(y[masks['eval']], minlength=5) / masks['eval'].sum()
    sw = np.where(masks['eval'], (gp_cal / np.where(gp_ev > 0, gp_ev, np.nan))[y], 0.0)
    out = {}
    for site, src, path in R.public_jobs(cell):
        if site != 'DDR':
            continue
        d = R.load_public(path)
        assert np.array_equal(d['y'], y)
        E, refer = d['E'], d['refer0']
        if G['synthetic']:
            rng = np.random.default_rng(zlib.crc32(path.encode()))
            E = np.clip(y + rng.normal(0, 1, len(y)), 0, 4)
            refer = E >= 1.5
        res = {}
        for sd, m in masks.items():
            res[('spec85', sd)] = R.DIAG.spec85(E[m], pos[m], W[:, m])
            res[('locked_sens', sd)], res[('locked_spec', sd)] = sensspec(refer[m], pos[m], W[:, m])
            for g in range(5):
                mg = m & (y == g)
                res[('mean_E_grade', sd, g)] = wmean(E[mg], W[:, mg]) if mg.any() else np.full(W.shape[0], np.nan)
        me = masks['eval']
        res[('spec85_std', 'eval, grade-standardised')] = spec85_f(E[me], pos[me], W[:, me] * sw[me][None, :])
        fw = cell_weights(masks, y, fmt)
        res[('spec85_fstd', 'eval, format- and grade-standardised')] = spec85_f(E[me], pos[me], W[:, me] * fw[me][None, :])
        res[('d_spec85', 'eval - rest')] = res[('spec85', 'eval')] - res[('spec85', 'rest (cal)')]
        res[('d_spec85_std', 'standardised eval - rest')] = res[('spec85_std', 'eval, grade-standardised')] - \
            res[('spec85', 'rest (cal)')]
        res[('d_spec85_fstd', 'format- and grade-standardised eval - rest')] = res[('spec85_fstd', 'eval, format- and grade-standardised')] - \
            res[('spec85', 'rest (cal)')]
        for g in range(5):
            res[('d_mean_E_grade', 'eval - rest', g)] = res[('mean_E_grade', 'eval', g)] - \
                res[('mean_E_grade', 'rest (cal)', g)]
        out[src] = (res, E)
    return out


def d_verdict(lo, hi, a='eval side higher', b='eval side lower', c='difference unclear'):
    return a if lo > 0 else (b if hi < 0 else c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic', 'resume_attr'])
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--nboot', type=int, default=2000)
    a = ap.parse_args()
    R.check_env()
    R.prereg_ok(OUT, PREREG_SHA)
    assert R.NMC.sha(os.path.join(OUT, 'README_prereg_amend1.md')) == AMEND1_SHA
    if a.stage == 'synthetic':
        assert not a.out.startswith(R.A)
        G.update(synthetic=True, B=a.nboot)
    elif a.stage == 'resume_attr':                              # crash in attribute CSV writing (2026-10-22)
        assert a.out == OUT and os.path.exists(os.path.join(OUT, 'ran.json'))
    else:
        assert a.out == OUT and a.nboot == 2000
        lock = os.path.join(OUT, 'ran.json')
        assert not os.path.exists(lock)
        json.dump(dict(start=R.NMC.now(), prereg_sha256=PREREG_SHA), open(lock, 'w'))
    os.makedirs(a.out, exist_ok=True)
    t0 = R.NMC.now()
    z0 = R.load_public(R.public_jobs('main')[1][2])
    meta, y = z0['meta'], z0['y']
    images = z0['z']['images']
    tab, masks = split_table(images)
    W = R.PUB.img_weights(meta)[:G['B'] + 1]
    if a.stage != 'resume_attr':
        perf_part(a, tab, masks, y, W)
    attr_part(a, tab, masks, t0)


def perf_part(a, tab, masks, y, W):
    # counts and grade distribution
    crow = []
    for sd, m in masks.items():
        bc = np.bincount(y[m], minlength=5)
        crow.append(dict(side=sd, n_images=int(m.sum()), **{f'grade{g}': int(bc[g]) for g in range(5)},
                         **{f'grade{g}_pct': float(bc[g] / m.sum()) for g in range(5)}, refer_pos_pct=float((y[m] >= 2).mean())))
    R.NMC.write_csv(os.path.join(a.out, 'split_counts.csv'), crow)
    # performance
    prow, grow = [], []
    fmt = np.array([fmt_of(r['official'].split(';')[0]) for r in tab])
    fprow, fgrow = [], []
    for f in sorted(set(fmt)):
        for sd in SIDES:
            bc = np.bincount(y[masks[sd] & (fmt == f)], minlength=5)
            fgrow.append(dict(name_format=f, side=sd, n_images=int(bc.sum()), **{f'grade{g}': int(bc[g]) for g in range(5)}))
    R.NMC.write_csv(os.path.join(a.out, 'format_grade_counts.csv'), fgrow)
    for cell in R.CELLS:
        pc = perf_cell(cell, masks, y, W, fmt)
        keys = list(next(iter(pc.values()))[0].keys())
        for key in keys:
            mean = np.nanmean(np.stack([r[0][key] for r in pc.values()]), 0)
            items = [('mean of 6', mean)] + ([(src, r[0][key]) for src, r in pc.items()] if cell == 'main' else [])
            for who, v in items:
                lo, hi = R.ci(v[1:])
                rec = dict(cell=cell, model=who, metric=key[0], side=key[1], grade=key[2] if len(key) > 2 else '',
                           estimate=float(v[0]), lo=lo, hi=hi, verdict='')
                if key[0] in ('d_spec85', 'd_spec85_std', 'd_spec85_fstd'):
                    rec['verdict'] = d_verdict(lo, hi)
                if key[0] == 'd_mean_E_grade':
                    rec['verdict'] = d_verdict(lo, hi, 'scores differ within grade (eval higher)',
                                               'scores differ within grade (eval lower)', 'difference unclear')
                (grow if 'grade' in key[0] else prow).append(rec)
        if cell == 'main':                                      # filename format x side (descriptive)
            pos = y >= 2
            for f in sorted(set(fmt)):
                for sd in ('eval', 'rest (cal)'):
                    m = masks[sd] & (fmt == f)
                    v = np.nanmean(np.stack([R.DIAG.spec85(r[1][m], pos[m], W[:, m]) for r in pc.values()]), 0)
                    lo, hi = R.ci(v[1:])
                    ms = masks[sd]
                    v2 = np.nanmean(np.stack([spec_at(r[1], m & ~pos, W, thr85(r[1][ms], pos[ms], W[:, ms]))
                                              for r in pc.values()]), 0)
                    lo2, hi2 = R.ci(v2[1:])
                    fprow.append(dict(name_format=f, side=sd, n_images=int(m.sum()), n_pos=int(pos[m].sum()),
                                      n_neg=int((~pos[m]).sum()), spec85_6mean=float(v[0]), lo=lo, hi=hi,
                                      spec_at_side_thr85_6mean=float(v2[0]), lo_side_thr=lo2, hi_side_thr=hi2))
    # within-side verdict on grade standardisation (main 6-mean)
    for cell in R.CELLS:
        r0 = next(r for r in prow if r['cell'] == cell and r['model'] == 'mean of 6' and r['metric'] == 'd_spec85')
        for met, nm in (('d_spec85_std', 'grade composition'), ('d_spec85_fstd', 'format and grade composition')):
            r1 = next(r for r in prow if r['cell'] == cell and r['model'] == 'mean of 6' and r['metric'] == met)
            if r0['verdict'] == 'difference unclear':
                v = 'not applicable'
            else:
                v = f'{nm}: explained' if r1['lo'] <= 0 <= r1['hi'] else f'{nm}: not explained'
            r1['verdict'] = f"{r1['verdict']}; {v}"
    R.NMC.write_csv(os.path.join(a.out, 'split_perf.csv'), prow)
    R.NMC.write_csv(os.path.join(a.out, 'within_grade.csv'), grow)
    R.NMC.write_csv(os.path.join(a.out, 'format_perf.csv'), fprow)


def attr_part(a, tab, masks, t0):
    # attributes
    jobs = [(r['gdr_path'], r['official']) for r in tab]
    if G['synthetic']:
        jobs = jobs[:20] + jobs[-20:]
    with Pool(a.procs) as pool:
        attrs = pool.map(attr_one, jobs, chunksize=50)
    R.NMC.write_csv(os.path.join(a.out, 'attributes.csv'), attrs)
    arow = []
    A = {k: np.array([x[k] for x in attrs]) for k in attrs[0]}
    sub = {sd: m[:len(attrs)] if not G['synthetic'] else np.r_[m[:20], m[-20:]] for sd, m in masks.items()}
    for sd, m in sub.items():
        if not m.any():
            continue
        for k in ('width', 'height', 'file_bytes', 'fov_ratio', 'brightness'):
            v = A[k][m].astype(float)
            arow.append(dict(side=sd, attribute=k, kind='continuous', value='', n=int(m.sum()),
                             median=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                             mean=float(v.mean()), sd=float(v.std(ddof=1)) if m.sum() > 1 else np.nan, share=''))
        for k, top in (('resolution', 5), ('name_format', 5), ('exif', 5), ('camera', 8), ('exif_year', 8), ('raw_dir', 5)):
            c = Counter(A[k][m].tolist())
            for val, n in c.most_common(top):
                arow.append(dict(side=sd, attribute=k, kind='categorical', value=str(val), n=int(n), median='', q1='', q3='',
                                 mean='', sd='', share=float(n / m.sum())))
    me, mc = sub['eval'], sub['rest (cal)']
    if me.any() and mc.any():
        for k in ('width', 'height', 'file_bytes', 'fov_ratio', 'brightness'):
            ve, vc = A[k][me].astype(float), A[k][mc].astype(float)
            smd = (ve.mean() - vc.mean()) / np.sqrt((ve.var(ddof=1) + vc.var(ddof=1)) / 2)
            arow.append(dict(side='eval - rest', attribute=k, kind='SMD', value='', n='', median='', q1='', q3='',
                             mean=float(smd), sd='', share=''))
    R.NMC.write_csv(os.path.join(a.out, 'attr_summary.csv'), arow)
    # source metadata check of the public list files
    meta_check = {}
    for f in ('train.txt', 'valid.txt', 'test.txt'):
        line = open(os.path.join(RAW, f)).readline().split()
        meta_check[f] = dict(n_columns=len(line), first_line_fields=['file name', 'grade'][:len(line)])
    json.dump(dict(start=t0, end=R.NMC.now(), prereg_sha256=PREREG_SHA, B=G['B'], synthetic=G['synthetic'],
                   script_sha256=R.NMC.sha(os.path.abspath(__file__)), list_files=meta_check,
                   n_attr_images=len(attrs)),
              open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1, ensure_ascii=False)
    print('done attributes', len(attrs), len(arow))


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        main()
