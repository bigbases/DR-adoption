"""deploy_lesion task 5: DDR lesion data - processing rules / split file, lesion features (5-1), count check against
the detection boxes (5-2), reader-side ordinal analysis (5-3). CPU only, no model outputs used.

Inputs: official DDR (datasets_raw/DDR_raw/DDR-dataset), lesion_releases link tables (ddr/official_grading_vs_gdrbench.csv,
ddr/segmentation_links.csv, idrid/candidates_GG.csv, idrid/gdrbench_IDRID_view.csv), GDRBench DDR split files.
The cumulative-logit fits use the unchanged per_image_lesion ord_fit with its module constant K set to 4 in this process
(grades 1-4 recoded 0-3; per_image_lesion source file untouched).

Usage (once; lock task5/ran.json):
  E="env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
  $E python analysis/rq3_ddr_lesions.py run --procs 36
  $E python analysis/rq3_ddr_lesions.py synthetic --out <scratch>     # test only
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
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import chi2, spearmanr

import lib_deploy as C  # noqa: E402

import rq4_lesion_weights as LF  # noqa: E402  (unchanged)

Image.MAX_IMAGE_PIXELS = None
DDR = os.path.join(C.SSD, 'datasets_raw', 'DDR_raw', 'DDR-dataset')
lesion_releases = os.path.join(C.SSD, 'results', 'lesion_releases')
GDR = os.path.join(C.PROJ, 'datasets', 'GDRBench')
TYPES = ['MA', 'HE', 'EX', 'SE']
XML_NAME = {'ma': 'MA', 'he': 'HE', 'ex': 'EX', 'se': 'SE'}
MIN_PRESENT = 20
SEP_BETA = 15.0
BINS = [(0, 0, '0'), (1, 5, '1-5'), (6, 20, '6-20'), (21, 10 ** 9, '>=21')]
BOOT_SEED = [20260930, 16, 5]
EIGHT = np.ones((3, 3), int)
P = dict(ddr=DDR, official=os.path.join(lesion_releases, 'ddr', 'official_grading_vs_gdrbench.csv'),
         seglinks=os.path.join(lesion_releases, 'ddr', 'segmentation_links.csv'),
         gg=os.path.join(lesion_releases, 'idrid', 'candidates_GG.csv'), idrid_view=os.path.join(lesion_releases, 'idrid', 'gdrbench_IDRID_view.csv'),
         gdr_splits=os.path.join(GDR, 'splits'), out=C.OUT, synthetic=False)


def rd(p):
    return list(csv.DictReader(open(p)))


def isnan(v):
    return v is None or v == '' or v == 'nan'


# ================================================================ processing rules
def gdr_ddr_images():
    out = {}
    for part in ('train', 'crossval'):
        for l in open(os.path.join(P['gdr_splits'], f'DDR_{part}.txt')):
            if l.strip():
                p, y = l.split()
                out[p] = dict(gdr_split=part, gdr_grade=int(y))
    return out


def stage_prep(folder):
    gdr = gdr_ddr_images()
    off = rd(P['official'])
    offd = {r['o_name']: r for r in off}
    # graph official <-> GDRBench through content links
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        parent[find(a)] = find(b)

    linked = {}
    for r in off:
        if r['cls'] in ('identical', 'same_photo_altered') and not isnan(r['all_verified_gdr']):
            for g in r['all_verified_gdr'].split(';'):
                assert g in gdr, g
                union('O:' + r['o_name'], 'G:' + g)
                linked.setdefault(g, []).append(r['o_name'])
    comps = {}
    for node in list(parent):
        comps.setdefault(find(node), []).append(node)
    group_of, groups = {}, []
    for members in comps.values():
        gs = sorted(m[2:] for m in members if m.startswith('G:'))
        os_ = sorted(m[2:] for m in members if m.startswith('O:'))
        if len(gs) >= 2 or len(os_) >= 2:
            grades = {gdr[g]['gdr_grade'] for g in gs} | {int(offd[o]['o_grade']) for o in os_}
            splits = sorted({offd[o]['o_split'] for o in os_})
            gid = f'grp{len(groups) + 1:04d}'
            conflict = len(grades) > 1
            spans = ('test' in splits) and bool({'train', 'valid'} & set(splits))
            groups.append(dict(group=gid, n_gdr=len(gs), n_official=len(os_), grades=';'.join(map(str, sorted(grades))),
                               grade_conflict=conflict, official_splits=';'.join(splits), spans_cal_eval=spans,
                               gdr=';'.join(gs), official=';'.join(os_)))
            for g in gs:
                group_of[g] = groups[-1]
    rows = []
    for g, info in sorted(gdr.items()):
        name = os.path.basename(g)
        r = dict(gdr_path=g, gdr_split=info['gdr_split'], gdr_grade=info['gdr_grade'])
        o_same = offd.get(name)
        if g in linked:
            cat = 'content'
            os_ = linked[g]
        elif o_same is not None and o_same['cls'] == 'prep_error':
            cat, os_ = 'prep_error', [name]
        elif o_same is not None:
            cat, os_ = 'name_only', [name]
        else:
            cat, os_ = 'unlinked', []
        grp = group_of.get(g)
        o_splits = sorted({offd[o]['o_split'] for o in os_})
        o_grades = sorted({int(offd[o]['o_grade']) for o in os_})
        if grp is not None:
            ddr_split = 'eval' if grp['spans_cal_eval'] or grp['official_splits'] == 'test' else 'cal'
        elif o_splits:
            ddr_split = 'eval' if o_splits == ['test'] else 'cal' if 'test' not in o_splits else 'eval'
        else:
            ddr_split = ''
        excl = []
        if grp is not None and grp['grade_conflict']:
            excl.append('grade_conflict_group')
        if cat == 'prep_error':
            excl.append('prep_error')
        if cat == 'unlinked':
            excl.append('no_official_link')
        use = 'excluded' if excl else ('sensitivity_only' if cat == 'name_only' else 'main')
        r.update(category=cat, official=';'.join(os_), official_splits=';'.join(o_splits),
                 official_grades=';'.join(map(str, o_grades)),
                 pair_grade_differs=bool(o_grades and o_grades != [info['gdr_grade']]),
                 group=grp['group'] if grp else '', group_conflict=bool(grp and grp['grade_conflict']),
                 ddr_split=ddr_split if use != 'excluded' else '', use=use, exclusion=';'.join(excl))
        rows.append(r)
    sp = os.path.join(folder, 'ddr_split.csv')
    C.write_csv(sp, rows)
    C.write_csv(os.path.join(folder, 'ddr_groups.csv'), groups or [dict(group='')])
    C.write_csv(os.path.join(folder, 'ddr_excluded.csv'), [r for r in rows if r['use'] == 'excluded'] or [dict(gdr_path='')])
    # IDRiD: identical GDRBench pairs with different grades
    view = {r['gdr_path']: r for r in rd(P['idrid_view'])}
    pairs = set()
    for r in rd(P['gg']):
        if r['cls'] != 'identical':
            continue
        a, b = (r[k].split('/GDRBench/images/', 1)[1] if os.path.isabs(r[k]) else r[k]
                for k in ('query', 'ref'))
        if int(view[a]['gdr_grade']) != int(view[b]['gdr_grade']):
            pairs.add(tuple(sorted((a, b))))
    idr = []
    for a, b in sorted(pairs):
        for x, o in ((a, b), (b, a)):
            idr.append(dict(gdr_path=x, gdr_split=view[x]['gdr_split'], gdr_grade=view[x]['gdr_grade'], pair=o,
                            pair_grade=view[o]['gdr_grade'], exclude_all_analyses=True,
                            exclude_S3_eval=(view[x]['gdr_split'] == 'crossval' and view[o]['gdr_split'] == 'train')))
    C.write_csv(os.path.join(folder, 'idrid_exclusions.csv'), idr or [dict(gdr_path='')])
    cnt = lambda k, v: sum(r[k] == v for r in rows)  # noqa: E731
    summ = dict(n_gdr=len(rows), categories={c: cnt('category', c) for c in ('content', 'name_only', 'prep_error', 'unlinked')},
                use={u: cnt('use', u) for u in ('main', 'sensitivity_only', 'excluded')},
                ddr_split={s: sum(r['ddr_split'] == s for r in rows if r['use'] == 'main') for s in ('cal', 'eval')},
                ddr_split_sensitivity={s: sum(r['ddr_split'] == s for r in rows if r['use'] == 'sensitivity_only')
                                       for s in ('cal', 'eval')},
                n_groups=len(groups), n_conflict_groups=sum(g['grade_conflict'] for g in groups),
                n_gdr_in_conflict_groups=sum(r['group_conflict'] for r in rows),
                n_groups_spanning=sum(g['spans_cal_eval'] for g in groups),
                n_pair_grade_differs_not_in_group=sum(r['pair_grade_differs'] and not r['group'] for r in rows),
                split_file=sp, split_sha256=C.sha(sp), idrid_pairs=[list(p) for p in sorted(pairs)],
                idrid_exclusions=len(idr))
    json.dump(summ, open(os.path.join(folder, 'prep_summary.json'), 'w'), indent=1, ensure_ascii=False)
    return rows, summ


# ================================================================ 5-1 / 5-2 per image
def seg_paths(split, name):
    base = os.path.join(P['ddr'], 'lesion_segmentation', split)
    lab = 'segmentation label' if os.path.isdir(os.path.join(base, 'segmentation label')) else 'label'
    stem = os.path.splitext(name)[0]
    return os.path.join(base, 'image', name), {t: os.path.join(base, lab, t, stem + '.tif') for t in TYPES}


def xml_boxes(name):
    stem = os.path.splitext(name)[0]
    for sp in ('train', 'valid', 'test'):
        p = os.path.join(P['ddr'], 'lesion_detection', sp, stem + '.xml')
        if os.path.exists(p):
            root = ET.parse(p).getroot()
            size = (int(root.find('size/width').text), int(root.find('size/height').text))
            bx = {t: [] for t in TYPES}
            for o in root.iter('object'):
                t = XML_NAME[o.find('name').text.strip().lower()]
                b = o.find('bndbox')
                bx[t].append(tuple(int(float(b.find(k).text)) for k in ('xmin', 'ymin', 'xmax', 'ymax')))
            return p, size, bx
    return None, None, None


def fov_mask(img_path):
    g = np.asarray(Image.open(img_path).convert('L'))
    lab, n = ndimage.label(g > LF.FOV_THR, structure=EIGHT)
    big = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return ndimage.binary_fill_holes(big)


def image_task(args):
    split, name = args
    ip, mp = seg_paths(split, name)
    fov = fov_mask(ip)
    H, W = fov.shape
    nf = int(fov.sum())
    xp, size, bx = xml_boxes(name)
    row = dict(s_split=split, s_name=name, width=W, height=H, fov_px=nf, xml=xp or '',
               xml_size_matches=bool(size == (W, H)) if size else '')
    loc = dict(s_name=name)
    examples = []
    for t in TYPES:
        a = np.asarray(Image.open(mp[t]).convert('L')) if os.path.exists(mp[t]) else np.zeros((H, W), np.uint8)
        row[f'{t}_mask_file'] = int(os.path.exists(mp[t]))
        assert a.shape == (H, W), (name, t, a.shape)
        m = a > 0
        cc, n = ndimage.label(m, structure=EIGHT) if m.any() else (np.zeros((H, W), int), 0)
        row[f'{t}_pres'] = int(m.any())
        row[f'{t}_n'] = int(n)
        row[f'{t}_px'] = int(m.sum())
        row[f'{t}_permille'] = float(1000 * m.sum() / nf)
        row[f'{t}_ws_n'] = LF.ws_count(m)
        row[f'{t}_px_outside_fov'] = int((m & ~fov).sum())
        boxes = bx[t] if bx else []
        row[f'{t}_boxes'] = len(boxes)
        # location checks (box = inclusive pixel coordinates, clipped to the image)
        hits = np.zeros(n + 1, int)
        empty = 0
        for (x0, y0, x1, y1) in boxes:
            sl = cc[max(y0, 0):min(y1, H - 1) + 1, max(x0, 0):min(x1, W - 1) + 1]
            ids = np.unique(sl[sl > 0])
            if len(ids) == 0:
                empty += 1
                if len(examples) < 3:
                    examples.append(dict(s_name=name, type=t, check='box without mask pixel', box=f'{x0},{y0},{x1},{y1}'))
            hits[ids] += 1
        multi = int((hits[1:] >= 2).sum())
        nobox = int((hits[1:] == 0).sum()) if n else 0
        loc.update({f'{t}_boxes_without_mask': empty, f'{t}_cc_with_2plus_boxes': multi, f'{t}_cc_without_box': nobox})
        if multi and len(examples) < 6:
            k = int(np.argmax(hits[1:] >= 2)) + 1
            examples.append(dict(s_name=name, type=t, check='component overlapped by >=2 boxes', box=f'cc {k}: {hits[k]} boxes'))
        if nobox and len(examples) < 9:
            k = int(np.argmax(hits[1:] == 0)) + 1
            ys, xs = np.where(cc == k)
            examples.append(dict(s_name=name, type=t, check='component without box',
                                 box=f'cc {k}: x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}, {len(xs)} px'))
    return row, loc, examples


def _q(a, qs=(25, 50, 75)):
    a = np.asarray(a, float)
    return [float(np.percentile(a, q)) for q in qs] if len(a) else [np.nan] * len(qs)


def count_check(rows, loc, folder):
    out, bins = [], []
    for t in TYPES:
        bxs = np.array([r[f'{t}_boxes'] for r in rows])
        for cname in ('n', 'ws_n'):
            c = np.array([r[f'{t}_{cname}'] for r in rows])
            pos = bxs > 0
            rho_all = spearmanr(bxs, c)[0]
            rho_pos = spearmanr(bxs[pos], c[pos])[0] if pos.sum() > 2 else np.nan
            ratio = c[pos] / bxs[pos]
            q = _q(ratio)
            out.append(dict(type=t, count=('8-cc' if cname == 'n' else 'watershed'), n_images=len(rows),
                            n_box_pos=int(pos.sum()), n_count_pos=int((c > 0).sum()),
                            spearman_all=rho_all, spearman_box_pos=rho_pos,
                            ratio_count_per_box_q25=q[0], ratio_median=q[1], ratio_q75=q[2]))
            for lo, hi, lab in BINS:
                s = (bxs >= lo) & (bxs <= hi)
                d = c[s] - bxs[s]
                qd = _q(d)
                under = ((bxs[s] - c[s]) / bxs[s]) if lo > 0 else np.array([])
                bins.append(dict(type=t, count=('8-cc' if cname == 'n' else 'watershed'), box_bin=lab, n_images=int(s.sum()),
                                 diff_q25=qd[0], diff_median=qd[1], diff_q75=qd[2],
                                 undercount_median=float(np.median(under)) if len(under) else np.nan))
    C.write_csv(os.path.join(folder, 'count_check.csv'), out)
    C.write_csv(os.path.join(folder, 'count_check_bins.csv'), bins)
    ls = [dict(type=t, boxes=int(sum(r[f'{t}_boxes'] for r in rows)),
               boxes_without_mask=int(sum(l[f'{t}_boxes_without_mask'] for l in loc)),
               components=int(sum(r[f'{t}_n'] for r in rows)),
               cc_with_2plus_boxes=int(sum(l[f'{t}_cc_with_2plus_boxes'] for l in loc)),
               cc_without_box=int(sum(l[f'{t}_cc_without_box'] for l in loc)),
               images_with_box_without_mask=int(sum(l[f'{t}_boxes_without_mask'] > 0 for l in loc))) for t in TYPES]
    C.write_csv(os.path.join(folder, 'location_check.csv'), ls)


# ================================================================ 5-3 reader-side ordinal analysis
def design(rows, cnt_key):
    pres = {t: np.array([r[f'{t}_pres'] for r in rows], float) for t in TYPES}
    keep = [t for t in TYPES if pres[t].sum() >= MIN_PRESENT]
    cols = [(f'pres_{t}', pres[t]) for t in keep] + \
           [(f'cnt_{t}', np.log1p(np.array([r[f'{t}_{cnt_key}'] for r in rows], float))) for t in keep] + \
           [(f'area_{t}', np.log1p(np.array([r[f'{t}_permille'] for r in rows], float))) for t in keep]
    names = [c[0] for c in cols]
    X = np.column_stack([c[1] for c in cols])
    X = (X - X.mean(0)) / X.std(0)
    nk = len(keep)
    return keep, names, X, {1: names[:nk], 2: names[:2 * nk], 3: names}


def _boot(args):
    X, y, x0, idx = args
    out = []
    for ii in idx:
        r = LF.ord_fit(X[ii], y[ii], x0=x0)
        out.append((r['beta'], r['conv']))
    return out


def reader_analysis(rows, y, variant, pool, steps_out, coef_out):
    cnt_key = 'ws_n' if variant == 'a_watershed' else 'n'
    keep, names, X, steps = design(rows, cnt_key)
    n = len(rows)
    prev = None
    for st in (1, 2, 3):
        cols = [names.index(c) for c in steps[st]]
        f = LF.ord_fit(X[:, cols], y)
        row = dict(variant=variant, n=n, types=';'.join(keep), step=st, n_features=len(cols), loglik=f['ll'],
                   n_params=f['k'], aic=2 * f['k'] - 2 * f['ll'], converged=f['conv'], maxgrad=f['maxgrad'],
                   max_abs_beta=float(np.abs(f['beta']).max()))
        if prev:
            lr = 2 * (f['ll'] - prev['ll'])
            df = f['k'] - prev['k']
            p = float(chi2.sf(lr, df))
            daic = row['aic'] - (2 * prev['k'] - 2 * prev['ll'])
            row.update(lr=lr, df=df, p=p, delta_aic=daic,
                       adds_info=LF.verdict_step(p, daic) if f['conv'] and prev['conv'] else 'undetermined',
                       question='count beyond presence' if st == 2 else 'area beyond count')
        steps_out.append(row)
        prev = f
    f3 = f
    Bi = np.random.default_rng(BOOT_SEED).integers(0, n, size=(C.N_BOOT, n))
    parts = np.array_split(np.arange(C.N_BOOT), 64)
    res = pool.map(_boot, [(X, y, f3['x'], Bi[p]) for p in parts])
    bb = np.array([b for part in res for b, _ in part])
    bc = np.array([c for part in res for _, c in part])
    for j, nm in enumerate(names):
        lo, hi = C.pct(bb[bc, j])
        ok = f3['conv'] and abs(f3['beta'][j]) <= SEP_BETA
        coef_out.append(dict(variant=variant, feature=nm, beta_std=float(f3['beta'][j]), lo95=lo, hi95=hi,
                             boot_nonconverged=int((~bc).sum()),
                             contribution=('feature contributes' if not (lo <= 0 <= hi) else 'contribution unclear') if ok else 'not assessable',
                             direction='+' if lo > 0 else '-' if hi < 0 else '0'))


# ================================================================ run
def stage_run(procs):
    folder = os.path.join(P['out'], 'task5')
    C.take_lock(folder, synthetic=P['synthetic'])
    t0 = C.now()
    split_rows, summ = stage_prep(folder)
    by_gdr = {r['gdr_path']: r for r in split_rows}
    seg = rd(P['seglinks'])
    linked = [r for r in seg if r['off_cls'] in ('identical', 'same_photo_altered')]
    LF.K = 4   # grades 1-4 -> 0-3 (constant read at call time by the unchanged per_image_lesion functions)
    with Pool(procs) as pool:
        res = pool.map(image_task, [(r['s_split'], r['s_name']) for r in linked], chunksize=1)
        feats = [a for a, _, _ in res]
        loc = [b for _, b, _ in res]
        ex = [e for *_, es in res for e in es]
        for f, r in zip(feats, linked):
            g = r['gdr_path']
            info = by_gdr.get(g) if not isnan(g) else None
            f.update(off_split=r['off_split'], off_name=r['off_name'], off_grade=int(float(r['off_grade'])),
                     gdr_path=g if not isnan(g) else '', gdr_cls=r['gdr_cls'],
                     gdr_use=info['use'] if info else '', gdr_group_conflict=bool(info and info['group_conflict']),
                     gdr_category=info['category'] if info else '')
        C.write_csv(os.path.join(folder, 'features.csv'), feats)
        C.write_csv(os.path.join(folder, 'location_per_image.csv'), loc)
        C.write_csv(os.path.join(folder, 'location_examples.csv'), ex or [dict(s_name='')])
        dist = []
        for k in ('width', 'height', 'fov_px'):
            q = _q([f[k] for f in feats], (0, 25, 50, 75, 100))
            dist.append(dict(quantity=k, min=q[0], q25=q[1], median=q[2], q75=q[3], max=q[4]))
        for t in TYPES:
            for k in ('n', 'ws_n', 'permille', 'boxes'):
                q = _q([f[f'{t}_{k}'] for f in feats], (0, 25, 50, 75, 100))
                dist.append(dict(quantity=f'{t}_{k}', n_present=sum(f[f'{t}_pres'] for f in feats), min=q[0], q25=q[1],
                                 median=q[2], q75=q[3], max=q[4]))
        C.write_csv(os.path.join(folder, 'feature_distribution.csv'), dist)
        count_check(feats, loc, folder)
        # 5-3 sets
        main = [f for f in feats if f['gdr_cls'] in ('identical', 'same_photo_altered') and not f['gdr_group_conflict']
                and f['gdr_use'] == 'main']
        by_name = {os.path.basename(g): r for g, r in by_gdr.items()}
        name_only = []
        for f in feats:
            gi = by_name.get(f['s_name']) if f['gdr_path'] == '' else None
            if gi is not None and gi['category'] == 'name_only' and gi['use'] == 'sensitivity_only':
                f['gdr_name_only_path'] = gi['gdr_path']
                name_only.append(f)
        sets = [('main', main), ('a_watershed', main), ('b_with_name_only', main + [f for f in name_only if f not in main])]
        steps_out, coef_out, set_info = [], [], []
        for var, rows in sets:
            y = np.array([f['off_grade'] for f in rows]) - 1
            assert y.min() >= 0 and y.max() <= 3, 'grade outside 1-4'
            set_info.append(dict(variant=var, n=len(rows), n_name_only=sum('gdr_name_only_path' in f for f in rows), grades=';'.join(str(int((y == g).sum())) for g in range(4)),
                                 gdr_grade_differs=sum(by_gdr[f['gdr_path']]['gdr_grade'] != f['off_grade']
                                                       for f in rows if f['gdr_path'] in by_gdr)))
            reader_analysis(rows, y, var, pool, steps_out, coef_out)
    C.write_csv(os.path.join(folder, 'reader_sets.csv'), set_info)
    C.write_csv(os.path.join(folder, 'reader_steps.csv'), steps_out)
    C.write_csv(os.path.join(folder, 'reader_coefs.csv'), coef_out)
    # verdict changes vs main
    mainv = {r['feature']: r['contribution'] for r in coef_out if r['variant'] == 'main'}
    mains = {(r['step']): r.get('adds_info') for r in steps_out if r['variant'] == 'main'}
    chg = [dict(variant=r['variant'], item=r['feature'], main=mainv.get(r['feature'], ''), sensitivity=r['contribution'])
           for r in coef_out if r['variant'] != 'main' and mainv.get(r['feature']) != r['contribution']]
    chg += [dict(variant=r['variant'], item=f"step {r['step']}", main=mains.get(r['step']), sensitivity=r.get('adds_info'))
            for r in steps_out if r['variant'] != 'main' and r['step'] > 1 and mains.get(r['step']) != r.get('adds_info')]
    C.write_csv(os.path.join(folder, 'sensitivity_verdict_changes.csv'), chg or [dict(variant='none')])
    # side-by-side with Retinal-Lesions (per_image_lesion gt0) - table only
    if not P['synthetic']:
        per_image = [r for r in rd(os.path.join(C.per_image_lesion, 'task2', 'reader_coefs.csv')) if r['version'] == 'gt0']
        side = []
        for r in coef_out:
            if r['variant'] != 'main':
                continue
            t = r['feature'].split('_')[1]
            e15t = {'SE': 'CWS'}.get(t, t)
            fe = r['feature'].split('_')[0] + '_' + e15t
            row = dict(feature_ddr=r['feature'], ddr_beta=r['beta_std'], ddr_lo=r['lo95'], ddr_hi=r['hi95'],
                       ddr_verdict=r['contribution'], rl_feature=fe)
            for lab in ('consensus', 'eyepacs'):
                m = [x for x in per_image if x['label'] == lab and x['feature'] == fe]
                if m:
                    row.update({f'rl_{lab}_beta': m[0]['beta_std'], f'rl_{lab}_lo': m[0]['lo95'],
                                f'rl_{lab}_hi': m[0]['hi95'], f'rl_{lab}_contribution': m[0]['contribution']})
            side.append(row)
        C.write_csv(os.path.join(folder, 'side_by_side_retinal_lesions.csv'), side)
    json.dump(dict(start=t0, end=C.now(), prereg_sha256=C.PREREG_SHA, n_seg_linked=len(linked), n_seg_total=len(seg),
                   prep=summ, boot_seed=BOOT_SEED, n_boot=C.N_BOOT, per_image_K_override=4, inputs={k: v for k, v in P.items()}),
              open(os.path.join(folder, 'manifest.json'), 'w'), indent=1, ensure_ascii=False)
    print('task5 done', len(linked))


# ================================================================ synthetic test data
def make_synthetic(root):
    rng = np.random.default_rng(5)
    os.makedirs(root, exist_ok=True)
    ddr = os.path.join(root, 'DDR')
    names = [f'syn-{i:04d}.jpg' for i in range(160)]
    gsplit = os.path.join(root, 'splits')
    os.makedirs(gsplit, exist_ok=True)
    folders = ['nodr', 'mild_npdr', 'moderate_npdr', 'severe_npdr', 'pdr']
    offrows, seg, gdr_lines = [], [], {'train': [], 'crossval': []}
    grs = [int(rng.integers(1, 5)) if i < 120 else int(rng.integers(0, 5)) for i in range(len(names))]
    gps = [f'DDR/{folders[g]}/{nm}' for g, nm in zip(grs, names)]
    for i, nm in enumerate(names):
        g, gp = grs[i], gps[i]
        osp = ['train', 'valid', 'test'][i % 3]
        gdr_lines['train' if i % 2 else 'crossval'].append(f'{gp} {g}')
        cls = 'identical' if i % 25 else ('prep_error' if i % 50 else '')
        allv = gp if cls == 'identical' else ''
        if i in (10, 11):
            allv = f'{gps[10]};{gps[11]}'   # duplicate group
        offrows.append(dict(o_split=osp, o_name=nm, o_grade=g if i != 11 else (g % 4) + 1, gdr_path=gp if allv else '',
                            cls=cls, all_verified_gdr=allv))
        if i < 120:
            sp = ['train', 'valid', 'test'][i % 3]
            H, W = 300, 400
            yy, xx = np.mgrid[:H, :W]
            img = ((((yy - 150) / 140) ** 2 + ((xx - 200) / 180) ** 2) < 1) * 120 + rng.integers(0, 20, (H, W))
            d = os.path.join(ddr, 'lesion_segmentation', sp)
            os.makedirs(os.path.join(d, 'image'), exist_ok=True)
            Image.fromarray(img.astype(np.uint8)).convert('RGB').save(os.path.join(d, 'image', nm))
            xmlo = []
            for t in TYPES:
                m = np.zeros((H, W), np.uint8)
                for _ in range(int(rng.poisson(g * 2))):
                    cy, cx, r = rng.integers(40, 260), rng.integers(40, 360), rng.integers(2, 8)
                    m[cy - r:cy + r, cx - r:cx + r] = 255
                    xmlo.append((t.lower(), cx - r, cy - r, cx + r - 1, cy + r - 1))
                os.makedirs(os.path.join(d, 'label', t), exist_ok=True)
                Image.fromarray(m).save(os.path.join(d, 'label', t, nm[:-4] + '.tif'))
            xd = os.path.join(ddr, 'lesion_detection', sp)
            os.makedirs(xd, exist_ok=True)
            objs = ''.join(f'<object><name>{t}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax>'
                           f'<ymax>{e}</ymax></bndbox></object>' for t, a, b, c, e in xmlo)
            open(os.path.join(xd, nm[:-4] + '.xml'), 'w').write(
                f'<annotation><size><width>{W}</width><height>{H}</height></size>{objs}</annotation>')
            seg.append(dict(s_split=sp, s_name=nm, off_split=osp, off_name=nm, off_grade=offrows[-1]['o_grade'],
                            off_cls='identical', gdr_path=gp if allv else '', gdr_cls='identical' if allv else ''))
    for part, ls in gdr_lines.items():
        open(os.path.join(gsplit, f'DDR_{part}.txt'), 'w').write('\n'.join(ls) + '\n')
    C.write_csv(os.path.join(root, 'official.csv'), offrows)
    C.write_csv(os.path.join(root, 'seg.csv'), seg)
    C.write_csv(os.path.join(root, 'gg.csv'), [dict(query='IDRID/a/x1.jpg', ref='IDRID/b/x2.jpg', cls='identical'),
                                               dict(query='IDRID/a/x3.jpg', ref='IDRID/a/x4.jpg', cls='identical')])
    C.write_csv(os.path.join(root, 'view.csv'), [dict(gdr_path=f'IDRID/{f}/x{i}.jpg', gdr_split=s, gdr_grade=g) for f, i, s, g in
                                                 (('a', 1, 'train', 0), ('b', 2, 'crossval', 3), ('a', 3, 'train', 1),
                                                  ('a', 4, 'crossval', 1))])
    P.update(ddr=ddr, official=os.path.join(root, 'official.csv'), seglinks=os.path.join(root, 'seg.csv'),
             gg=os.path.join(root, 'gg.csv'), idrid_view=os.path.join(root, 'view.csv'), gdr_splits=gsplit,
             out=root, synthetic=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--out', default=C.OUT)
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    C.check_prereg()
    if a.stage == 'synthetic':
        assert not a.out.startswith(C.SSD)
        make_synthetic(a.out)
    else:
        assert a.out == C.OUT
    stage_run(a.procs)


if __name__ == '__main__':
    main()
