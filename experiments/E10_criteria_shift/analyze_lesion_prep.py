"""Retinal-Lesions lesion masks: data check, contamination check, per-image lesion
features and descriptive statistics. Descriptive only: no verdicts, no tests.
No training, no GPU.

1. Contamination: for every run in registry/runs.csv, read the source domains
   from its training log (DGDR `log.txt`: Namespace `source_domains=[...]`;
   single-source `train.log`: `source=X`). Check that no run trained on the
   EYEPACS or RETLESION splits (both contain the 1,593 Retinal-Lesions images),
   that the split files actually read contain only paths of the logged domains,
   and that the logged train/val counts equal the split line counts.
2. Per-image features (1,593 rows): for 8 lesion types, presence, 8-connected
   component count, total area, largest component area, area / FOV area;
   retinal-haemorrhage component counts per image quadrant around the FOV centroid.
   Foreground = mask value > 0. Files use 255 or 127 for lesion pixels (never
   both); which one is kept per file in `{lesion}_value`.
3. Descriptive tables: label set x grade; consensus-0 images with lesions;
   images with no mask folder; (EyePACS, consensus) disagreement pairs.

Usage:
  python experiments/E10_criteria_shift/analyze_lesion_prep.py
"""
import os as _os  # release: path settings (see README, Paths)
PROJ_ROOT = _os.environ.get('DR_PROJ', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
import csv
import datetime
import hashlib
import json
import os
import re
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
SSD = DR_OUT
OUT = os.path.join(SSD, 'analyses', 'E10_criteria_shift', 'lesion_prep')
RL = os.path.join(PROJ, 'datasets/_downloads/retinal_lesions_raw/retinal-lesions-v20191227/'
                        'retinal-lesions-v20191227')
GDR = os.path.join(PROJ, 'datasets', 'GDRBench')
LESIONS = ['microaneurysm', 'retinal_hemorrhage', 'hard_exudate', 'cotton_wool_spots',
           'neovascularization', 'fibrous_proliferation', 'preretinal_hemorrhage',
           'vitreous_hemorrhage']
SHORT = {'microaneurysm': 'MA', 'retinal_hemorrhage': 'HE', 'hard_exudate': 'EX',
         'cotton_wool_spots': 'CWS', 'neovascularization': 'NV', 'fibrous_proliferation': 'FP',
         'preretinal_hemorrhage': 'PRH', 'vitreous_hemorrhage': 'VH'}
QUAD_LESION = 'retinal_hemorrhage'
SIZE = 896
EIGHT = np.ones((3, 3), int)  # 8-connectivity
DOMAINS = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
SAME_IMAGE_SPLITS = ['EYEPACS', 'RETLESION', 'RETLESION_noisy']


# ---------------------------------------------------------------- 1. contamination
def split_lines(root, dom, part):
    p = os.path.join(root, 'splits', f'{dom}_{part}.txt')
    if not os.path.exists(p):
        return None
    return [l.split()[0] for l in open(p) if l.strip()]


def check_run(r):
    d = os.path.join(SSD, 'runs', r['run_id'])
    logf = 'log.txt' if os.path.exists(os.path.join(d, 'log.txt')) else 'train.log'
    t = open(os.path.join(d, logf), errors='ignore').read(30000)
    m = re.search(r"source_domains=\[([^\]]*)\]", t)
    if m:
        kind = 'DGDR Namespace'
        srcs = re.findall(r"'(\w+)'", m.group(1))
        root = re.search(r"root='([^']*)'", t).group(1)
        c = re.search(r"We have (\d+) images in train set, (\d+) images in val set", t)
    else:
        kind = 'single-source train.log'
        srcs = [re.search(r"source=(\w+)", t).group(1)]
        root = GDR  # DATA_ROOT in train_{ce,coral}_single_source.py
        c = re.search(r"Train samples: (\d+), Val samples: (\d+)", t)
    n_tr_log, n_va_log = (int(c.group(1)), int(c.group(2))) if c else (None, None)
    root_ok = os.path.isdir(root)
    tr = [split_lines(root, s, 'train') for s in srcs] if root_ok else []
    va = [split_lines(root, s, 'crossval') for s in srcs] if root_ok else []
    lines = [p for L in tr + va if L for p in L]
    prefixes = sorted({p.split('/')[0] for p in lines})
    n_tr = sum(len(L) for L in tr if L) if root_ok else None
    n_va = sum(len(L) for L in va if L) if root_ok else None
    return dict(
        run_id=r['run_id'], experiment=r['experiment'], algo=r['algo'], head=r['head'],
        backbone=r['backbone'], setting=r['setting'], log=logf, log_kind=kind,
        sources_log='+'.join(srcs), sources_registry=r['sources'],
        sources_match_registry='+'.join(sorted(srcs)) == '+'.join(sorted(r['sources'].split('+'))),
        data_root=root, root_exists=root_ok, split_path_prefixes='+'.join(prefixes),
        uses_EYEPACS='EYEPACS' in srcs or 'EYEPACS' in prefixes,
        uses_RETLESION=any(s.startswith('RETLESION') for s in srcs) or 'RETLESION' in prefixes,
        uses_DDR='DDR' in srcs or 'DDR' in prefixes,
        RLDR_in_sources='RLDR' in srcs,
        n_train_log=n_tr_log, n_train_split=n_tr, n_val_log=n_va_log, n_val_split=n_va,
        counts_match=(n_tr_log == n_tr and n_va_log == n_va) if n_tr_log is not None else '')


def focus_group(r):
    if r['experiment'] == 'E06_single_source_ordinal':
        return f"single-source {r['head'].upper()} ({r['backbone']})"
    if r['algo'] == 'GDRNet' and r['head'] == 'ce' and r['setting'] == 'all6':
        return 'GDRNet all6'
    if r['algo'] == 'GDRNet' and r['head'] == 'ce' and r['setting'].startswith('lodo-'):
        return f"GDRNet LODO ({r['experiment']}, {r['run_id'][:8]})"
    return ''


# ---------------------------------------------------------------- 2. features
def load_labels():
    g = {r['image id']: (int(r['kaggle label']), int(r['our label']))
         for r in csv.DictReader(open(os.path.join(RL, 'dr_grades.csv')))}
    cls = {}
    for c in os.listdir(os.path.join(GDR, 'images', 'RLDR')):
        for f in os.listdir(os.path.join(GDR, 'images', 'RLDR', c)):
            cls[os.path.splitext(f)[0]] = os.path.join('RLDR', c, f)
    split = {}
    for part in ('train', 'crossval'):
        for l in open(os.path.join(GDR, 'splits', f'RLDR_{part}.txt')):
            p, y = l.split()
            split[os.path.splitext(os.path.basename(p))[0]] = (part, int(y))
    ep = {}
    for part in ('train', 'crossval'):
        for l in open(os.path.join(GDR, 'splits', f'EYEPACS_{part}.txt')):
            p = l.split()
            if len(p) == 2:
                ep[os.path.splitext(os.path.basename(p[0]))[0]] = (part, int(p[1]))
    return g, cls, split, ep


def features(args):
    iid, relpath = args
    row = {'image_id': iid}
    # FOV: GDRBench mask (512x512 JPEG) -> threshold >127 -> nearest resize to 896x896
    fm = Image.open(os.path.join(GDR, 'masks', relpath)).convert('L')
    fov512 = np.asarray(fm) > 127
    fov = np.asarray(Image.fromarray(fov512.astype(np.uint8) * 255).resize((SIZE, SIZE), Image.NEAREST)) > 127
    row['fov_area'] = int(fov.sum())
    cy, cx = ndimage.center_of_mass(fov)
    row['fov_cx'], row['fov_cy'] = float(cx), float(cy)
    # alignment QA: 896 original (downsized) vs GDRBench 512 image
    o = np.asarray(Image.open(os.path.join(RL, 'images_896x896', iid + '.jpg')).convert('L')
                   .resize((512, 512), Image.BILINEAR), float)
    g = np.asarray(Image.open(os.path.join(GDR, 'images', relpath)).convert('L'), float)
    row['qa_img_corr'] = float(np.corrcoef(o.ravel(), g.ravel())[0, 1])
    row['qa_fov_vs_intensity_agree'] = float((fov512 == (o > 15)).mean())

    segdir = os.path.join(RL, 'lesion_segs_896x896', iid)
    row['has_seg_folder'] = os.path.isdir(segdir)
    extra = sorted(set(os.listdir(segdir)) - {l + '.png' for l in LESIONS}) if row['has_seg_folder'] else []
    row['qa_unknown_files'] = '+'.join(extra)
    nonbin, outside = 0, 0
    union = np.zeros((SIZE, SIZE), bool)
    for les in LESIONS:
        s = SHORT[les]
        p = os.path.join(segdir, les + '.png')
        if os.path.exists(p):
            a = np.asarray(Image.open(p).convert('L'))
            assert a.shape == (SIZE, SIZE), (iid, les, a.shape)
            vals = set(np.unique(a).tolist()) - {0}
            assert vals <= {127, 255}, (iid, les, vals)
            # Lesion pixels are drawn with 255 in most files and with 127 in others
            # (never both in one file, undocumented). Foreground = any non-zero value.
            nonbin += int((a == 127).sum())
            m = a > 0
            val = '+'.join(str(v) for v in sorted(vals)) or 'empty'
        else:
            m, val = None, ''
        if m is None or not m.any():
            row.update({f'{s}_present': 0, f'{s}_n': 0, f'{s}_area': 0, f'{s}_maxarea': 0,
                        f'{s}_area_fovfrac': 0.0, f'{s}_file': int(m is not None), f'{s}_value': val})
            if les == QUAD_LESION:
                row.update({f'HE_n_{q}': 0 for q in ('UL', 'UR', 'LL', 'LR')})
            continue
        lab, n = ndimage.label(m, structure=EIGHT)
        sizes = np.bincount(lab.ravel())[1:]
        row.update({f'{s}_present': 1, f'{s}_n': int(n), f'{s}_area': int(m.sum()),
                    f'{s}_maxarea': int(sizes.max()), f'{s}_area_fovfrac': float(m.sum() / fov.sum()),
                    f'{s}_file': 1, f'{s}_value': val})
        union |= m
        outside += int((m & ~fov).sum())
        if les == QUAD_LESION:
            cents = ndimage.center_of_mass(m, lab, range(1, n + 1))
            q = Counter(('U' if y < cy else 'L') + ('L' if x < cx else 'R') for y, x in cents)
            row.update({f'HE_n_{k}': int(q[k]) for k in ('UL', 'UR', 'LL', 'LR')})
    row['any_present'] = int(any(row[f'{SHORT[l]}_present'] for l in LESIONS))
    row['n_types'] = int(sum(row[f'{SHORT[l]}_present'] for l in LESIONS))
    row['combo'] = '+'.join(SHORT[l] for l in LESIONS if row[f'{SHORT[l]}_present']) or 'none'
    row['total_n'] = int(sum(row[f'{SHORT[l]}_n'] for l in LESIONS))
    row['union_area'] = int(union.sum())
    row['union_area_fovfrac'] = float(union.sum() / fov.sum())
    row['px127_total'] = nonbin
    row['any_value127'] = int(any(row[f'{SHORT[l]}_value'] == '127' for l in LESIONS))
    row['any_value255'] = int(any(row[f'{SHORT[l]}_value'] == '255' for l in LESIONS))
    row['qa_lesion_px_outside_fov'] = outside
    return row


# ---------------------------------------------------------------- 3. descriptive
def q3(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return '', '', ''
    return tuple(float(x) for x in np.percentile(v, [25, 50, 75]))


MEASURES = [(f'{SHORT[l]}_{m}') for l in LESIONS for m in ('n', 'area', 'area_fovfrac')] + \
           ['total_n', 'union_area', 'union_area_fovfrac']


def describe(rows, keys):
    """presence rate per lesion + median/IQR of each measure (all images, and present-only)."""
    out = dict(keys, n=len(rows))
    for l in LESIONS + ['any']:
        s = SHORT.get(l, 'any')
        out[f'{s}_present_n'] = int(sum(r[f'{s}_present'] for r in rows))
        out[f'{s}_present_rate'] = out[f'{s}_present_n'] / len(rows) if rows else ''
    return out


def measure_rows(rows, keys):
    res = []
    for m in MEASURES:
        les = m.split('_')[0]
        pres = f'{les}_present' if les in SHORT.values() else 'any_present'
        allv = [r[m] for r in rows]
        posv = [r[m] for r in rows if r[pres]]
        a, b = q3(allv), q3(posv)
        res.append(dict(keys, measure=m, n=len(allv), q1_all=a[0], median_all=a[1], q3_all=a[2],
                        n_present=len(posv), q1_present=b[0], median_present=b[1], q3_present=b[2],
                        min_present=min(posv) if posv else '', max_present=max(posv) if posv else ''))
    return res


def write_csv(name, rows):
    cols = []
    for r in rows:
        for c in r:
            if c not in cols:
                cols.append(c)
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    t0 = datetime.datetime.now().astimezone()
    os.makedirs(OUT, exist_ok=True)

    # ---- 1. contamination
    runs = list(csv.DictReader(open(os.path.join(PROJ, 'registry', 'runs.csv'))))
    cont = [dict(check_run(r), focus_group=focus_group(r)) for r in runs]
    write_csv('contamination_runs.csv', cont)
    groups = {}
    for c in cont:
        k = c['focus_group'] or '(other runs)'
        g = groups.setdefault(k, Counter())
        g['n'] += 1
        for f in ('uses_EYEPACS', 'uses_RETLESION', 'uses_DDR', 'RLDR_in_sources'):
            g[f] += bool(c[f])
        g['counts_match'] += c['counts_match'] is True
        g['counts_checked'] += c['counts_match'] != ''
        g['root_missing'] += not c['root_exists']
        g['sources_mismatch_registry'] += not c['sources_match_registry']
    cont_sum = [dict(group=k, **v) for k, v in sorted(groups.items())]
    cont_sum.append(dict(group='ALL', **{f: sum(g[f] for g in groups.values())
                                          for f in cont_sum[0] if f != 'group'}))
    write_csv('contamination_summary.csv', cont_sum)

    # ---- 2. features
    grades, cls, split, ep = load_labels()
    assert set(grades) == set(cls), 'GDRBench RLDR ids != dr_grades.csv ids'
    ids = sorted(grades)
    with Pool(24) as pool:
        feats = pool.map(features, [(i, cls[i]) for i in ids], chunksize=8)
    rows = []
    for f in feats:
        i = f['image_id']
        e, c = grades[i]
        base = dict(image_id=i, eye=i.split('_')[1], label_eyepacs=e, label_consensus=c,
                    labels_agree=int(e == c), gdrbench_rldr_split=split[i][0],
                    gdrbench_rldr_label=split[i][1], eyepacs_split=ep[i][0] if i in ep else '',
                    eyepacs_split_label=ep[i][1] if i in ep else '')
        rows.append({**base, **{k: v for k, v in f.items() if k != 'image_id'}})
    write_csv('lesion_features.csv', rows)

    # ---- QA
    qa = dict(
        n_images=len(rows),
        n_seg_folders=sum(r['has_seg_folder'] for r in rows),
        rldr_split_label_eq_consensus=sum(r['gdrbench_rldr_label'] == r['label_consensus'] for r in rows),
        in_eyepacs_split=sum(r['eyepacs_split'] != '' for r in rows),
        eyepacs_split_label_eq_kaggle=sum(r['eyepacs_split_label'] == r['label_eyepacs'] for r in rows),
        eyepacs_split_train=sum(r['eyepacs_split'] == 'train' for r in rows),
        eyepacs_split_crossval=sum(r['eyepacs_split'] == 'crossval' for r in rows),
        rldr_split_train=sum(r['gdrbench_rldr_split'] == 'train' for r in rows),
        rldr_split_crossval=sum(r['gdrbench_rldr_split'] == 'crossval' for r in rows),
        files_value255=sum(r[f'{SHORT[l]}_value'] == '255' for r in rows for l in LESIONS),
        files_value127=sum(r[f'{SHORT[l]}_value'] == '127' for r in rows for l in LESIONS),
        files_empty=sum(r[f'{SHORT[l]}_value'] == 'empty' for r in rows for l in LESIONS),
        images_any_value127=sum(r['any_value127'] for r in rows),
        images_value127_and_255=sum(r['any_value127'] and r['any_value255'] for r in rows),
        images_with_unknown_files=sum(r['qa_unknown_files'] != '' for r in rows),
        n_consensus0_with_seg_folder=sum(r['label_consensus'] == 0 and r['has_seg_folder'] for r in rows),
        seg_folder_without_any_lesion=sum(r['has_seg_folder'] and not r['any_present'] for r in rows),
        images_with_lesion_px_outside_fov=sum(r['qa_lesion_px_outside_fov'] > 0 for r in rows),
        lesion_px_outside_fov_total=sum(r['qa_lesion_px_outside_fov'] for r in rows),
        lesion_px_total=sum(r[f'{SHORT[l]}_area'] for r in rows for l in LESIONS),
        img_corr_min=min(r['qa_img_corr'] for r in rows),
        img_corr_median=float(np.median([r['qa_img_corr'] for r in rows])),
        fov_vs_intensity_agree_min=min(r['qa_fov_vs_intensity_agree'] for r in rows),
        fov_center_offset_px_median=float(np.median([np.hypot(r['fov_cx'] - (SIZE - 1) / 2,
                                                              r['fov_cy'] - (SIZE - 1) / 2) for r in rows])),
        fov_center_offset_px_max=float(max(np.hypot(r['fov_cx'] - (SIZE - 1) / 2,
                                                     r['fov_cy'] - (SIZE - 1) / 2) for r in rows)),
        fov_area_frac_min=min(r['fov_area'] for r in rows) / SIZE ** 2,
        fov_area_frac_median=float(np.median([r['fov_area'] for r in rows])) / SIZE ** 2,
        n_labels_disagree=sum(1 - r['labels_agree'] for r in rows),
        n_consensus0_with_lesion=sum(r['label_consensus'] == 0 and r['any_present'] for r in rows),
        n_no_seg_folder=sum(not r['has_seg_folder'] for r in rows),
    )
    with open(os.path.join(OUT, 'qa.json'), 'w') as f:
        json.dump(qa, f, indent=1)

    # ---- 3a. label set x grade
    pres, meas = [], []
    for lab_name, key in (('EyePACS', 'label_eyepacs'), ('consensus', 'label_consensus')):
        for gr in range(5):
            sel = [r for r in rows if r[key] == gr]
            pres.append(describe(sel, dict(label_set=lab_name, grade=gr)))
            meas += measure_rows(sel, dict(label_set=lab_name, grade=gr))
    write_csv('by_grade_presence.csv', pres)
    write_csv('by_grade_measures.csv', meas)

    # ---- 3b. consensus 0 with lesions
    c0 = [r for r in rows if r['label_consensus'] == 0 and r['any_present']]
    c0f = [r for r in rows if r['label_consensus'] == 0 and r['has_seg_folder']]
    subsets = [('consensus0_with_seg_folder', c0f), ('consensus0_with_lesion_px', c0)]
    write_csv('consensus0_lesion_presence.csv', [describe(v, dict(subset=k)) for k, v in subsets])
    write_csv('consensus0_lesion_measures.csv', [x for k, v in subsets for x in measure_rows(v, dict(subset=k))])
    combos = Counter(r['combo'] for r in c0)
    write_csv('consensus0_lesion_combos.csv',
              [dict(combo=k, n=v, frac=v / len(c0)) for k, v in combos.most_common()])
    ntypes = Counter(r['n_types'] for r in c0)
    epd = Counter(r['label_eyepacs'] for r in c0)
    write_csv('consensus0_lesion_eyepacs_dist.csv',
              [dict(label_eyepacs=g, n=epd[g], frac=epd[g] / len(c0)) for g in range(5)])
    # the other consensus-0 images (with seg folder but no lesion px, or no folder) for reference
    c0_all = [r for r in rows if r['label_consensus'] == 0]

    # ---- mask value (127 vs 255) by label set x grade, per lesion file
    vt = []
    for lab_name, key in (('EyePACS', 'label_eyepacs'), ('consensus', 'label_consensus')):
        for gr in range(5):
            sel = [r for r in rows if r[key] == gr]
            d = dict(label_set=lab_name, grade=gr, n_images=len(sel),
                     images_any_value127=sum(r['any_value127'] for r in sel),
                     images_any_value255=sum(r['any_value255'] for r in sel))
            for l in LESIONS:
                s_ = SHORT[l]
                d[f'{s_}_files_127'] = sum(r[f'{s_}_value'] == '127' for r in sel)
                d[f'{s_}_files_255'] = sum(r[f'{s_}_value'] == '255' for r in sel)
            vt.append(d)
    write_csv('mask_value_by_grade.csv', vt)

    # ---- 3c. no seg folder
    nf = [r for r in rows if not r['has_seg_folder']]
    write_csv('no_seg_folder_labels.csv',
              [dict(label_set=n, grade=g, n=sum(r[k] == g for r in nf))
               for n, k in (('EyePACS', 'label_eyepacs'), ('consensus', 'label_consensus')) for g in range(5)])

    # ---- 3d. (EyePACS, consensus) pairs
    pair_p, pair_m = [], []
    for e in range(5):
        for c in range(5):
            sel = [r for r in rows if r['label_eyepacs'] == e and r['label_consensus'] == c]
            if not sel:
                continue
            k = dict(label_eyepacs=e, label_consensus=c, agree=int(e == c),
                     direction='same' if e == c else ('EyePACS higher' if e > c else 'consensus higher'))
            pair_p.append(describe(sel, k))
            pair_m += measure_rows(sel, k)
    write_csv('pairs_presence.csv', pair_p)
    write_csv('pairs_measures.csv', pair_m)

    me = os.path.abspath(__file__)
    with open(os.path.join(OUT, 'manifest.json'), 'w') as f:
        json.dump(dict(script=os.path.relpath(me, PROJ), script_sha256=sha256(me),
                       started=t0.isoformat(), finished=datetime.datetime.now(t0.tzinfo).isoformat(),
                       inputs=dict(grades_csv=os.path.join(RL, 'dr_grades.csv'),
                                   grades_csv_sha256=sha256(os.path.join(RL, 'dr_grades.csv')),
                                   lesion_dir=os.path.join(RL, 'lesion_segs_896x896'),
                                   fov_masks=os.path.join(GDR, 'masks', 'RLDR'),
                                   runs_csv='registry/runs.csv', n_runs=len(runs)),
                       fov_resize='GDRBench 512x512 JPEG FOV mask, >127, PIL NEAREST to 896x896',
                       foreground='mask value > 0 (values seen: 0, 127, 255)', connectivity='8 (3x3 ones)', quadrant_center='FOV centre of mass at 896x896',
                       qa=qa, consensus0_n_types=dict(sorted(ntypes.items())),
                       consensus0_all_n=len(c0_all)), f, indent=1)
    print(json.dumps(qa, indent=1))
    print('consensus0 with lesion', len(c0), 'combos top', combos.most_common(8))
    print('eyepacs dist of those', dict(sorted(epd.items())))
    print(cont_sum)


if __name__ == '__main__':
    main()
