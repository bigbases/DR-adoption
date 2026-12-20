"""lesion_releases: link official lesion-annotated releases to the GDRBench grading images.

CPU only, no training, no inference. Reads the official releases placed under
$DR_OUT/datasets_raw and the GDRBench split files; writes tables to
$DR_OUT/results/lesion_releases/<dataset>/.

Identity is never decided by file name alone.

1. GDRBench preprocessing is reproduced with GDRBench's own released code,
   DGDR/GDRBench/codes/rvsize.ipynb (EyeQ-derived: fundus-circle mask, zero
   outside the circle, crop to the circle box, zero-pad to square,
   torchvision Resize([512,512]) on a PIL image). The notebook's code cells are
   executed as-is (the __main__ demo cell is skipped), nothing is re-typed.
   The README's manual fixes (DeepDR white pixels, DDR near-black background)
   are NOT applied; images where this matters show up as larger differences.
   Every official image -> 512x512 BGR, cached as lossless PNG under
   OUT/cache/prep/.
2. Candidates for each official ("query") image among the reference images:
   union of the top-K by two coarse features (grey 64x64 correlation, and
   green-channel band-pass 128x128 correlation) plus the name-based candidate
   if the naming convention gives one.
3. Each candidate is verified on the 512x512 pair:
     mad512  mean absolute pixel difference (0-255, all 3 channels),
     frac10  fraction of pixel values differing by more than 10,
     orb_inl ORB+RANSAC similarity-transform inliers and the registered MAD,
             recorded as a geometry-tolerant second opinion.
   Each pair is classified (classify()):
     identical           orb_inl >= INL_SAME and mad512 <= MAD_SAME
     same_photo_altered  orb_inl >= INL_SAME, |scale-1| <= SCALE_TOL and
                         centre shift <= SHIFT_TOL px (same photograph, only
                         brightness/colour changed)
     same_eye_other      orb_inl >= INL_EYE otherwise (same eye, different
                         photograph; reported, NOT linked)
     different           everything else
   Linked = identical or same_photo_altered. These cut-offs were fixed after
   looking at the IDRiD pilot (post hoc); every candidate pair is dumped to
   candidates_*.csv and the report shows the distributions per class.
   A query with more than one verified reference image is 'multi' (duplicate
   photographs in the reference set).

The GDRBench identity key is the full split path (IDRID/pdr/IDRiD_001.jpg),
never the base name: IDRiD train and test reuse IDRiD_001..103, and GDRBench
renamed 22 train files to *_train.jpg (README, "Problems May Occur").

  python data_prep/lesion_releases.py idrid
  python data_prep/lesion_releases.py ddr
  python data_prep/lesion_releases.py fgadr --root <FGADR Seg-set dir>   (prepared, not run)
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import collections
import csv
import glob
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)
PROJ = PROJ_ROOT
GDR = os.path.join(PROJ, 'datasets', 'GDRBench')
RVSIZE = os.path.join(REPO, 'DGDR', 'GDRBench', 'codes', 'rvsize.ipynb')
RAW = DR_OUT + '/datasets_raw'
OUT = DR_OUT + '/results/lesion_releases'
N_JOBS = 16
TOPK = 5
MAD_SAME, INL_SAME, SCALE_TOL, SHIFT_TOL, INL_EYE = 6.0, 100, 0.01, 3.0, 50


# ------------------------------------------------------------------ GDRBench preprocessing (their code)
_RV = None


def _rvsize():
    global _RV
    if _RV is None:
        nb = json.load(open(RVSIZE))
        src = '\n'.join(''.join(c['source']) for c in nb['cells']
                        if c['cell_type'] == 'code' and '__main__' not in ''.join(c['source']))
        ns = {}
        exec(compile(src, RVSIZE, 'exec'), ns)
        from torchvision.transforms import transforms
        ns['_resize'] = transforms.Resize([512, 512])
        _RV = ns
    return _RV


def gdr_prep(path):
    """rvsize.ipynb rb_and_resize() minus the file writes; returns BGR uint8 512x512."""
    ns = _rvsize()
    img = ns['imread'](path)
    rimg, _, _ = ns['process_without_gb'](img)
    r = ns['_resize'](Image.fromarray(rimg.astype(np.uint8)))
    return cv2.cvtColor(np.array(r), cv2.COLOR_RGB2BGR)


def prep_cache_path(path):
    return os.path.join(OUT, 'cache', 'prep', path.lstrip('/').replace('/', '__') + '.png')


# ------------------------------------------------------------------ features
def _coarse(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    v = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v -= v.mean(); v /= np.linalg.norm(v) + 1e-8
    h = cv2.resize(im[..., 1], (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    h -= cv2.GaussianBlur(h, (0, 0), 4)
    h = h.ravel(); h -= h.mean(); h /= np.linalg.norm(h) + 1e-8
    return v, h


def load512(path, is_gdr):
    if is_gdr:
        return cv2.imread(path, cv2.IMREAD_COLOR)
    cp = prep_cache_path(path)
    im = cv2.imread(cp, cv2.IMREAD_COLOR) if os.path.exists(cp) else None
    if im is None:
        im = gdr_prep(path)
        os.makedirs(os.path.dirname(cp), exist_ok=True)
        cv2.imwrite(cp, im)
    return im


def _feat(args):
    path, is_gdr = args
    try:
        if not is_gdr:
            with Image.open(path) as o:
                size = o.size
        im = load512(path, is_gdr)
        if is_gdr:
            size = im.shape[1::-1]
        v, h = _coarse(im)
        return v, h, size, ''
    except Exception as e:                      # reported, never silently dropped
        return np.zeros(4096, np.float32), np.zeros(16384, np.float32), (0, 0), repr(e)[:200]


def features(paths, is_gdr, tag, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    cp = os.path.join(cache_dir, f'feat_{tag}.npz')
    if os.path.exists(cp):
        z = np.load(cp, allow_pickle=False)
        if list(z['paths']) == list(paths):
            return {k: z[k] for k in z.files}
    t0 = time.time()
    with Pool(N_JOBS) as pool:
        res = pool.map(_feat, [(p, is_gdr) for p in paths], chunksize=8)
    f = {'paths': np.array(paths), 'v': np.stack([r[0] for r in res]), 'h': np.stack([r[1] for r in res]),
         'size': np.array([r[2] for r in res]), 'err': np.array([r[3] for r in res])}
    np.savez(cp, **f)
    print(f'features {tag}: {len(paths)} in {time.time() - t0:.0f}s, errors {int((f["err"] != "").sum())}', flush=True)
    return f


# ------------------------------------------------------------------ verification
_CLAHE = None


def _kp(im):
    global _CLAHE
    if _CLAHE is None:
        _CLAHE = cv2.createCLAHE(3.0, (8, 8))
    g = _CLAHE.apply(im[..., 1])
    return cv2.ORB_create(1500, fastThreshold=5).detectAndCompute(g, (im.max(2) > 15).astype(np.uint8) * 255)


def pair_check(a, b, ka=None):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    out = {'mad512': round(float(d.mean()), 3), 'frac10': round(float((d > 10).mean()), 4),
           'orb_inl': 0, 'orb_scale': '', 'orb_shift': '', 'orb_mad': ''}
    ka = ka or _kp(a)
    kb = _kp(b)
    if ka[1] is None or kb[1] is None or len(ka[0]) < 10 or len(kb[0]) < 10:
        return out
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(ka[1], kb[1])
    if len(m) < 6:
        return out
    pa = np.float32([ka[0][x.queryIdx].pt for x in m])
    pb = np.float32([kb[0][x.trainIdx].pt for x in m])
    T, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3)
    if T is None:
        return out
    w = cv2.warpAffine(a, T, (512, 512))
    v = (w.max(2) > 15) & (b.max(2) > 15)
    shift = float(np.linalg.norm(T[:, :2] @ np.array([256., 256.]) + T[:, 2] - 256.))
    out.update(orb_inl=int(inl.sum()), orb_scale=round(float(np.sqrt(abs(np.linalg.det(T[:, :2])))), 4),
               orb_shift=round(shift, 2),
               orb_mad=round(float(np.abs(w.astype(np.int16) - b.astype(np.int16))[v].mean()), 3) if v.sum() > 1000 else '')
    return out


def classify(c):
    """identical         : same file content up to re-encoding
       same_photo_altered: same exposure, identical geometry (registration is
                           the identity), only brightness/colour changed
       same_eye_other    : many ORB inliers but geometry differs -> a different
                           photograph of the same eye (not linked)
       different         : everything else"""
    if c['orb_inl'] >= INL_SAME and c['mad512'] <= MAD_SAME:
        return 'identical'
    if c['orb_inl'] >= INL_SAME and abs(c['orb_scale'] - 1) <= SCALE_TOL and c['orb_shift'] <= SHIFT_TOL:
        return 'same_photo_altered'
    if c['orb_inl'] >= INL_EYE:
        return 'same_eye_other'
    return 'different'


def _verify(args):
    qpath, q_gdr, cands = args               # cands: [(ref_idx, ref_path, ref_is_gdr, how)]
    if not cands:
        return []
    a = load512(qpath, q_gdr)
    ka = _kp(a)
    res = []
    for j, rp, r_gdr, how in cands:
        c = pair_check(a, load512(rp, r_gdr), ka)
        c['cls'] = classify(c)
        c.update(ref=j, how=how, same=c['cls'] in ('identical', 'same_photo_altered'))
        res.append(c)
    return res


def candidates(Fq, Fr, name_cand=None, k=TOPK, exclude_self=False):
    out = []
    for s in range(0, len(Fq['v']), 1024):
        Cv = Fq['v'][s:s + 1024] @ Fr['v'].T
        Ch = Fq['h'][s:s + 1024] @ Fr['h'].T
        if exclude_self:
            r = np.arange(len(Cv)); Cv[r, s + r] = -9; Ch[r, s + r] = -9
        tv = np.argsort(-Cv, 1)[:, :k]
        th = np.argsort(-Ch, 1)[:, :k]
        for i in range(len(Cv)):
            d = collections.OrderedDict()
            for j in tv[i]:
                d.setdefault(int(j), set()).add('grey')
            for j in th[i]:
                d.setdefault(int(j), set()).add('bandpass')
            n = name_cand[s + i] if name_cand is not None else None
            if n is not None:
                d.setdefault(int(n), set()).add('name')
            out.append([(j, '+'.join(sorted(v))) for j, v in d.items()])
    return out


def link(q_paths, q_gdr, r_paths, r_gdr, Fq, Fr, name_cand=None, exclude_self=False, dump=None):
    """Returns per query: best verified ref (name candidate preferred when it
    verifies), list of all verified refs, and the verification rows of every
    candidate (for the distance distributions)."""
    C = candidates(Fq, Fr, name_cand, exclude_self=exclude_self)
    # images GDRBench's rvsize code cannot process (Fq/Fr['err'], e.g. no fundus
    # circle found) are not verified: no candidates for such a query, and such
    # a reference is never a candidate. They are listed as prep_errors.
    qerr, rerr = Fq['err'] != '', Fr['err'] != ''
    jobs = [(q_paths[i], q_gdr, [] if qerr[i] else [(j, r_paths[j], r_gdr, how) for j, how in C[i] if not rerr[j]])
            for i in range(len(C))]
    t0 = time.time()
    with Pool(N_JOBS) as pool:
        R = pool.map(_verify, jobs, chunksize=4)
    print(f'verified {sum(map(len, R))} pairs for {len(R)} queries in {time.time() - t0:.0f}s', flush=True)
    if dump:
        write_csv(dump, [{'query': q_paths[i], 'ref': r_paths[c['ref']], **{k: v for k, v in c.items() if k != 'ref'}}
                         for i, res in enumerate(R) for c in res])
    rows = []
    for i, res in enumerate(R):
        ok = [c for c in res if c['same']]
        nm = [c for c in res if 'name' in c['how']]
        best = None
        if ok:
            # identical before altered, then the name candidate, then smallest difference
            best = min(ok, key=lambda c: (c['cls'] != 'identical', 'name' not in c['how'], c['mad512']))
        rows.append({'best': best, 'verified': [c['ref'] for c in ok], 'prep_error': bool(qerr[i]),
                     'other_eye': [c['ref'] for c in res if c['cls'] == 'same_eye_other'],
                     'name': nm[0] if nm else None, 'all': res})
    return rows


def cand_dist(rows):
    """Per-class distributions of every verified candidate pair."""
    def q(v):
        v = np.array(v, float)
        return {} if not len(v) else {'n': int(len(v)), 'min': float(v.min()), 'p50': float(np.median(v)),
                                      'max': float(v.max())}
    out = {}
    for k in ('identical', 'same_photo_altered', 'same_eye_other', 'different'):
        cs = [c for r in rows for c in r['all'] if c['cls'] == k]
        out[k] = {'mad512': q([c['mad512'] for c in cs]), 'orb_inl': q([c['orb_inl'] for c in cs])}
    return out


def write_csv(path, rows, cols=None):
    cols = cols or list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def lk_cols(prefix, r):
    b = r['best']
    n = r['name']
    return {f'{prefix}cls': b['cls'] if b else ('prep_error' if r['prep_error'] else ''),
            f'{prefix}mad512': b['mad512'] if b else '', f'{prefix}frac10': b['frac10'] if b else '',
            f'{prefix}orb_inl': b['orb_inl'] if b else '', f'{prefix}n_verified': len(r['verified']),
            f'{prefix}n_same_eye_other': len(r['other_eye']),
            f'{prefix}name_verified': (n['same'] if n else ''), f'{prefix}name_mad512': (n['mad512'] if n else ''),
            f'{prefix}best_is_name': (bool(b) and 'name' in b['how'])}


def self_duplicates(paths, is_gdr, F, label, dump=None):
    """Photographs that occur more than once inside one image set."""
    rows = link(paths, is_gdr, paths, is_gdr, F, F, exclude_self=True, dump=dump)
    pairs = set()
    for i, r in enumerate(rows):
        for j in r['verified']:
            pairs.add(tuple(sorted((i, j))))
    return sorted(pairs)


# ------------------------------------------------------------------ GDRBench lists / masks
def gdr_list(domain):
    rows = []
    for split in ('train', 'crossval'):
        for l in open(os.path.join(GDR, 'splits', f'{domain}_{split}.txt')):
            if l.strip():
                p, y = l.split()
                rows.append({'gdr_path': p, 'gdr_split': split, 'gdr_grade': int(y),
                             'abs': os.path.join(GDR, 'images', p)})
    return rows


def _mask_one(p):
    im = Image.open(p)
    a = np.array(im)
    u = np.unique(a)
    nz = int((a.reshape(a.shape[0], a.shape[1], -1).max(-1) > 0).sum())
    return f'{os.path.splitext(p)[1]}:{im.mode}:{a.dtype}', im.size, [int(x) for x in u[:16]], len(u), nz


def mask_stats(paths_by_type):
    out = {}
    with Pool(N_JOBS) as pool:
        for t, paths in paths_by_type.items():
            R = pool.map(_mask_one, paths)
            out[t] = {'files': len(paths), 'nonempty': sum(r[4] > 0 for r in R),
                      'format': dict(collections.Counter(r[0] for r in R)),
                      'sizes': dict(collections.Counter(f'{r[1][0]}x{r[1][1]}' for r in R)),
                      'values': sorted(set(v for r in R for v in r[2])),
                      'max_n_unique_values': max((r[3] for r in R), default=0),
                      'pixels_per_file': {p: r[4] for p, r in zip(paths, R)}}
    return out


def strip_px(ms):
    return {t: {k: v for k, v in d.items() if k != 'pixels_per_file'} for t, d in ms.items()}


def dist(x):
    return dict(sorted(collections.Counter(x).items(), key=lambda kv: str(kv[0])))


# ------------------------------------------------------------------ IDRiD
def run_idrid(args):
    R = os.path.join(RAW, 'IDRiD_raw')
    out = os.path.join(OUT, 'idrid')
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(out, 'cache')
    summ = {'root': R}

    G = gdr_list('IDRID')
    gp = [g['abs'] for g in G]
    FG = features(gp, True, 'gdr_IDRID', cache)

    # official B (grading)
    Bd = os.path.join(R, 'B.Disease_Grading', 'B.Disease_Grading')
    B = []
    for sp, img_dir, csvf in [('train', 'a.Training_Set', 'a.IDRiD_Disease_Grading_Training_Labels.csv'),
                              ('test', 'b.Testing_Set', 'b.IDRiD_Disease_Grading_Testing_Labels.csv')]:
        for r in csv.reader(open(os.path.join(Bd, '2.Groundtruths', csvf))):
            if r and r[0].startswith('IDRiD'):
                B.append({'b_split': sp, 'b_name': r[0].strip(), 'b_grade': int(r[1]), 'b_dme': int(r[2]),
                          'abs': os.path.join(Bd, '1.Original_Images', img_dir, r[0].strip() + '.jpg')})
    bp = [b['abs'] for b in B]
    FB = features(bp, False, 'off_B', cache)

    # name key: official Training <-> GDRBench train, Testing <-> crossval; strip GDRBench's '_train'
    gkey = {}
    for j, g in enumerate(G):
        n = os.path.basename(g['gdr_path'])[:-4]
        n = n[:-6] if n.endswith('_train') else n
        k = ('train' if g['gdr_split'] == 'train' else 'test', n)
        assert k not in gkey, k
        gkey[k] = j
    LB = link(bp, False, gp, True, FB, FG, [gkey.get((b['b_split'], b['b_name'])) for b in B],
              dump=os.path.join(out, 'candidates_BG.csv'))
    rowsB = []
    for b, l in zip(B, LB):
        g = G[l['best']['ref']] if l['best'] else None
        rowsB.append({'b_split': b['b_split'], 'b_name': b['b_name'], 'b_grade': b['b_grade'], 'b_dme': b['b_dme'],
                      'gdr_path': g['gdr_path'] if g else '', 'gdr_split': g['gdr_split'] if g else '',
                      'gdr_grade': g['gdr_grade'] if g else '', **lk_cols('', l),
                      'all_verified_gdr': ';'.join(G[j]['gdr_path'] for j in l['verified']),
                      'all_verified_gdr_grades': ';'.join(str(G[j]['gdr_grade']) for j in l['verified'])})
    write_csv(os.path.join(out, 'B_grading_vs_gdrbench.csv'), rowsB)
    ok = [r for r in rowsB if r['gdr_path']]
    cm = np.zeros((5, 5), int)
    for r in ok:
        cm[r['b_grade'], r['gdr_grade']] += 1
    hit = collections.Counter(r['gdr_path'] for r in ok)
    summ['B'] = {'n_official': len(B), 'n_gdrbench': len(G), 'linked': len(ok),
                 'linked_to_name_candidate': sum(r['best_is_name'] for r in ok),
                 'link_class': dist(r['cls'] for r in ok),
                 'altered_links': [(r['b_split'], r['b_name'], r['gdr_path'], r['mad512']) for r in ok if r['cls'] == 'same_photo_altered'],
                 'same_eye_other': [(r['b_split'], r['b_name'], ';'.join(G[j]['gdr_path'] for j in l['other_eye'])) for r, l in zip(rowsB, LB) if l['other_eye']],
                 'name_candidate_not_verified': [(r['b_split'], r['b_name'], r['name_mad512']) for r in rowsB if r['name_verified'] is False],
                 'with_more_than_one_verified_gdr': [(r['b_split'], r['b_name'], r['all_verified_gdr'], r['all_verified_gdr_grades']) for r in rowsB if r['n_verified'] > 1],
                 'gdr_linked_more_than_once': [k for k, v in hit.items() if v > 1],
                 'gdr_not_linked': [g['gdr_path'] for g in G if g['gdr_path'] not in hit],
                 'gdr_split_vs_official_split': dist(f"{r['gdr_split']}|{r['b_split']}" for r in ok),
                 'grade_agree': sum(r['b_grade'] == r['gdr_grade'] for r in ok),
                 'cm_official_rows_gdr_cols': cm.tolist(),
                 'grade_mismatch': [(r['b_split'], r['b_name'], r['b_grade'], r['gdr_path'], r['gdr_grade']) for r in ok if r['b_grade'] != r['gdr_grade']],
                 'official_grade_dist': dist(b['b_grade'] for b in B),
                 'candidates': cand_dist(LB), 'feature_errors': [p for p, e in zip(bp, FB['err']) if e]}
    b_of_gdr = {r['gdr_path']: r for r in ok}

    # duplicate photographs inside GDRBench IDRID and inside official B
    dG = self_duplicates(gp, True, FG, 'gdr', dump=os.path.join(out, 'candidates_GG.csv'))
    dB = self_duplicates(bp, False, FB, 'B', dump=os.path.join(out, 'candidates_BB.csv'))
    summ['duplicates'] = {
        'gdrbench_IDRID_pairs': [(G[i]['gdr_path'], G[i]['gdr_grade'], G[j]['gdr_path'], G[j]['gdr_grade']) for i, j in dG],
        'official_B_pairs': [(B[i]['b_split'], B[i]['b_name'], B[i]['b_grade'], B[j]['b_split'], B[j]['b_name'], B[j]['b_grade']) for i, j in dB]}

    # A (segmentation, 81): names IDRiD_01..81 are a different numbering -> content only
    Ad = os.path.join(R, 'A.Segmentation')
    A = []
    for sp, d in [('train', 'a.Training_Set'), ('test', 'b.Testing_Set')]:
        for p in sorted(glob.glob(os.path.join(Ad, '1.Original_Images', d, '*.jpg'))):
            A.append({'a_split': sp, 'a_name': os.path.basename(p)[:-4], 'abs': p})
    ap_ = [a['abs'] for a in A]
    FA = features(ap_, False, 'off_A', cache)
    LAG = link(ap_, False, gp, True, FA, FG, dump=os.path.join(out, 'candidates_AG.csv'))
    LAB = link(ap_, False, bp, False, FA, FB, dump=os.path.join(out, 'candidates_AB.csv'))
    lesion_dirs = {'MA': '1. Microaneurysms', 'HE': '2. Haemorrhages', 'EX': '3. Hard Exudates',
                   'SE': '4. Soft Exudates', 'OD': '5. Optic Disc'}
    masks = {}
    for t, dn in lesion_dirs.items():
        masks[t] = []
        for d in ('a.Training_Set', 'b.Testing_Set'):
            dd = os.path.join(Ad, '2.All_Segmentation_Groundtruths', d, dn)
            assert os.path.isdir(dd), dd
            masks[t] += sorted(glob.glob(os.path.join(dd, '*')))
    MS = mask_stats(masks)
    rowsA = []
    for a, lg, lb in zip(A, LAG, LAB):
        g = G[lg['best']['ref']] if lg['best'] else None
        b = B[lb['best']['ref']] if lb['best'] else None
        r = {'a_split': a['a_split'], 'a_name': a['a_name'],
             'link': 'linked' if g else 'no_link',
             'gdr_path': g['gdr_path'] if g else '', 'gdr_split': g['gdr_split'] if g else '',
             'gdr_grade': g['gdr_grade'] if g else '', **lk_cols('gdr_', lg),
             'all_verified_gdr': ';'.join(G[j]['gdr_path'] for j in lg['verified']),
             'all_verified_gdr_grades': ';'.join(str(G[j]['gdr_grade']) for j in lg['verified']),
             'b_split': b['b_split'] if b else '', 'b_name': b['b_name'] if b else '',
             'b_grade': b['b_grade'] if b else '', 'b_dme': b['b_dme'] if b else '', **lk_cols('b_', lb)}
        for t in lesion_dirs:
            f = [p for p in masks[t] if os.path.basename(p).startswith(a['a_name'] + '_')
                 and ('a.Training_Set' if a['a_split'] == 'train' else 'b.Testing_Set') in p]
            r[f'mask_{t}_px'] = MS[t]['pixels_per_file'][f[0]] if f else ''
        rowsA.append(r)
    write_csv(os.path.join(out, 'A_segmentation_links.csv'), rowsA)
    lk = [r for r in rowsA if r['gdr_path']]
    summ['A'] = {'n_images': len(A), 'by_split': dist(a['a_split'] for a in A),
                 'image_sizes': dist(f'{w}x{h}' for w, h in FA['size']),
                 'linked_to_gdrbench': len(lk), 'linked_to_B': sum(1 for r in rowsA if r['b_name']),
                 'no_link': [(r['a_split'], r['a_name']) for r in rowsA if not r['gdr_path']],
                 'link_class': dist(r['gdr_cls'] for r in lk),
                 'altered_links': [(r['a_split'], r['a_name'], r['gdr_path'], r['gdr_mad512']) for r in lk if r['gdr_cls'] == 'same_photo_altered'],
                 'same_eye_other': [(a['a_split'], a['a_name'], ';'.join(G[j]['gdr_path'] for j in l['other_eye'])) for a, l in zip(A, LAG) if l['other_eye']],
                 'with_more_than_one_verified_gdr': [(r['a_split'], r['a_name'], r['all_verified_gdr'], r['all_verified_gdr_grades']) for r in rowsA if r['gdr_n_verified'] > 1],
                 'gdr_grade_dist': dist(r['gdr_grade'] for r in lk),
                 'gdr_split_dist': dist(r['gdr_split'] for r in lk),
                 'b_grade_dist': dist(r['b_grade'] for r in rowsA if r['b_name']),
                 'a_split_x_b_split': dist(f"{r['a_split']}|{r['b_split']}" for r in rowsA if r['b_name']),
                 'b_vs_gdr_grade_disagree': [(r['a_name'], r['b_grade'], r['gdr_grade']) for r in lk if r['b_name'] and r['b_grade'] != r['gdr_grade']],
                 'gdr_linked_more_than_once': [k for k, v in collections.Counter(r['gdr_path'] for r in lk).items() if v > 1],
                 'masks': strip_px(MS),
                 'images_with_nonempty_mask': {t: sum(1 for r in rowsA if r[f'mask_{t}_px'] not in ('', 0)) for t in lesion_dirs},
                 'linked_images_with_nonempty_mask': {t: sum(1 for r in lk if r[f'mask_{t}_px'] not in ('', 0)) for t in lesion_dirs},
                 'candidates_vs_gdr': cand_dist(LAG), 'candidates_vs_B': cand_dist(LAB)}

    # C (localisation): coordinates keyed by (split, name) of C's own files
    Cd = os.path.join(R, 'C.Localization')
    coords = collections.defaultdict(dict)
    for kind, sub in [('od', '1.Optic_Disc_Center_Location'), ('fovea', '2.Fovea_Center_Location')]:
        fs = sorted(glob.glob(os.path.join(Cd, '2.Groundtruths', sub, '*.csv')))
        assert len(fs) == 2, fs
        for f in fs:
            sp = 'train' if 'Training' in f else 'test'
            for r in csv.reader(open(f)):
                if r and r[0].startswith('IDRiD'):
                    coords[(sp, r[0].strip())][kind] = (int(r[1]), int(r[2]))
    C = []
    for sp, d in [('train', 'a.Training_Set'), ('test', 'b.Testing_Set')]:
        for p in sorted(glob.glob(os.path.join(Cd, '1.Original_Images', d, '*.jpg'))):
            C.append({'c_split': sp, 'c_name': os.path.basename(p)[:-4], 'abs': p})
    cp_ = [c['abs'] for c in C]
    FC = features(cp_, False, 'off_C', cache)
    LC = link(cp_, False, gp, True, FC, FG, [gkey.get((c['c_split'], c['c_name'])) for c in C],
              dump=os.path.join(out, 'candidates_CG.csv'))
    bidx = {(b['b_split'], b['b_name']): b for b in B}

    def filesig(p):
        return os.path.getsize(p), open(p, 'rb').read()
    rowsC = []
    for c, l in zip(C, LC):
        g = G[l['best']['ref']] if l['best'] else None
        k = coords.get((c['c_split'], c['c_name']), {})
        bb = bidx.get((c['c_split'], c['c_name']))
        rowsC.append({'c_split': c['c_split'], 'c_name': c['c_name'],
                      'od_x': k.get('od', ('', ''))[0], 'od_y': k.get('od', ('', ''))[1],
                      'fovea_x': k.get('fovea', ('', ''))[0], 'fovea_y': k.get('fovea', ('', ''))[1],
                      'c_file_identical_to_B_same_name': bool(bb) and filesig(c['abs']) == filesig(bb['abs']),
                      'gdr_path': g['gdr_path'] if g else '', 'gdr_grade': g['gdr_grade'] if g else '',
                      **lk_cols('', l), 'all_verified_gdr': ';'.join(G[j]['gdr_path'] for j in l['verified'])})
    write_csv(os.path.join(out, 'C_localization_links.csv'), rowsC)
    lc = [r for r in rowsC if r['gdr_path']]
    summ['C'] = {'n_images': len(C), 'n_coord_keys': len(coords),
                 'od_rows': sum('od' in v for v in coords.values()), 'fovea_rows': sum('fovea' in v for v in coords.values()),
                 'coord_keys_without_image': sorted(set(coords) - {(c['c_split'], c['c_name']) for c in C}),
                 'c_file_identical_to_B': sum(r['c_file_identical_to_B_same_name'] for r in rowsC),
                 'linked_to_gdrbench': len(lc), 'distinct_gdr': len(set(r['gdr_path'] for r in lc)),
                 'linked_to_name_candidate': sum(r['best_is_name'] for r in lc),
                 'linked_with_both_coords': sum(1 for r in lc if r['od_x'] != '' and r['fovea_x'] != ''),
                 'not_linked': [(r['c_split'], r['c_name']) for r in rowsC if not r['gdr_path']],
                 'candidates': cand_dist(LC)}

    # GDRBench-side view
    a_of = collections.defaultdict(list)
    for r in lk:
        a_of[r['gdr_path']].append(f"{r['a_split']}/{r['a_name']}")
    c_of = collections.defaultdict(list)
    for r in lc:
        c_of[r['gdr_path']].append(r)
    gv = []
    for g in G:
        b = b_of_gdr.get(g['gdr_path'])
        cs = c_of.get(g['gdr_path'], [])
        gv.append({'gdr_path': g['gdr_path'], 'gdr_split': g['gdr_split'], 'gdr_grade': g['gdr_grade'],
                   'b_split': b['b_split'] if b else '', 'b_name': b['b_name'] if b else '',
                   'b_grade': b['b_grade'] if b else '', 'b_dme': b['b_dme'] if b else '',
                   'seg_A': ';'.join(a_of.get(g['gdr_path'], [])),
                   'od_x': cs[0]['od_x'] if len(cs) == 1 else '', 'od_y': cs[0]['od_y'] if len(cs) == 1 else '',
                   'fovea_x': cs[0]['fovea_x'] if len(cs) == 1 else '', 'fovea_y': cs[0]['fovea_y'] if len(cs) == 1 else '',
                   'n_C_links': len(cs)})
    write_csv(os.path.join(out, 'gdrbench_IDRID_view.csv'), gv)
    summ['gdrbench_view'] = {'with_B': sum(1 for r in gv if r['b_name']), 'with_seg_A': sum(1 for r in gv if r['seg_A']),
                             'with_coords': sum(1 for r in gv if r['n_C_links'] == 1),
                             'seg_A_by_gdr_split': dist(r['gdr_split'] for r in gv if r['seg_A'])}
    summ['license_files'] = {os.path.relpath(p, R): open(p, errors='replace').read().strip().splitlines()[:3]
                             for p in sorted(glob.glob(os.path.join(R, '**', 'LICENSE*'), recursive=True))}
    finish(out, summ)


# ------------------------------------------------------------------ DDR
def run_ddr(args):
    R = os.path.join(RAW, 'DDR_raw', 'DDR-dataset')
    out = os.path.join(OUT, 'ddr')
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(out, 'cache')
    summ = {'root': R}

    G = gdr_list('DDR')
    gp = [g['abs'] for g in G]
    FG = features(gp, True, 'gdr_DDR', cache)
    O = []
    for sp in ('train', 'valid', 'test'):
        for l in open(os.path.join(R, 'DR_grading', f'{sp}.txt')):
            if l.strip():
                n, y = l.split()
                O.append({'o_split': sp, 'o_name': n, 'o_grade': int(y), 'abs': os.path.join(R, 'DR_grading', sp, n)})
    op = [o['abs'] for o in O]
    FO = features(op, False, 'off_grading', cache)
    on_disk = {sp: len(glob.glob(os.path.join(R, 'DR_grading', sp, '*'))) for sp in ('train', 'valid', 'test')}
    summ['official_grading'] = {'n_listed': len(O), 'files_on_disk': on_disk, 'by_split': dist(o['o_split'] for o in O),
                                'grades': dist(o['o_grade'] for o in O),
                                'grades_by_split': {sp: dist(o['o_grade'] for o in O if o['o_split'] == sp) for sp in ('train', 'valid', 'test')},
                                'dup_names': [k for k, v in collections.Counter(o['o_name'] for o in O).items() if v > 1],
                                'image_sizes_top': dict(collections.Counter(f'{w}x{h}' for w, h in FO['size']).most_common(15)),
                                'prep_errors': [(p, e) for p, e in zip(op, FO['err']) if e]}

    # official -> GDRBench (query = large official image)
    gidx = collections.defaultdict(list)
    for j, g in enumerate(G):
        gidx[os.path.basename(g['gdr_path'])].append(j)
    LO = link(op, False, gp, True, FO, FG, [gidx[o['o_name']][0] if len(gidx.get(o['o_name'], [])) == 1 else None for o in O],
              dump=os.path.join(out, 'candidates_OG.csv'))
    rows = []
    for o, l in zip(O, LO):
        g = G[l['best']['ref']] if l['best'] else None
        rows.append({'o_split': o['o_split'], 'o_name': o['o_name'], 'o_grade': o['o_grade'],
                     'gdr_path': g['gdr_path'] if g else '', 'gdr_split': g['gdr_split'] if g else '',
                     'gdr_grade': g['gdr_grade'] if g else '', **lk_cols('', l),
                     'all_verified_gdr': ';'.join(G[j]['gdr_path'] for j in l['verified'])})
    write_csv(os.path.join(out, 'official_grading_vs_gdrbench.csv'), rows)
    ok = [r for r in rows if r['gdr_path']]
    hit = collections.Counter(r['gdr_path'] for r in ok)
    cm = np.zeros((6, 5), int)
    for r in ok:
        cm[r['o_grade'], r['gdr_grade']] += 1
    notl = [r for r in rows if not r['gdr_path']]
    summ['official_vs_gdrbench'] = {
        'linked': len(ok), 'linked_to_name_candidate': sum(r['best_is_name'] for r in ok),
        'official_not_linked': {'n': len(notl), 'grades': dist(r['o_grade'] for r in notl),
                                'prep_error_grades': dist(r['o_grade'] for r in notl if r['cls'] == 'prep_error'),
                                'gradable': [(r['o_split'], r['o_name'], r['o_grade'], r['name_mad512']) for r in notl if r['o_grade'] != 5]},
        'name_candidate_not_verified': [(r['o_split'], r['o_name'], r['o_grade'], r['name_mad512']) for r in rows if r['name_verified'] is False],
        'official_with_more_than_one_verified_gdr': [(r['o_split'], r['o_name'], r['all_verified_gdr']) for r in rows if r['n_verified'] > 1],
        'gdr_linked_more_than_once': {k: [(r['o_split'], r['o_name'], r['o_grade']) for r in ok if r['gdr_path'] == k] for k, v in hit.items() if v > 1},
        'gdr_not_linked': [(g['gdr_path'], g['gdr_grade']) for g in G if g['gdr_path'] not in hit],
        'official_split_x_gdr_split': dist(f"{r['o_split']}|{r['gdr_split']}" for r in ok),
        'grade_agree': sum(r['o_grade'] == r['gdr_grade'] for r in ok),
        'cm_official_rows_gdr_cols': cm.tolist(),
        'candidates': cand_dist(LO)}
    gdr_of_off = {(r['o_split'], r['o_name']): r for r in ok}

    # lesion segmentation images -> official grading (content) -> GDRBench
    lesions = ['MA', 'HE', 'EX', 'SE']
    S, masks = [], {t: [] for t in lesions}
    oddities = []
    for sp in ('train', 'valid', 'test'):
        base = os.path.join(R, 'lesion_segmentation', sp)
        for p in sorted(glob.glob(os.path.join(base, 'image', '*'))):
            S.append({'s_split': sp, 's_name': os.path.basename(p), 'abs': p})
        lab = [d for d in glob.glob(os.path.join(base, '*')) if os.path.isdir(d) and os.path.basename(d) != 'image']
        assert len(lab) == 1, lab
        if os.path.basename(lab[0]) != 'label':
            oddities.append(f'{sp}: label folder is named "{os.path.basename(lab[0])}"')
        for t in lesions:
            fs = sorted(glob.glob(os.path.join(lab[0], t, '*')))
            masks[t] += [f for f in fs if os.path.isfile(f)]
            oddities += [f'{sp}/{t}: non-file entry {os.path.relpath(f, R)} ({len(os.listdir(f))} items)' for f in fs if os.path.isdir(f)]
        for d in os.listdir(lab[0]):
            if d not in lesions:
                oddities.append(f'{sp}: extra label entry "{d}" ({len(os.listdir(os.path.join(lab[0], d)))} items)')
    sp_ = [s['abs'] for s in S]
    FS = features(sp_, False, 'off_segmentation', cache)
    oidx = collections.defaultdict(list)
    for i, o in enumerate(O):
        oidx[o['o_name']].append(i)
    LS = link(sp_, False, op, False, FS, FO, [oidx[s['s_name']][0] if len(oidx.get(s['s_name'], [])) == 1 else None for s in S],
              dump=os.path.join(out, 'candidates_SO.csv'))
    LSG = link(sp_, False, gp, True, FS, FG, [gidx[s['s_name']][0] if len(gidx.get(s['s_name'], [])) == 1 else None for s in S],
               dump=os.path.join(out, 'candidates_SG.csv'))
    MS = mask_stats(masks)

    # detection xml
    det = {}
    for sp in ('train', 'valid', 'test'):
        for x in sorted(glob.glob(os.path.join(R, 'lesion_detection', sp, '*.xml'))):
            t = ET.parse(x).getroot()
            det[(sp, os.path.basename(x)[:-4])] = {
                'filename': t.findtext('filename'),
                'size': (int(t.findtext('size/width') or 0), int(t.findtext('size/height') or 0)),
                'boxes': dict(collections.Counter((o.findtext('name') or '').strip() for o in t.findall('object')))}
    srows = []
    for s, l, lg, fs in zip(S, LS, LSG, FS['size']):
        o = O[l['best']['ref']] if l['best'] else None
        g = G[lg['best']['ref']] if lg['best'] else None
        g_via = gdr_of_off.get((o['o_split'], o['o_name'])) if o else None
        stem = os.path.splitext(s['s_name'])[0]
        dd = det.get((s['s_split'], stem))
        r = {'s_split': s['s_split'], 's_name': s['s_name'], 's_size': f'{fs[0]}x{fs[1]}',
             'off_split': o['o_split'] if o else '', 'off_name': o['o_name'] if o else '',
             'off_grade': o['o_grade'] if o else '', **lk_cols('off_', l),
             'gdr_path': g['gdr_path'] if g else '', 'gdr_split': g['gdr_split'] if g else '',
             'gdr_grade': g['gdr_grade'] if g else '', **lk_cols('gdr_', lg),
             'gdr_consistent_with_official_link': (g['gdr_path'] if g else '') == (g_via['gdr_path'] if g_via else ''),
             'det_xml': dd is not None, 'det_size_eq_image': (dd['size'] == tuple(int(v) for v in fs)) if dd else ''}
        for t in lesions:
            f = [p for p in masks[t] if os.path.splitext(os.path.basename(p))[0] == stem and f'/{s["s_split"]}/' in p]
            r[f'mask_{t}_px'] = MS[t]['pixels_per_file'][f[0]] if f else ''
        for k in ('ma', 'he', 'ex', 'se'):
            r[f'box_{k}'] = dd['boxes'].get(k, 0) if dd else ''
        srows.append(r)
    write_csv(os.path.join(out, 'segmentation_links.csv'), srows)
    slk = [r for r in srows if r['off_name']]
    glk = [r for r in srows if r['gdr_path']]
    seg_keys = {(s['s_split'], os.path.splitext(s['s_name'])[0]) for s in S}
    box_total = collections.Counter()
    for v in det.values():
        box_total.update(v['boxes'])
    summ['segmentation'] = {
        'n_images': len(S), 'by_split': dist(s['s_split'] for s in S),
        'image_sizes': dist(f'{w}x{h}' for w, h in FS['size']),
        'linked_to_official_grading': len(slk),
        'linked_to_official_same_name': sum(r['off_best_is_name'] for r in slk),
        'official_grade_dist': dist(r['off_grade'] for r in slk),
        'seg_split_x_official_split': dist(f"{r['s_split']}|{r['off_split']}" for r in slk),
        'with_more_than_one_verified_official': [(r['s_split'], r['s_name'], r['off_n_verified']) for r in srows if r['off_n_verified'] > 1],
        'not_linked_to_official': [(r['s_split'], r['s_name']) for r in srows if not r['off_name']],
        'linked_to_gdrbench': len(glk), 'gdr_grade_dist': dist(r['gdr_grade'] for r in glk),
        'gdr_split_dist': dist(r['gdr_split'] for r in glk),
        'seg_split_x_gdr_split': dist(f"{r['s_split']}|{r['gdr_split']}" for r in glk),
        'gdr_link_inconsistent_with_official_route': [(r['s_split'], r['s_name']) for r in srows if not r['gdr_consistent_with_official_link']],
        'official_vs_gdr_grade_disagree': [(r['s_name'], r['off_grade'], r['gdr_grade']) for r in glk if r['off_name'] and r['off_grade'] != r['gdr_grade']],
        'separate_grade_file': sorted(p for p in glob.glob(os.path.join(R, 'lesion_segmentation', '**', '*'), recursive=True)
                                      if os.path.splitext(p)[1].lower() in ('.txt', '.csv', '.xls', '.xlsx', '.json')),
        'masks': strip_px(MS),
        'images_with_nonempty_mask': {t: sum(1 for r in srows if r[f'mask_{t}_px'] not in ('', 0)) for t in lesions},
        'images_without_mask_file': {t: sum(1 for r in srows if r[f'mask_{t}_px'] == '') for t in lesions},
        'folder_oddities': oddities,
        'candidates_vs_official': cand_dist(LS), 'candidates_vs_gdr': cand_dist(LSG)}
    summ['detection'] = {
        'n_xml': len(det), 'by_split': dist(k[0] for k in det),
        'same_keys_as_segmentation': set(det) == seg_keys,
        'xml_not_in_seg': sorted(f'{a}/{b}' for a, b in set(det) - seg_keys),
        'seg_not_in_xml': sorted(f'{a}/{b}' for a, b in seg_keys - set(det)),
        'filename_field_differs_from_xml_name': sum(1 for k, v in det.items() if v['filename'] and os.path.splitext(v['filename'])[0] != k[1]),
        'size_differs_from_seg_image': sum(1 for r in srows if r['det_xml'] and r['det_size_eq_image'] is False),
        'xml_with_zero_boxes': sum(1 for v in det.values() if not v['boxes']),
        'object_names': dict(box_total),
        'boxes_by_split': {sp: dict(sum((collections.Counter(v['boxes']) for k, v in det.items() if k[0] == sp), collections.Counter())) for sp in ('train', 'valid', 'test')},
        'images_with_box': {k: sum(1 for v in det.values() if v['boxes'].get(k)) for k in box_total}}
    finish(out, summ)


# ------------------------------------------------------------------ FGADR (prepared, not run)
FGADR_LESIONS = {'MA': 'Microaneurysms_Masks', 'HE': 'Hemohedge_Masks', 'EX': 'HardExudate_Masks',
                 'SE': 'SoftExudate_Masks', 'IRMA': 'IRMA_Masks', 'NV': 'Neovascularization_Masks'}


def run_fgadr(args):
    """FGADR Seg-set, expected layout (folder names overridable by flags):
      <root>/Original_Images/*.png
      <root>/<Lesion>_Masks/*.png  for the six FGADR_LESIONS folders
      <root>/DR_Seg_Grading_Label.csv  (image name, grade; no header assumed)
    Checks one-to-one correspondence with GDRBench FGADR (name + content),
    Seg-set grade vs GDRBench grade, and #masks per lesion type."""
    R = args.root
    assert R and os.path.isdir(R), 'give --root <FGADR Seg-set directory>'
    img_dir = os.path.join(R, args.fgadr_images)
    assert os.path.isdir(img_dir), f'missing {img_dir}; set --fgadr_images'
    missing = [d for d in FGADR_LESIONS.values() if not os.path.isdir(os.path.join(R, d))]
    assert not missing, f'missing mask folders {missing}; layout differs from the expected FGADR Seg-set'
    lab = sorted(glob.glob(os.path.join(R, args.fgadr_label)))
    assert len(lab) == 1, f'grade file {args.fgadr_label}: found {lab}'
    out = os.path.join(OUT, 'fgadr')
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(out, 'cache')
    summ = {'root': R, 'label_file': lab[0]}
    G = gdr_list('FGADR')
    gp = [g['abs'] for g in G]
    FG = features(gp, True, 'gdr_FGADR', cache)
    grades = {}
    for r in csv.reader(open(lab[0])):
        if len(r) >= 2 and r[1].strip().isdigit():
            grades[os.path.splitext(r[0].strip())[0]] = int(r[1])
    imgs = sorted(p for p in glob.glob(os.path.join(img_dir, '*')) if os.path.isfile(p))
    FS = features(imgs, False, 'off_seg', cache)
    gidx = collections.defaultdict(list)
    for j, g in enumerate(G):
        gidx[os.path.splitext(os.path.basename(g['gdr_path']))[0]].append(j)
    stems = [os.path.splitext(os.path.basename(p))[0] for p in imgs]
    L = link(imgs, False, gp, True, FS, FG, [gidx[s][0] if len(gidx.get(s, [])) == 1 else None for s in stems],
             dump=os.path.join(out, 'candidates_FG.csv'))
    masks = {t: sorted(glob.glob(os.path.join(R, d, '*'))) for t, d in FGADR_LESIONS.items()}
    MS = mask_stats(masks)
    rows = []
    for p, s, l in zip(imgs, stems, L):
        g = G[l['best']['ref']] if l['best'] else None
        r = {'seg_name': os.path.basename(p), 'seg_grade': grades.get(s, ''),
             'gdr_path': g['gdr_path'] if g else '', 'gdr_split': g['gdr_split'] if g else '',
             'gdr_grade': g['gdr_grade'] if g else '', **lk_cols('', l),
             'all_verified_gdr': ';'.join(G[j]['gdr_path'] for j in l['verified'])}
        for t in FGADR_LESIONS:
            f = [q for q in masks[t] if os.path.splitext(os.path.basename(q))[0] == s]
            r[f'mask_{t}_px'] = MS[t]['pixels_per_file'][f[0]] if f else ''
        rows.append(r)
    write_csv(os.path.join(out, 'segset_links.csv'), rows)
    lk = [r for r in rows if r['gdr_path']]
    hit = collections.Counter(r['gdr_path'] for r in lk)
    both = [r for r in lk if r['seg_grade'] != '']
    cm = np.zeros((5, 5), int)
    for r in both:
        cm[r['seg_grade'], r['gdr_grade']] += 1
    summ['segset'] = {'n_images': len(imgs), 'n_grade_rows': len(grades),
                      'images_without_grade_row': [r['seg_name'] for r in rows if r['seg_grade'] == ''],
                      'linked_to_gdrbench': len(lk), 'linked_to_name_candidate': sum(r['best_is_name'] for r in lk),
                      'with_more_than_one_verified_gdr': [(r['seg_name'], r['all_verified_gdr']) for r in rows if r['n_verified'] > 1],
                      'gdr_linked_more_than_once': [k for k, v in hit.items() if v > 1],
                      'gdrbench_without_seg': len(G) - len(hit),
                      'grade_agree': sum(r['seg_grade'] == r['gdr_grade'] for r in both), 'n_with_both_grades': len(both),
                      'cm_seg_rows_gdr_cols': cm.tolist(),
                      'gdr_grade_dist': dist(r['gdr_grade'] for r in lk),
                      'masks': strip_px(MS),
                      'images_with_nonempty_mask': {t: sum(1 for r in rows if r[f'mask_{t}_px'] not in ('', 0)) for t in FGADR_LESIONS},
                      'not_linked': [r['seg_name'] for r in rows if not r['gdr_path']],
                      'candidates': cand_dist(L)}
    finish(out, summ)


# ------------------------------------------------------------------
def finish(out, summ):
    summ['rule'] = {'gdr_prep': os.path.relpath(RVSIZE, REPO), 'topk_per_feature': TOPK,
                    'identical': f'orb_inl >= {INL_SAME} and mad512 <= {MAD_SAME}',
                    'same_photo_altered': f'orb_inl >= {INL_SAME}, |scale-1| <= {SCALE_TOL}, centre shift <= {SHIFT_TOL}px',
                    'same_eye_other (not linked)': f'orb_inl >= {INL_EYE} otherwise',
                    'cutoffs': 'set after the IDRiD name-pair pilot (post hoc)'}
    summ['script'] = os.path.relpath(os.path.abspath(__file__), REPO)
    summ['finished'] = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(summ, f, indent=1, default=str, ensure_ascii=False)
    print(json.dumps(summ, indent=1, default=str, ensure_ascii=False)[:30000])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=['idrid', 'ddr', 'fgadr'])
    ap.add_argument('--root', default=None, help='fgadr: Seg-set directory')
    ap.add_argument('--fgadr_images', default='Original_Images')
    ap.add_argument('--fgadr_label', default='DR_Seg_Grading_Label.csv')
    a = ap.parse_args()
    {'idrid': run_idrid, 'ddr': run_ddr, 'fgadr': run_fgadr}[a.dataset](a)
