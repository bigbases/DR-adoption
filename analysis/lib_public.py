"""public_sites_v1 shared helpers: pre-registration / lock checks, job list from config_models_resnet50_vit.json, data loading
(GDRBench targets, DDR / DDRs) in the canonical image order with the pre-registered exclusions, and the
bootstrap pieces (image weights, unit counts, split-inclusive reduction).

Seeds depend only on (set code, dom_idx, split, label, draw); nothing depends on the order of the model list.
Nothing here writes results; the stage scripts do.
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = PROJ_ROOT
import lib_deploy as DEP  # noqa: E402  (unchanged; imports per_image_lesion R and the recal_benchmark modules unchanged)

R, B = DEP.R, DEP.B
FC, FCE, PDB, WT = R.FC, R.FCE, R.PDB, R.WT
SSD = DR_OUT
OUT = os.path.join(SSD, 'results', 'public_sites_v1')
PREREG = os.path.join(OUT, 'README_prereg_frozen.md')
PREREG_SHA = 'ae6cd003cc4f9b94483094140f9cfc7b8fa8f757b1e6d45230f559f6a7a0b4bc'
CFG_DEFAULT = os.path.join(HERE, 'config_models_resnet50_vit.json')
GDR = os.path.join(PROJ, 'datasets', 'GDRBench')
GDR_IMG = os.path.join(GDR, 'images') + '/'
per_image_lesion = os.path.join(SSD, 'results', 'per_image_lesion')
deploy_lesion = os.path.join(SSD, 'results', 'deploy_lesion')
DDR_SPLIT = os.path.join(deploy_lesion, 'task5', 'ddr_split.csv')
IDRID_EXCL = os.path.join(deploy_lesion, 'task5', 'idrid_exclusions.csv')
DDR_FEATURES = os.path.join(deploy_lesion, 'task5', 'features.csv')
INPUT_SHA = {DDR_SPLIT: 'e96b48f95f8cedef77fd4743d2ee64b2772fdfc90944c132ec839e5a54e67f1d',
             IDRID_EXCL: '60aa39f408bb505b02f6c7edff5c0fe0a287cf29fc2d62dab85aae8b24ec7f71',
             DDR_FEATURES: '0c2fdd7fe27d915ae9e961ad33cac69dab32ebb50f8ec26421ba3863319099a3'}
K = 5
KS = B.KS
N_SPLIT, N_DRAW_GDR, N_DRAW_DDR = B.N_SPLIT, B.N_DRAW, 20
N_BOOT = 2000
IMG_SEED, UNIT_SEED, FOLD_SEED, AUX_SEED = 20260930, 20260931, 20260932, 20260933
LABELS = ['none', 'k1', 'k5', 'k10', 'k20', 'half']
LIDX = {l: i for i, l in enumerate(LABELS)}
LF = ['M0', 'M1', 'M1q']
LAB = {'ce': ['M2', 'M3', 'M4', 'M5', 'M4b', 'M5b'], 'coral': ['M2', 'M3', 'M4', 'M4b']}
PROB = ['M5', 'M5b']
DDR_T = ('DDR', 'DDRs')
JOBF = ['setting', 'backbone', 'head', 'source', 'target']

G = dict(synthetic_loader=None)   # test runs replace data loading with random data


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S %Z')


def check_prereg():
    assert sha(PREREG) == PREREG_SHA, 'pre-registration file changed'


def check_inputs():
    for p, h in INPUT_SHA.items():
        assert rel_sha(p) == h, f'input changed: {p}'


def rel_sha(p):
    """sha256 with absolute path prefixes (up to datasets_raw/, datasets/ or GDRBench/) removed."""
    import re
    t = re.sub(rb'[^,\s"]*/(datasets_raw|datasets|GDRBench)/', rb'<ROOT>/\1/', open(p, 'rb').read())
    return hashlib.sha256(t).hexdigest()


def take_lock(folder, name='ran.json', synthetic=False):
    os.makedirs(folder, exist_ok=True)
    if synthetic:
        return
    p = os.path.join(folder, name)
    assert not os.path.exists(p), f'{p} exists: this stage already ran once (pre-registered single run)'
    json.dump(dict(start=now(), prereg_sha256=PREREG_SHA), open(p, 'w'))


def write_csv(path, rows, keys=None):
    keys = list(dict.fromkeys(keys or [k for r in rows for k in r]))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(p):
    return list(csv.DictReader(open(p)))


def jkey(job):
    return '__'.join(job)


def pct(a):
    return DEP.pct(a)


# ------------------------------------------------------------------ jobs
def expand(cfg):
    """-> list of dict(job=(setting, backbone, head, source, target), entry=i). Order is irrelevant for seeds."""
    jobs = []
    for ei, e in enumerate(cfg['models']):
        if e['loader'] == 'single_source':
            for bb in e['backbones']:
                for hd in e['heads']:
                    for src in e['sources']:
                        tg = [t for t in cfg['gdr_targets'] if t != src] + (list(DDR_T) if e.get('ddr') else [])
                        jobs += [dict(job=('S1', bb, hd, src, t), entry=ei) for t in tg]
        elif e['setting'] == 'S2':
            for t in e['targets']:
                tg = [t] + (list(DDR_T) if e.get('ddr') else [])
                jobs += [dict(job=('S2', e['backbone'], e['head'], e['source'].format(t=t), x), entry=ei, held=t)
                         for x in tg]
        else:   # S3: crossval targets (seen) + DDR (unseen)
            tg = list(e['targets']) + (list(DDR_T) if e.get('ddr') else [])
            jobs += [dict(job=('S3', e['backbone'], e['head'], e['source'], t), entry=ei) for t in tg]
    keys = [jkey(j['job']) for j in jobs]
    assert len(keys) == len(set(keys))
    return jobs


def load_config(path):
    cfg = json.loads(open(path).read().replace('$DR_OUT', DR_OUT))
    assert cfg['domains'][:6] == B.DOMS and cfg['domains'][6:] == list(DDR_T), 'domain order changed'
    return cfg


def set_code(job):
    return 1 if job[0] == 'S3' and job[4] not in DDR_T else 0


def dom_idx(cfg, job):
    return cfg['domains'].index(job[4])


def run_id(e, job, held=None):
    s, bb, hd, src, t = job
    if e['loader'] == 'single_source':
        return e['run'][hd].format(bb=bb, src=src)
    if s == 'S2':
        return e['run'].format(t=held)
    return e['run']


# ------------------------------------------------------------------ target image sets
def split_rel(t, parts=('train', 'crossval')):
    rel, ys = [], []
    for part in parts:
        for l in open(os.path.join(GDR, 'splits', f'{t}_{part}.txt')):
            if l.strip():
                p, y = l.split()
                rel.append(p)
                ys.append(int(y))
    return np.array(rel), np.array(ys)


def ddr_set(t):
    """DDR: use == main; DDRs: main + sensitivity_only; ddr_split.csv row order. -> rel, y, is_cal"""
    rows = [r for r in read_csv(DDR_SPLIT) if r['use'] == 'main' or (t == 'DDRs' and r['use'] == 'sensitivity_only')]
    return (np.array([r['gdr_path'] for r in rows]), np.array([int(r['gdr_grade']) for r in rows]),
            np.array([r['ddr_split'] == 'cal' for r in rows]))


def idrid_excluded():
    return {r['gdr_path'] for r in read_csv(IDRID_EXCL) if r['exclude_all_analyses'] == 'True'}


def rel_of(p):
    # stored per-image files keep the absolute image paths of the machine that wrote them (release: any root)
    p = str(p)
    if p.startswith(GDR_IMG):
        return p[len(GDR_IMG):]
    i = p.find('/GDRBench/images/')
    assert i >= 0, p
    return p[i + len('/GDRBench/images/'):]


def reorder(src_rel, dst_rel):
    pos = {r: i for i, r in enumerate(src_rel)}
    assert len(pos) == len(src_rel)
    idx = np.array([pos[r] for r in dst_rel])
    return idx


def _backbones_head(f, X, lg, idx):
    """Head from an backbones file; logits reproduced (1e-3) and 'expected' rechecked (1e-4). idx: file -> canonical rows."""
    if str(f['head']) == 'coral':
        w, b = f['w'].astype(np.float64).ravel(), f['biases'].astype(np.float64)
        assert np.abs((X.astype(np.float64) @ w)[:, None] + b[None, :] - lg).max() < 1e-3
        ex = B.coral_probs(lg) @ np.arange(K)
        h = dict(head='coral', w=w, b=b)
    else:
        W, b = f['W'], f['b']
        assert np.abs(X.astype(np.float64) @ W.T + b - lg).max() < 1e-3
        ex = B.softmax(lg.astype(np.float64)) @ np.arange(K)
        h = dict(head='ce', W=W, b=b)
    return h, float(np.abs(ex - f['expected'][idx].astype(np.float64)).max())


def load(cfg, jd):
    """-> d with full (pre-exclusion) arrays in canonical order + keep mask + checks dict."""
    if G['synthetic_loader'] is not None:
        return G['synthetic_loader'](cfg, jd)
    s, bb, hd, src, t = jd['job']
    e = cfg['models'][jd['entry']]
    rid = run_id(e, jd['job'], jd.get('held'))
    chk = dict(run=rid)
    if t in DDR_T:
        p = os.path.join(cfg['backbones'], rid, 'DDR.npz')
        f = np.load(p)
        rel, y, is_cal = ddr_set(t)
        idx = reorder([rel_of(q) for q in f['images']], rel)
        X, lg = f['feats'][idx], f['logits'][idx]
        assert np.array_equal(f['labels'][idx].astype(int), y), 'DDR label != gdr_grade'
        h, exd = _backbones_head(f, X, lg, idx)
        assert exd < 1e-4, ('backbones expected', exd)
        assert h['head'] == hd
        chk.update(file=p, backbones_expected_maxdiff=exd, checkpoint=str(f['checkpoint']))
        ref = _gdr_head(cfg, e, jd, rid)       # head must equal the one used on GDRBench
        for k in ref:
            assert np.array_equal(np.asarray(ref[k], np.float64).ravel(), np.asarray(h[k], np.float64).ravel()), k
        chk['head_equals_gdrbench_head'] = True
        d = dict(y=y, X=X, logits=lg, **h, set='full', run=rid, rel=rel, is_cal=is_cal,
                 keep=np.ones(len(y), bool))
        return d, chk
    L = e['loader']
    if L == 'single_source':
        f = np.load(os.path.join(SSD, 'runs', rid, 'all_domains.npz'))
        m = f['domains'] == [str(n) for n in f['domain_names']].index(t)
        X, lg, y = f['feats'][m], f['logits'][m], f['labels'][m].astype(int)
        rel, ys = split_rel(t)
        assert np.array_equal(ys, y), 'split-file order != npz order'
        h = _gdr_head(cfg, e, jd, rid)
        if hd == 'coral':
            assert np.abs((X.astype(np.float64) @ h['w'])[:, None] + h['b'][None, :] - lg).max() < 1e-3
        else:
            assert np.abs(X.astype(np.float64) @ h['W'].T + h['b'] - lg).max() < 1e-3
        d = dict(y=y, X=X, logits=lg, head=hd, **{k: v for k, v in h.items()}, set='full', run=rid, rel=rel)
        chk['file'] = os.path.join(SSD, 'runs', rid, 'all_domains.npz')
    elif L == 'target_outputs_npz':
        p = e['path'].format(run=rid)
        f = np.load(p)
        rel, ys = split_rel(t)
        assert np.array_equal(np.array([rel_of(q) for q in f['images']]), rel), 'multisource order != split order'
        assert np.array_equal(f['labels'].astype(int), ys)
        d = dict(y=ys, X=f['feats'], logits=f['logits'], head='ce', W=f['W'], b=f['b'], set='full', run=rid, rel=rel)
        chk['file'] = p
    elif L == 'all6_crossval_npz':
        f = np.load(e['path'])
        rel, ys = split_rel(t, ('crossval',))
        assert np.array_equal(np.array([rel_of(q) for q in f[f'{t}/crossval/images']]), rel), 'pooled order'
        assert np.array_equal(f[f'{t}/crossval/labels'].astype(int), ys)
        d = dict(y=ys, X=f[f'{t}/crossval/feats'], logits=f[f'{t}/crossval/logits'], head='ce', W=f['W'],
                 b=f['b'], set='crossval', run=e['pooled_run'], rel=rel)
        chk['file'] = e['path']
    elif L == 'backbones_outputs':
        p = os.path.join(cfg['backbones'], rid, f'{t}.npz')
        f = np.load(p)
        parts = ('train', 'crossval') if e['set'] == 'full' else ('crossval',)
        rel, ys = split_rel(t, parts)
        frel = np.array([rel_of(q) for q in f['images']])
        if e['set'] == 'crossval':
            sel = np.array([str(x) == 'crossval' for x in f['split']])
            assert set(frel[sel]) == set(rel)
        idx = reorder(frel, rel)
        X, lg = f['feats'][idx], f['logits'][idx]
        assert np.array_equal(f['labels'][idx].astype(int), ys)
        h, exd = _backbones_head(f, X, lg, idx)
        assert exd < 1e-4, ('backbones expected', exd)
        d = dict(y=ys, X=X, logits=lg, **h, set=e['set'], run=rid, rel=rel)
        chk.update(file=p, backbones_expected_maxdiff=exd, checkpoint=str(f['checkpoint']))
    else:
        raise ValueError(L)
    ex = idrid_excluded()
    d['keep'] = ~np.isin(d['rel'], list(ex))
    nx = int((~d['keep']).sum())
    if t == 'IDRID':
        assert nx == (6 if d['set'] == 'full' else 1), ('IDRiD exclusions', nx)
    else:
        assert nx == 0
    chk['n_excluded'] = nx
    return d, chk


def _gdr_head(cfg, e, jd, rid):
    """Head used for the GDRBench targets of this model (for the DDR equality check)."""
    s, bb, hd, src, t = jd['job']
    L = e['loader']
    if L == 'single_source':
        hw = B.load_torch(os.path.join(SSD, 'runs', rid, e['head_ckpt'][hd] + '_head.pth'))
        if hd == 'coral':
            return dict(w=hw['fc.weight'].astype(np.float64).ravel(), b=hw['biases'].astype(np.float64))
        return dict(W=hw['weight'], b=hw['bias'])
    if L == 'target_outputs_npz':
        f = np.load(e['path'].format(run=rid))
        return dict(W=f['W'], b=f['b'])
    if L == 'all6_crossval_npz':
        f = np.load(e['path'])
        return dict(W=f['W'], b=f['b'])
    held = jd.get('held') or 'APTOS'
    f = np.load(os.path.join(cfg['backbones'], rid, f'{held}.npz'))
    if str(f['head']) == 'coral':
        return dict(w=f['w'].astype(np.float64).ravel(), b=f['biases'].astype(np.float64))
    return dict(W=f['W'], b=f['b'])


# ------------------------------------------------------------------ units and bootstrap
def lsets_of(meta):
    return [(a, int(b)) for a, b in (s.split(':') for s in meta['lsets'])]


def units(meta, label):
    """Units of a label: list of (rep, li) (li = None for label-free 'none')."""
    R_ = meta['n_split']
    if label == 'none':
        return [(r, None) for r in range(R_)]
    ls = lsets_of(meta)
    return [(r, li) for r in range(R_) for li, (lb, dr) in enumerate(ls) if lb == label]


def img_weights(meta):
    """Row 0 = ones (point); rows 1.. = per_image_lesion multinomial weights, seed [20260930, code, dom_idx]."""
    return DEP.boot_weights(meta)


def unit_counts(n_units, code, di, label):
    rng = np.random.default_rng([UNIT_SEED, code, di, LIDX[label]])
    c = rng.multinomial(n_units, np.full(n_units, 1.0 / n_units), size=N_BOOT).astype(np.float64)
    return np.vstack([np.ones((1, n_units)), c])


def reduce_units(M, c):
    """M (U, B+1) unit values per replicate, c (B+1, U) unit counts -> (B+1,) count-weighted mean over
    units with a finite value in that replicate."""
    V = M.T
    ok = np.isfinite(V)
    den = (c * ok).sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (c * np.where(ok, V, 0)).sum(1) / den, np.nan)


def both_ci(M, meta, label):
    """-> (split-inclusive reps, image-only reps), each (B+1,)."""
    c = unit_counts(M.shape[0], meta['set_code'], meta['dom_idx'], label)
    return reduce_units(M, c), reduce_units(M, np.ones_like(c))


def labelled_items(z, meta, rep, li):
    lb, dr = lsets_of(meta)[li]
    if lb == 'half':
        return np.where(z['cal_mask'][rep])[0]
    it = z[f'shots_{lb}'][rep, dr]
    return it[it >= 0]


def p2(P):
    return P[..., 2:].astype(np.float64).sum(-1)


def verdict_gain(lo, hi):
    return 'recalibration gain' if lo > 0 else 'recalibration loss' if hi < 0 else 'difference unclear'


def summary_group(job):
    """Main-text grouping of a target: GDRBench (FGADR flag separate), DDR, DDRs."""
    t = job[4]
    if t in DDR_T:
        return t
    if job[0] == 'S3':
        return 'GDRBench_seen'
    return 'GDRBench'
