"""tables: manuscript table supplements (copied from step1_diagnosis corrected / seeds), Retinal-Lesions EyePACS-reader audit by lesion
combination, NMC subject-field check (aggregates only). Pre-registered: results/tables/README_prereg_frozen.md.

  $E python analysis/paper_tables.py run
  $E python analysis/paper_tables.py synthetic --out <scratch>   (grades / sex values permuted)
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
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

import lib_review as R  # noqa: E402

PROJ = PROJ_ROOT
import lib_refstd as REF  # noqa: E402
import rq1_lastlayer as LL  # noqa: E402

OUT = f'{R.A}/tables'
PREREG_SHA = '9101d82daa7ba344e85d86d386d602660af89b5bb9c85ed21e52403b0b9f6f74'
SEED = 20261022
SRC = {42: f'{R.A}/step1_diagnosis/correction_20261013/diag_site_corrected.csv',
       43: f'{R.A}/seeds/diag_s43/diag_site.csv', 44: f'{R.A}/seeds/diag_s44/diag_site.csv'}
ORDER = ['APTOS', 'DEEPDR', 'IDRID', 'MESSIDOR', 'RLDR', 'DDR', 'NMC', 'FGADR']
G = dict(synthetic=False, B=2000)


def rows_of(path):
    out = []
    for r in csv.DictReader(open(path)):
        if r['backbone'] != 'resnet50' or r['head'] != 'ce' or r['model_type'] not in ('S2', 'S3'):
            continue
        if (r['target'] == 'NMC') != (r['set'] == 'main'):
            continue
        out.append(r)
    return out


def f(r, k):
    return float(r[k]) if r[k] not in ('', 'nan') else np.nan


# ------------------------------------------------------------------ task 1
def table3():
    rows = rows_of(SRC[42])
    grp = {(r['model_type'], r['target'], r['score'], r['metric']): r for r in rows if r['level'] == 'group'}
    out = []
    for mt in ('S2', 'S3'):
        for t in ORDER:
            if (mt, t, 'E', 'locked_sens') not in grp:
                continue
            ls, lp = grp[(mt, t, 'E', 'locked_sens')], grp[(mt, t, 'E', 'locked_spec')]
            rec = dict(model_type=mt, setting='multi-source lodo' if mt == 'S2' else 'pooled all6', target=t,
                       appendix='appendix (FGADR)' if t == 'FGADR' else '', n_models=int(ls['n_models']),
                       ci_type=ls['ci_type'], locked_sens=f(ls, 'estimate'), locked_sens_lo=f(ls, 'lo'),
                       locked_sens_hi=f(ls, 'hi'), locked_spec=f(lp, 'estimate'), locked_spec_lo=f(lp, 'lo'),
                       locked_spec_hi=f(lp, 'hi'))
            for sc in ('E', 'P2'):
                s = grp[(mt, t, sc, 'spec_at_sens85')]
                rec.update({f'spec85_{sc}': f(s, 'estimate'), f'spec85_{sc}_lo': f(s, 'lo'), f'spec85_{sc}_hi': f(s, 'hi'),
                            f'diagnosis_{sc}': s['category'], f'boundary_{sc}': s['boundary']})
                if int(s['n_models']) > 1:
                    n = int(s['n_models'])
                    rec[f'k_of_n_{sc}'] = (f"target met {int(f(s, 'n_model_target_met'))}/{n}, threshold problem "
                                           f"{int(f(s, 'n_model_threshold'))}/{n}, ordering problem {int(f(s, 'n_model_order'))}/{n}")
                else:
                    rec[f'k_of_n_{sc}'] = ''
            out.append(rec)
    return out


# ------------------------------------------------------------------ task 2
def boundary_rows():
    out = []
    for seed, p in SRC.items():
        rows = rows_of(p)
        grp = {(r['target'], r['metric']): r for r in rows if r['level'] == 'group' and r['model_type'] == 'S2'
               and r['score'] == 'E'}
        mod = defaultdict(list)
        for r in rows:
            if r['level'] == 'model' and r['model_type'] == 'S2' and r['score'] == 'E' and r['metric'] in ('locked_sens', 'locked_spec'):
                mod[(r['target'], r['train_site_or_heldout'])].append(r)
        for t in ORDER:
            ls, lp = grp[(t, 'locked_sens')], grp[(t, 'locked_spec')]
            bs = f(ls, 'lo') <= 0.85 <= f(ls, 'hi')
            bp = f(lp, 'lo') <= 0.825 <= f(lp, 'hi')
            which = 'sensitivity and specificity' if bs and bp else ('sensitivity' if bs else ('specificity' if bp else ''))
            k = 0
            models = [v for (tt, _), v in mod.items() if tt == t]
            for v in models:
                d = {r['metric']: r for r in v}
                k += (f(d['locked_sens'], 'lo') <= 0.85 <= f(d['locked_sens'], 'hi')) or \
                     (f(d['locked_spec'], 'lo') <= 0.825 <= f(d['locked_spec'], 'hi'))
            out.append(dict(seed=seed, target=t, appendix='appendix (FGADR)' if t == 'FGADR' else '',
                            n_models=int(ls['n_models']), locked_sens=f(ls, 'estimate'), locked_sens_lo=f(ls, 'lo'),
                            locked_sens_hi=f(ls, 'hi'), locked_spec=f(lp, 'estimate'), locked_spec_lo=f(lp, 'lo'),
                            locked_spec_hi=f(lp, 'hi'), diagnosis_E=grp[(t, 'spec_at_sens85')]['category'],
                            target_boundary='target-met boundary' if which else '', boundary_on=which,
                            n_models_boundary=f'{k}/{len(models)}' if len(models) > 1 else ''))
    return out


# ------------------------------------------------------------------ task 3
def rl_audit():
    paths, C, E = REF.rldr_grades()
    cats = LL.lesion_cats('RLDR', paths)
    if G['synthetic']:
        rng = np.random.default_rng(1)
        E = rng.permutation(E)
    n = len(C)
    W = np.vstack([np.ones((1, n))] + [np.bincount(r, minlength=n)[None, :] for r in
                                       np.random.default_rng([SEED, 31]).integers(0, n, (G['B'], n))]).astype(float)
    cpos, epos = C >= 2, E >= 2
    groups = []
    small = np.zeros(n, bool)
    for c, name in enumerate(R.NMCA.CATS):
        m = cats == c
        if m.sum() >= 20:
            groups.append((name, m))
        else:
            small |= m
    groups.append(('other (profiles with < 20 images merged)', small))
    groups.append(('all', np.ones(n, bool)))
    out = []
    for name, m in groups:
        rec = dict(combination=name, n_images=int(m.sum()), n_consensus_pos=int((m & cpos).sum()),
                   n_consensus_neg=int((m & ~cpos).sum()),
                   merged_categories='; '.join(R.NMCA.CATS[c] for c in range(len(R.NMCA.CATS))
                                               if 0 < (cats == c).sum() < 20) if name.startswith('other (profiles with < 20') else '')
        for key, sub in (('consensus_refer_rate', None), ('eyepacs_refer_rate', None),
                         ('eyepacs_refer_in_consensus_pos', cpos), ('eyepacs_refer_in_consensus_neg', ~cpos)):
            mm = m if sub is None else (m & sub)
            val = cpos if key == 'consensus_refer_rate' else epos
            if mm.sum() == 0:
                rec.update({key: np.nan, f'{key}_lo': np.nan, f'{key}_hi': np.nan})
                continue
            with np.errstate(invalid='ignore', divide='ignore'):
                v = (W[:, mm] * val[mm]).sum(1) / W[:, mm].sum(1)
            lo, hi = R.ci(v[1:])
            rec.update({key: float(v[0]), f'{key}_lo': lo, f'{key}_hi': hi})
        out.append(rec)
    return out, int((cats == -1).sum())


# ------------------------------------------------------------------ task 4
def col_kind(vals):
    """Composition of the non-empty values by type (values themselves are not written)."""
    def one(x):
        if x in ('M', 'F'):
            return 'M/F'
        if re.fullmatch(r'(\d+\.)+', x) or re.fullmatch(r'\d+(,\d+)*', x) and len(x) <= 2:
            return 'code list'
        if re.fullmatch(r'[0-9A-Fa-f]{6}', x):
            return '6-digit hex (patient pseudonym format)'
        if x.isdigit():
            return 'number'
        return 'other text'
    c = Counter(one(x.strip()) for x in vals if x.strip())
    return ' · '.join(f'{k} {v:,}' for k, v in c.most_common()) if c else 'empty'


def nmc_fields():
    out = []
    hdr = next(csv.reader(open(os.path.join(R.NMC.RAW, 'final_label.csv'), encoding='utf-8-sig')))
    out.append(dict(source='final_label.csv', column='header', n_rows='', n_nonempty='', kind='column names: ' + ', '.join(
        h if h else '(empty name: row number)' for h in hdr)))
    tx = {}
    for d in ('nmc_label', 'images'):
        files = sorted(glob.glob(os.path.join(R.NMC.RAW, d, '*.txt')))
        rows = []
        for p in files:
            for line in open(p, encoding='utf-8', errors='replace'):
                line = line.rstrip('\r\n')
                if line.strip():
                    rows.append(line.split('\t'))
        tx[d] = rows
        ncol = max(len(r) for r in rows)
        for i in range(ncol):
            vals = [r[i] if i < len(r) else '' for r in rows]
            out.append(dict(source=f'{d}/*.txt ({len(files)} files)', column=i, n_rows=len(rows),
                            n_nonempty=sum(bool(v.strip()) for v in vals), kind=col_kind(vals)))
    jpgs = sorted(glob.glob(os.path.join(R.NMC.RAW, 'images', '*.jpg')))
    samp = [jpgs[i] for i in np.random.default_rng([SEED, 41]).choice(len(jpgs), 200, replace=False)]
    nex = sum(len(Image.open(p).getexif()) > 0 for p in samp)
    out.append(dict(source='images/*.jpg EXIF (200 random)', column='EXIF', n_rows=200, n_nonempty=nex,
                    kind='EXIF tags present' if nex else 'none'))
    return out, tx


def nmc_subjects(tx):
    data, sd = R.nmc_set(G['B'])
    img_ser, _ = R.NMC.serials()
    inv = {v: k for k, v in img_ser.items()}
    sex = defaultdict(set)
    for d, rows in tx.items():
        for t in rows:
            if len(t) > 6 and t[6].strip() in ('M', 'F'):
                sex[f'{t[1]}-{t[0]}.jpg'].add(t[6].strip())
    ids = data['image_id'][sd['idx']]
    pats = sd['pats']
    img_val = []
    for i in ids:
        s = sex.get(inv[i], set())
        img_val.append(next(iter(s)) if len(s) == 1 else ('mixed' if len(s) > 1 else 'none'))
    img_val = np.array(img_val)
    if G['synthetic']:
        img_val = np.random.default_rng(2).permutation(img_val)
    pv = {}
    for p in sorted(set(pats)):
        v = set(img_val[pats == p]) - {'none'}
        pv[p] = next(iter(v)) if len(v) == 1 else ('mixed' if len(v) > 1 else 'none')
    out = []
    ci = Counter(img_val.tolist())
    cp = Counter(pv.values())
    for k in ('F', 'M', 'mixed', 'none'):
        out.append(dict(item='sex', value={'F': 'F', 'M': 'M'}.get(k, k), n_patients=cp.get(k, 0),
                        pct_patients=cp.get(k, 0) / len(pv), n_images=ci.get(k, 0), pct_images=ci.get(k, 0) / len(img_val)))
    for item in ('age', 'exam type (mydriatic / non-mydriatic)', 'year taken'):
        out.append(dict(item=item, value='no field', n_patients='', pct_patients='', n_images='', pct_images=''))
    out.append(dict(item='set', value='main', n_patients=len(pv), pct_patients='', n_images=len(img_val), pct_images=''))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    R.check_env()
    R.prereg_ok(OUT, PREREG_SHA)
    if a.stage == 'synthetic':
        assert not a.out.startswith(R.A)
        G.update(synthetic=True, B=200)
    else:
        assert a.out == OUT
        lock = os.path.join(OUT, 'ran.json')
        assert not os.path.exists(lock)
        json.dump(dict(start=R.NMC.now(), prereg_sha256=PREREG_SHA), open(lock, 'w'))
    os.makedirs(a.out, exist_ok=True)
    t0 = R.NMC.now()
    R.NMC.write_csv(os.path.join(a.out, 'table3.csv'), table3())
    R.NMC.write_csv(os.path.join(a.out, 'boundary_seeds.csv'), boundary_rows())
    au, n_nolesion = rl_audit()
    R.NMC.write_csv(os.path.join(a.out, 'rl_audit.csv'), au)
    fl, tx = nmc_fields()
    R.NMC.write_csv(os.path.join(a.out, 'nmc_fields.csv'), fl)
    R.NMC.write_csv(os.path.join(a.out, 'nmc_subjects.csv'), nmc_subjects(tx))
    json.dump(dict(start=t0, end=R.NMC.now(), prereg_sha256=PREREG_SHA, synthetic=G['synthetic'], B=G['B'],
                   script_sha256=R.NMC.sha(os.path.abspath(__file__)), rl_images_without_lesion_category=n_nolesion,
                   sources={str(k): v for k, v in SRC.items()}),
              open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1, ensure_ascii=False)
    print('done')


if __name__ == '__main__':
    main()
