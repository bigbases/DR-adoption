"""Values of the print-size figures (main text Figs. 2, 4, 5, 6 and 7, Supplementary Figs. 2 and 3), taken from the
result files of the analyses (see README, Reproducing the tables and figures). Writes one CSV per figure:

  python figures/print/build_values.py [out_dir]      (default $DR_OUT/figures/print_values)

The CSVs that drew the published figures are in figures/print/values/.
"""
import csv
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DR_OUT = os.environ.get('DR_OUT', os.path.join(os.environ.get('DR_PROJ', REPO), 'outputs'))
R = os.environ.get('DR_RESULTS', os.path.join(DR_OUT, 'results'))
CAT = {'target met': 'met', 'threshold problem': 'thr', 'ordering problem': 'ord'}
POOLED = 'public sites pooled (GDRBench without FGADR + DDR)'
SIZE = {'k5': '5', 'k10': '10', 'k20': '20', 'k50': '50', 'k100': '100', 'half': 'half'}
CFG = [('s42', 'resnet50', 'step1_diagnosis/correction_20261013/diag_site_corrected.csv'),
       ('s43', 'resnet50', 'seeds/diag_s43/diag_site.csv'), ('s44', 'resnet50', 'seeds/diag_s44/diag_site.csv'),
       ('vit', 'vit', 'step1_diagnosis/correction_20261013/diag_site_corrected.csv'),
       ('ret', 'retfound', 'step1_diagnosis/correction_20261013/diag_site_corrected.csv')]
NMC_FILE = 'step1_diagnosis/diag_site.csv'      # NMC rows of the main / ViT / RETFound configurations
SITES = [('APTOS', 'APTOS', 'S2', 'lodo mean', '-'), ('DeepDR', 'DEEPDR', 'S2', 'lodo mean', '-'),
         ('IDRiD', 'IDRID', 'S2', 'lodo mean', '-'), ('Messidor-2', 'MESSIDOR', 'S2', 'lodo mean', '-'),
         ('Retinal-Lesions', 'RLDR', 'S2', 'lodo mean', '-'), ('FGADR', 'FGADR', 'S2', 'lodo mean', '-'),
         ('DDR', 'DDR', 'S2', 'lodo mean', '-'), ('NMC', 'NMC', 'S2', 'lodo mean', 'main'),
         ('DDR, pooled model', 'DDR', 'S3', 'all6', '-'), ('NMC, pooled model', 'NMC', 'S3', 'all6', 'main'),
         ('NMC without MA-free', 'NMC', 'S2', 'lodo mean', 'sens3')]
PROFILES = [('no lesion (stage 0)', 'No DR lesion'), ('MA only', 'MA only'), ('haemorrhage only', 'Haemorrhage only'),
            ('exudate only', 'Exudate only'), ('CWS only', 'Cotton-wool spot only'),
            ('MA + haemorrhage only', 'MA + haemorrhage only'), ('other (MA + exudate or one CWS type)', 'MA + exudate or CWS'),
            ('>=2 referable lesion types (1, 3, 4)', '>=2 referable lesion types'), ('PDR signs (5, 6)', 'PDR signs')]
METHOD = [('locked', 'external'), ('lastlayer_lastlayer', 'last_layer'), ('finetune_random', 'full_fine_tuning')]
LES = [('MA', 'Microaneurysm'), ('HE', 'Haemorrhage'), ('EX', 'Hard exudate'), ('CWS', 'Cotton-wool spot')]
FEATS = ([(f'pres_{k}', f'{n} presence') for k, n in LES] + [(f'cnt_{k}', f'{n} count') for k, n in LES]
         + [(f'area_{k}', f'{n} area') for k, n in LES]
         + [('area_NV', 'Neovascularization area'), ('area_FP', 'Fibrous proliferation area')])


def r4(x):
    return round(float(x), 4)


def one(d, what):
    assert len(d) == 1, (what, len(d))
    return d.iloc[0]


def fig2():
    rows = []
    for cfg, bb, path in CFG:
        d = pd.read_csv(os.path.join(R, path), dtype=str)
        n = pd.read_csv(os.path.join(R, NMC_FILE), dtype=str) if cfg in ('s42', 'vit', 'ret') else d
        for site, tgt, mt, model, st in SITES:
            src = n if tgt == 'NMC' else d
            for sc, lab in (('E', 's'), ('P2', 'P2')):
                q = src[(src.metric == 'spec_at_sens85') & (src.level == 'group') & (src['head'] == 'ce')
                        & (src.backbone == bb) & (src.model_type == mt) & (src.train_site_or_heldout == model)
                        & (src.target == tgt) & (src.set == st) & (src.score == sc)]
                if len(q) == 0 and st == 'sens3':
                    continue        # the sensitivity set was not analysed for this configuration (drawn as '-')
                q = one(q, (cfg, site, sc))
                rows.append(dict(site=site, config=cfg, score=lab, est=r4(q.estimate), lo=r4(q.lo), hi=r4(q.hi),
                                 diagnosis=CAT[q.category], open=q.boundary == 'True'))
    return rows


def fig4():
    d = pd.read_csv(os.path.join(R, 'finetune', 'finetune_results.csv'))
    d = d[d.metric == 'spec85']
    sites = [('APTOS', 'model', '20260901_GDRNet_ce_resnet50_lodo-APTOS', 'APTOS'),
             ('Retinal-Lesions', 'model', '20260901_GDRNet_ce_resnet50_lodo-RLDR', 'RLDR'),
             ('DDR', 'group', 'lodo mean of 6', 'DDR'), ('NMC', 'group', 'lodo mean of 6', 'NMC'),
             ('NMC, pooled model', 'model', '20260909_GDRNet_ce_resnet50_all6', 'NMC')]
    rows = []
    for site, lv, model, tgt in sites:
        for meth, lab in METHOD:
            q = one(d[(d.level == lv) & (d.model == model) & (d.target == tgt) & (d.method == meth)], (site, meth))
            rows.append(dict(site=site, model=lab, estimate=r4(q.estimate), lo=r4(q.lo), hi=r4(q.hi)))
    return rows


def fig5():
    e = pd.read_csv(os.path.join(R, 'label_amount', 'task1_curve.csv'))
    e = e[e.score == 'E']
    rows = []
    for cell in ('seed43', 'seed44', 'vit', 'retfound', 'main'):
        for sz, lab in SIZE.items():
            q = one(e[(e.cell == cell) & (e.group == POOLED) & (e['size'] == sz)], (cell, sz))
            ci = cell == 'main'
            rows.append(dict(panel='a', series=cell, size=lab, estimate=r4(q.agree_bacc),
                             lo=r4(q.agree_bacc_lo) if ci else '', hi=r4(q.agree_bacc_hi) if ci else ''))
    for series, grp, col in (('public_reachable', POOLED, 'agree_spec'), ('public_ordering', POOLED, 'agree_sens'),
                             ('nmc_ordering', 'NMC', 'agree_sens')):
        for sz, lab in SIZE.items():
            q = one(e[(e.cell == 'main') & (e.group == grp) & (e['size'] == sz)], (series, sz))
            rows.append(dict(panel='b', series=series, size=lab, estimate=r4(q[col]), lo=r4(q[col + '_lo']), hi=r4(q[col + '_hi'])))
    return rows


CATS = ['PDR signs (5, 6)', 'no lesion (stage 0)', 'MA only', 'haemorrhage only', 'exudate only', 'CWS only',
        'MA + haemorrhage only', '>=2 referable lesion types (1, 3, 4)', 'other (MA + exudate or one CWS type)']


def fig6():
    """Profiles with fewer than 20 images at the site (all labelled images) are left out, as in the figure."""
    d = pd.read_csv(os.path.join(R, 'finetune', 'finetune_lesion_profile.csv'))
    sites = [('NMC', 'group', 'lodo mean of 6', 'NMC', 'NMC__lodo-FGADR__u0.npz'),
             ('Retinal-Lesions', 'model', '20260901_GDRNet_ce_resnet50_lodo-RLDR', 'RLDR', 'RLDR__lodo-RLDR__u0.npz')]
    rows = []
    for site, lv, model, tgt, ufile in sites:
        cat = np.load(os.path.join(R, 'finetune', 'units', ufile), allow_pickle=True)['cat']
        n = {c: int((cat == i).sum()) for i, c in enumerate(CATS)}
        for prof, lab in PROFILES:
            if n[prof] < 20:
                continue
            for meth, mlab in METHOD:
                q = one(d[(d.level == lv) & (d.model == model) & (d.target == tgt) & (d.method == meth) & (d.metric == prof)],
                        (site, prof, meth))
                rows.append(dict(site=site, profile=lab, model=mlab, estimate=r4(q.estimate), lo=r4(q.lo), hi=r4(q.hi)))
    return rows


def fig7():
    t = pd.read_csv(os.path.join(R, 'reference_standard', 'task1', 'delta_tau.csv'), dtype={'k': str})
    t = t[(t.link == 'logistic') & (t.model == 'H1eq')]
    p = pd.read_csv(os.path.join(R, 'reference_standard', 'task1', 'profile_ratio.csv'))
    p = p[p.link == 'logistic']
    rows = []
    for k, lab in enumerate(['0|1', '1|2', '2|3', '3|4'], 1):
        q = one(t[t.k == str(k)], k)
        rows.append(dict(threshold=lab, estimate=r4(q.point), lo=r4(q.lo95), hi=r4(q.hi95),
                         band_lo=r4(p[f'dtau{k}'].min()), band_hi=r4(p[f'dtau{k}'].max())))
    return rows


def fig7_crosstab():
    lines = [l for l in open(os.path.join(R, 'reference_standard', 'task1', 'table_CxE.csv')) if l.strip() and not l.startswith('#')]
    return [dict(consensus=i, **{f'E{j}': int(v) for j, v in enumerate(l.strip().split(','))}) for i, l in enumerate(lines)]


def supp_fig3():
    a = pd.read_csv(os.path.join(R, 'per_image_lesion', 'task2', 'reader_coefs.csv'))
    a = a[a.version == 'gt0']
    b = pd.read_csv(os.path.join(R, 'public_sites', 'task6', 'fig2_tracking.csv'))
    b = b[(b.variant == 'gt0') & (b.backbone == 'resnet50') & (b['head'] == 'ce') & (b.target == 'Retinal-Lesions') & (b.method == 'score')]
    sel = {'external': (b.model_type == 'S2') & (b.level == 'model') & (b.train_site_or_heldout == 'lodo-RLDR'),
           'single_source': (b.model_type == 'S1') & (b.level == 'cell') & (b.train_site_or_heldout == 'APTOS;DEEPDR;IDRID;MESSIDOR')}
    rows = []
    for lab in ('consensus', 'eyepacs'):
        for f, name in FEATS:
            q = one(a[(a.label == lab) & (a.feature == f)], (lab, f))
            rows.append(dict(panel='a', series=lab, feature=name, estimate=r4(q.beta_std), lo=r4(q.lo95), hi=r4(q.hi95)))
    for key, m in sel.items():
        for f, name in FEATS:
            q = one(b[m & (b.metric == f)], (key, f))
            rows.append(dict(panel='b', series=key, feature=name, estimate=r4(q.estimate), lo=r4(q.lo), hi=r4(q.hi)))
    return rows


def write(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(out):
    os.makedirs(out, exist_ok=True)
    for name, fn in (('fig2_diagnosis_by_site', fig2), ('fig4', fig4), ('fig5', fig5), ('fig6_lesion_profile', fig6),
                     ('fig7', fig7), ('fig7_crosstab', fig7_crosstab), ('supp_fig3', supp_fig3)):
        try:
            write(os.path.join(out, name + '.csv'), fn())
            print('wrote', name)
        except FileNotFoundError as e:
            print('skipped', name, '(missing', os.path.relpath(e.filename, R) + ')')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(DR_OUT, 'figures', 'print_values'))
