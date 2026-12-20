"""Step 1 rule check (post hoc, from saved results only, no plan): (1) Spec85 and diagnosis of every multi-source and
pooled model at DDR and NMC, and (2) the diagnosis of every site under the prespecified rules of main text Table 2 only,
next to the borderline marks that the post hoc rules add.
Reads step1_diagnosis (corrected public rows, original NMC rows) and seeds (43, 44); writes step1_diagnosis/rule_check/.

  python analysis/step1_rule_check.py
"""
import os as _os  # paths: see README, section Paths
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
import collections
import csv
import os

R = os.environ.get('DR_RESULTS', DR_OUT + '/results')
OUT = R + '/step1_diagnosis/rule_check'
SRC = {('resnet50', '42'): 'step1_diagnosis/correction_20261013/diag_site_corrected.csv',
       ('vit', '42'): 'step1_diagnosis/correction_20261013/diag_site_corrected.csv',
       ('retfound', '42'): 'step1_diagnosis/correction_20261013/diag_site_corrected.csv',
       ('resnet50', '43'): 'seeds/diag_s43/diag_site.csv', ('resnet50', '44'): 'seeds/diag_s44/diag_site.csv'}
CFG = {('resnet50', '42'): 'ResNet-50 (main)', ('resnet50', '43'): 'ResNet-50 seed 43', ('resnet50', '44'): 'ResNet-50 seed 44',
       ('vit', '42'): 'ViT-B/16', ('retfound', '42'): 'RETFound'}
SHORT = {'target met': 'met', 'threshold problem': 'thr', 'ordering problem': 'ord'}


def load():
    cache, D = {}, collections.defaultdict(dict)
    for (bb, seed), f in SRC.items():
        rows = cache.setdefault(f, list(csv.DictReader(open(os.path.join(R, f), encoding='utf-8'))))
        for x in rows:
            if x['backbone'] != bb or x['head'] != 'ce' or x['model_type'] not in ('S2', 'S3') or x['set'] not in ('-', 'main'):
                continue
            t, mt, tr = x['target'], x['model_type'], x['train_site_or_heldout']
            if (mt == 'S2' and t not in ('DDR', 'NMC') and tr != 'lodo-' + t) or t == 'DDRs':
                continue
            k = (bb, seed, mt, t, tr, x['level'])
            D[k].setdefault('cat', {})[x['score']] = x['category']
            D[k][(x['score'], x['metric'])] = (float(x['estimate']), float(x['lo']), float(x['hi']))
    return D


def has(iv, v):
    return iv[1] <= v <= iv[2]


def main():
    D = load()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'per_model_DDR_NMC.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['config', 'site', 'model', 'spec85_s', 'lo', 'hi', 'diag_s', 'borderline_interval', 'spec85_P', 'diag_P', 'score_disagree'])
        for k in sorted(D):
            bb, seed, mt, t, tr, lv = k
            if t not in ('DDR', 'NMC'):
                continue
            if mt == 'S2' and lv == 'group':
                name = 'six-model mean'
            elif mt == 'S3':
                if lv == 'group':
                    continue
                name = 'pooled (all6)'
            else:
                name = tr
            v = D[k]
            s, p = v[('E', 'spec_at_sens85')], v[('P2', 'spec_at_sens85')]
            w.writerow([CFG[(bb, seed)], t, name, '%.3f' % s[0], '%.3f' % s[1], '%.3f' % s[2], v['cat']['E'], has(s, 0.825),
                        '%.3f' % p[0], v['cat']['P2'], v['cat']['E'] != v['cat']['P2']])
    rows = []
    for k in sorted(D):
        bb, seed, mt, t, tr, lv = k
        if t in ('DDR', 'NMC') and not ((mt == 'S2' and lv == 'group') or (mt == 'S3' and lv == 'model')):
            continue
        v = D[k]
        sI, pI, s85 = v[('E', 'locked_sens')], v[('E', 'locked_spec')], v[('E', 'spec_at_sens85')]
        cat = 'met' if sI[0] > 0.85 and pI[0] > 0.825 else ('thr' if s85[0] >= 0.825 else 'ord')
        missed = [q for q, (e, thr) in (('sens', (sI[0], 0.85)), ('spec', (pI[0], 0.825))) if not e > thr]
        either = has(sI, 0.85) or has(pI, 0.825)
        narrowed = either if cat == 'met' else all(has(sI, 0.85) if q == 'sens' else has(pI, 0.825) for q in missed)
        rows.append([CFG[(bb, seed)], t if mt == 'S2' else t + ' (pooled)', cat, SHORT.get(v['cat']['E'], v['cat']['E']),
                     has(s85, 0.825), v['cat']['E'] != v['cat']['P2'], either, narrowed])
    with open(os.path.join(OUT, 'prespecified_only.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['config', 'site', 'category_prespecified', 'category_recorded', 'borderline_interval (prespecified)',
                    'borderline_score_disagreement (post hoc)', 'target_attainment_borderline_either (prespecified)',
                    'target_attainment_borderline_narrowed (post hoc)'])
        w.writerows(rows)
    print('categories changed:', sum(r[2] != r[3] for r in rows), 'of', len(rows))


if __name__ == '__main__':
    main()
