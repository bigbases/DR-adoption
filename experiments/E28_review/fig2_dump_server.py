"""Dump all-image data for Fig 2 (main cell): score histograms, weighted ROC, locked point, Spec85.
Point-estimate weights: public C18.img_weights row 0, NMC sd['W1'] row 0 (same as E22/E32)."""
import os as _os  # release: path settings (see README, Paths)
PROJ_ROOT = _os.environ.get('DR_PROJ', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
import json, os, sys
import numpy as np
sys.path.insert(0, PROJ_ROOT + '/experiments/E28_review')
import review_common as R

def roc(score, pos, w):
    o = np.argsort(-score, kind='mergesort'); s, p, w = score[o], pos[o], w[o]
    tp = np.cumsum(w * p); fp = np.cumsum(w * ~p)
    last = np.r_[s[1:] != s[:-1], True]
    tpr = np.r_[0, tp[last] / tp[-1]]; fpr = np.r_[0, fp[last] / fp[-1]]
    return fpr.tolist(), tpr.tolist()

def panel(site, src, d, w):
    pos, E = d['pos'], d['E']
    W = w[None, :]
    s85 = float(R.D22.spec85(E, pos, W)[0])
    se, sp = R.D22.wsensspec(d['refer0'][None, :], pos, W)
    fpr, tpr = roc(E, pos, w)
    return dict(site=site, src=src, n=int(len(E)), n_eff=float(w.sum()), n_pos=int(pos.sum()),
                spec85=s85, locked_sens=float(se[0]), locked_spec=float(sp[0]),
                E_pos=E[pos].tolist(), E_neg=E[~pos].tolist(), w_pos=w[pos].tolist(), w_neg=w[~pos].tolist(),
                fpr=fpr, tpr=tpr)

out = []
for site in ['APTOS', 'RLDR']:
    path = [p for t, s, p in R.public_jobs('main') if t == site and s == f'lodo-{site}'][0]
    d = R.load_public(path)
    w = R.C18.img_weights(d['meta'])[0].astype(float)
    out.append(panel(site, f'lodo-{site}', d, w))
data, sd = R.nmc_set(B=10)
nm = []
for src, run in R.nmc_runs('main'):
    d = R.load_nmc('main', run)
    nm.append(panel('NMC', src, d, sd['W1'][0].astype(float)))
med = float(np.median([p['spec85'] for p in nm]))
print('NMC six spec85', [(p['src'], round(p['spec85'], 4)) for p in nm], 'median', med, 'mean', np.mean([p['spec85'] for p in nm]))


def nmc_model():
    """Same rule as E27 (experiments/E27_figures/e27_figures.py:44-54), so Fig 3 and Fig 7 use the same NMC model:
    E22 corrected spec@sens85 (score E, main set) of the six lodo models, median = mean of 3rd and 4th values,
    closest model, ties broken by site order."""
    import csv
    rows = [r for r in csv.DictReader(open(DR_OUT + '/analyses/E22/correction_20261013/diag_site_corrected.csv'))
            if r['level'] == 'model' and r['target'] == 'NMC' and r['set'] == 'main' and r['score'] == 'E'
            and r['metric'] == 'spec_at_sens85' and r['model_type'] == 'S2' and r['backbone'] == 'resnet50']
    v = sorted((float(r['estimate']), r['train_site_or_heldout']) for r in rows)
    assert len(v) == 6
    m = (v[2][0] + v[3][0]) / 2
    order = ['lodo-' + t for t in ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']]
    best = min(v, key=lambda x: (abs(x[0] - m), order.index(x[1])))
    return best[1], m, v


src_pick, med_e22, v_e22 = nmc_model()
print('E27 rule (E22 corrected):', [(s, round(x, 4)) for x, s in v_e22], 'median', med_e22, '->', src_pick)
pick = [p for p in nm if p['src'] == src_pick][0]
out.append(pick)
for p in out:
    print(p['site'], p['src'], p['n'], p['n_eff'], p['n_pos'], round(p['spec85'], 4), round(p['locked_sens'], 4), round(p['locked_spec'], 4))
json.dump(dict(panels=out, nmc_six=[(p['src'], p['spec85']) for p in nm], nmc_median=med), open(sys.argv[1], 'w'))
