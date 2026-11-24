"""Fig. Referral rate by lesion profile at a common specificity of 0.825 (main text, lesion-profile audit).

Referral rate per lesion profile on the evaluation side of five splits, each method's threshold set so that its
specificity is 0.825, point estimate and 95% interval. Left: NMC, mean of the six multi-source models. Right:
Retinal-Lesions, the multi-source model trained without it.
Numbers: finetune/finetune_lesion_profile.csv (methods locked / lastlayer_lastlayer / finetune_random).
Profiles with fewer than 20 images at the site (all labelled images, finetune/units/<site>__<model>__u0.npz) are
not shown.

  python figures/make_fig_lesion_profile_audit.py out.pdf
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import figstyle as S  # noqa: E402

# category names as in analysis/rq3_nmc.py CATS (index = code stored in the finetune unit files)
CATS = ['PDR signs (5, 6)', 'no lesion (stage 0)', 'MA only', 'haemorrhage only', 'exudate only', 'CWS only', 'MA + haemorrhage only',
        '>=2 referable lesion types (1, 3, 4)', 'other (MA + exudate or one CWS type)']
ROWS = [  # top to bottom; the first two are non-referable
    ('no lesion (stage 0)', 'No DR lesion'),
    ('MA only', 'MA only'),
    ('haemorrhage only', 'Haemorrhage only*'),
    ('exudate only', 'Exudate only*'),
    ('CWS only', 'Cotton-wool spot only*'),
    ('MA + haemorrhage only', 'MA + haemorrhage only'),
    ('other (MA + exudate or one CWS type)', 'MA + exudate or CWS'),
    ('>=2 referable lesion types (1, 3, 4)', '≥2 referable lesion types'),
    ('PDR signs (5, 6)', 'PDR signs'),
]
N_NONREF = 2
PANELS = [  # title, level, model, target, unit file
    ('NMC, multi-source, mean of 6', 'group', 'lodo mean of 6', 'NMC', 'NMC__lodo-FGADR__u0.npz'),
    ('Retinal-Lesions, multi-source', 'model', '20260901_GDRNet_ce_resnet50_lodo-RLDR', 'RLDR',
     'RLDR__lodo-RLDR__u0.npz'),
]
METHODS = [('locked', S.EXT, 'External model'), ('lastlayer_lastlayer', S.LAST, 'Last-layer retraining'),
           ('finetune_random', S.FULL, 'Full fine-tuning')]
DY = 0.22
MIN_N = 20


def counts(unit_file):
    cat = np.load(os.path.join(S.DATA, 'finetune', 'units', unit_file), allow_pickle=True)['cat']
    return {c: int((cat == i).sum()) for i, c in enumerate(CATS)}


def main(path):
    S.setup_inter()
    rows = list(csv.DictReader(open(os.path.join(S.DATA, 'finetune', 'finetune_lesion_profile.csv'))))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.4), sharey=True, gridspec_kw=dict(wspace=0.065))
    for ax, (title, level, model, target, ufile) in zip(axes, PANELS):
        n = counts(ufile)
        for i, (cat, _) in enumerate(ROWS):
            if n[cat] < MIN_N:
                ax.text(0.02, i, 'n < 20, not shown', va='center', ha='left', fontsize=6, color=S.MUTED)
                continue
            for j, (meth, col, _) in enumerate(METHODS):
                r = [x for x in rows if x['level'] == level and x['model'] == model and x['target'] == target
                     and x['method'] == meth and x['metric'] == cat]
                assert len(r) == 1, (model, cat, meth)
                est, lo, hi = (float(r[0][k]) for k in ('estimate', 'lo', 'hi'))
                y = i + (j - 1) * DY
                ax.plot([lo, hi], [y, y], color=col, lw=1.5, solid_capstyle='butt', zorder=2)
                ax.plot(est, y, 'o', ms=4.6, color=col, mec='white', mew=0.9, zorder=3)
        ax.axhline(N_NONREF - 0.5, color=S.RULE, lw=1.0, zorder=1)
        ax.text(1.0, N_NONREF - 0.5 - 0.1, 'non-referable ↑', ha='right', va='bottom', fontsize=5.8, color=S.MUTED)
        ax.text(1.0, N_NONREF - 0.5 + 0.1, 'referable ↓', ha='right', va='top', fontsize=5.8, color=S.MUTED)
        ax.set_xlim(0, 1.02)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.xaxis.grid(True, color=S.GRID2, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlabel('Referral rate at specificity 0.825')
        ax.set_title(title, loc='left', fontsize=8.5)
    axes[0].set_ylim(len(ROWS) - 0.5, -0.5)
    axes[0].set_yticks(range(len(ROWS)))
    axes[0].set_yticklabels([r[1] for r in ROWS])
    handles = [Line2D([], [], ls='none', marker='o', ms=6, color=c, mec='white', mew=0.9) for _, c, _ in METHODS]
    fig.legend(handles, [m[2] for m in METHODS], loc='upper center', bbox_to_anchor=(0.58, -0.025), ncol=3,
               fontsize=6.8, columnspacing=2.2, handletextpad=0.8)
    fig.text(0.565, -0.09, 'Above the line: non-referable (referral = false referral). Below: referable (grade ≥2; '
             'NMC: stage ≥2 derived from lesion codes). * without microaneurysm.', ha='center', va='top',
             fontsize=6.1, color=S.MUTED)
    fig.savefig(path, bbox_inches='tight')


if __name__ == '__main__':
    main(sys.argv[1])
