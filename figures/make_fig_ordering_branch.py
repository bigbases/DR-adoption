"""Fig. Spec85 before and after local retraining (main text, ordering-problem branch).

Spec85 on the evaluation side of five splits, point estimate and 95% interval, for the external model (locked),
last-layer retraining (E24 rule, as recomputed in E25) and full fine-tuning (random condition), 795 local images.
Numbers: E25/finetune_results.csv (metric spec85). APTOS / Retinal-Lesions / NMC pooled = the single model,
DDR / NMC multi-source = mean of the six multi-source models.

  python figures/make_fig_ordering_branch.py out.pdf
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S  # noqa: E402

M = "20260901_GDRNet_ce_resnet50_"
SITES = [  # label, level, model, target
    ("APTOS\n(control: threshold problem)", "model", M + "lodo-APTOS", "APTOS"),
    ("Retinal-Lesions", "model", M + "lodo-RLDR", "RLDR"),
    ("DDR*", "group", "lodo 6개 평균", "DDR"),          # * = borderline diagnosis (main text Table 4)
    ("NMC\n(multi-source)", "group", "lodo 6개 평균", "NMC"),
    ("NMC\n(pooled model)", "model", "20260909_GDRNet_ce_resnet50_all6", "NMC"),
]
METHODS = [("locked", S.EXT, "External model"),
           ("lastlayer_E24", S.LAST, "Last-layer retraining, 795 local images"),
           ("finetune_random", S.FULL, "Full fine-tuning, 795 local images")]
TARGET = 0.825
DX = 0.22


def load():
    rows = list(csv.DictReader(open(os.path.join(S.DATA, "E25", "finetune_results.csv"))))
    out = {}
    for _, level, model, target in SITES:
        for meth, _, _ in METHODS:
            r = [x for x in rows if x["level"] == level and x["model"] == model and x["target"] == target
                 and x["method"] == meth and x["metric"] == "spec85"]
            assert len(r) == 1, (model, target, meth)
            out[(model, target, meth)] = tuple(float(r[0][k]) for k in ("estimate", "lo", "hi"))
    return out


def main(path):
    S.setup_inter()
    v = load()
    fig, ax = plt.subplots(figsize=(8.3, 2.75))
    for i, (_, _, model, target) in enumerate(SITES):
        for j, (meth, col, _) in enumerate(METHODS):
            est, lo, hi = v[(model, target, meth)]
            x = i + (j - 1) * DX
            ax.plot([x, x], [lo, hi], color=col, lw=1.6, solid_capstyle="butt", zorder=2)
            ax.plot(x, est, "o", ms=5.5, color=col, mec="white", mew=0.8, zorder=3)
    ax.axvline(0.5, color="#d0cfc8", lw=1.0, zorder=0)
    ax.axhline(TARGET, color=S.AXIS, lw=1.0, ls=(0, (4, 2.5)), zorder=1)
    ax.text(4.45, TARGET + 0.007, "target (spec. 0.825 at sens. 0.85)", ha="right", va="bottom", fontsize=7,
            color=S.AXIS)
    ax.set_xlim(-0.45, 4.45)
    ax.set_ylim(0.4, 1.0)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.yaxis.grid(True, color=S.GRID2, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xticks(range(len(SITES)))
    ax.set_xticklabels([s[0] for s in SITES])
    ax.set_ylabel("Specificity at 85% sensitivity")
    handles = [Line2D([], [], ls="none", marker="o", ms=5.5, color=c, mec="white", mew=0.8) for _, c, _ in METHODS]
    fig.legend(handles, [m[2] for m in METHODS], loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=1,
               fontsize=7, handletextpad=1.2, labelspacing=0.9)
    fig.savefig(path, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1])
