"""Supp. Fig. Weights placed on lesions (same 1,593 Retinal-Lesions images, same lesion features).

(a) Standardised coefficients (95% intervals) of cumulative-logit regressions of each reader group's grades on the
    lesion features, E15/task2/reader_coefs.csv (version gt0, labels consensus / eyepacs).
(b) Change in the standardised external-model score per SD of a lesion feature within the same consensus grade
    (95% intervals), E19/task6/fig2_tracking.csv (variant gt0, method score, ResNet-50 CE at Retinal-Lesions):
    the multi-source model trained without Retinal-Lesions (S2 lodo-RLDR, level model) and the mean of the four
    single-source models (S1, level cell, APTOS;DEEPDR;IDRID;MESSIDOR).
Presence and count of fibrous proliferation and neovascularisation are not shown.

  python figures/make_fig_lesion_weights.py out.pdf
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

LES = [("MA", "Microaneurysm"), ("HE", "Haemorrhage"), ("EX", "Hard exudate"), ("CWS", "Cotton-wool spot")]
FEATS = ([(f"pres_{k}", f"{n} presence") for k, n in LES] + [(f"cnt_{k}", f"{n} count") for k, n in LES]
         + [(f"area_{k}", f"{n} area") for k, n in LES]
         + [("area_NV", "Neovascularisation area"), ("area_FP", "Fibrous proliferation area")])
GROUP_BREAKS = [3.5, 7.5]
DY = 0.165
XMAX_A = 4.7      # intervals beyond this are drawn as arrows, upper bound written next to them


def load_a():
    rows = [r for r in csv.DictReader(open(os.path.join(S.DATA, "E15", "task2", "reader_coefs.csv")))
            if r["version"] == "gt0"]
    out = {}
    for lab in ("consensus", "eyepacs"):
        for f, _ in FEATS:
            r = [x for x in rows if x["label"] == lab and x["feature"] == f]
            assert len(r) == 1, (lab, f)
            out[(lab, f)] = tuple(float(r[0][k]) for k in ("beta_std", "lo95", "hi95"))
    return out


def load_b():
    rows = [r for r in csv.DictReader(open(os.path.join(S.DATA, "E19", "task6", "fig2_tracking.csv")))
            if r["backbone"] == "resnet50" and r["head"] == "ce" and r["target"] == "Retinal-Lesions"
            and r["method"] == "score" and r["variant"] == "gt0"]
    sel = {"multi": lambda r: r["model_type"] == "S2" and r["train_site_or_heldout"] == "lodo-RLDR" and r["level"] == "model",
           "single": lambda r: r["model_type"] == "S1" and r["level"] == "cell"
           and r["train_site_or_heldout"] == "APTOS;DEEPDR;IDRID;MESSIDOR"}
    out = {}
    for key, f_ in sel.items():
        for f, _ in FEATS:
            r = [x for x in rows if f_(x) and x["metric"] == f]
            assert len(r) == 1, (key, f)
            out[(key, f)] = tuple(float(r[0][k]) for k in ("estimate", "lo", "hi"))
    return out


def rows_style(ax):
    for y in GROUP_BREAKS:
        ax.axhline(y, color=S.GRID2, lw=1.0, zorder=0)
    ax.xaxis.grid(True, color=S.GRID2, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.axvline(0, color=S.MUTED, lw=1.0, zorder=1)


def main(path):
    S.setup_inter()
    a, b = load_a(), load_b()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.3, 4.25), sharey=True, gridspec_kw=dict(wspace=0.09, width_ratios=[1.15, 1]))

    # (a) reader weights
    for lab, col, dy in (("consensus", S.INK, -DY), ("eyepacs", S.PINK, DY)):
        for i, (f, _) in enumerate(FEATS):
            est, lo, hi = a[(lab, f)]
            y = i + dy
            if hi > XMAX_A:
                axa.plot([lo, XMAX_A - 0.05], [y, y], color=col, lw=1.6, solid_capstyle="butt", zorder=2)
                axa.annotate("", xy=(XMAX_A, y), xytext=(XMAX_A - 0.12, y), zorder=2,
                             arrowprops=dict(arrowstyle="->", color=col, lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=7))
                axa.text(XMAX_A + 0.2, y, f"{hi:.1f}", va="center", ha="left", fontsize=5.6, color=S.MUTED)
            else:
                axa.plot([lo, hi], [y, y], color=col, lw=1.6, solid_capstyle="butt", zorder=2)
            axa.plot(est, y, "o", ms=5, color=col, mec="white", mew=0.9, zorder=3)
    rows_style(axa)
    axa.set_xlim(-1, 5.5)
    axa.set_xticks(range(-1, 6))
    axa.set_xlabel("Standardised weight in reader grade\n(cumulative logit, 95% CI)")
    axa.set_title("a  Weights of the two reader groups", loc="left", fontsize=8.5)
    ha = [Line2D([], [], color=c, lw=1.6, marker="o", ms=5, mec="white", mew=0.9) for c in (S.INK, S.PINK)]
    axa.legend(ha, ["Consensus panel", "EyePACS"], loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2,
               fontsize=6.4, columnspacing=2.0)

    # (b) lesion tracking of the model score
    for key, dy in (("multi", -DY), ("single", DY)):
        for i, (f, _) in enumerate(FEATS):
            est, lo, hi = b[(key, f)]
            y = i + dy
            if key == "multi":
                axb.plot([lo, hi], [y, y], color=S.EXT, lw=1.6, solid_capstyle="butt", zorder=2)
                axb.plot(est, y, "o", ms=5, color=S.EXT, mec="white", mew=0.9, zorder=3)
            else:
                axb.plot([lo, hi], [y, y], color=S.INK, lw=1.6, solid_capstyle="butt", zorder=2)
                axb.plot(est, y, "s", ms=5.2, color="white", mec=S.INK, mew=1.0, zorder=3)
    rows_style(axb)
    axb.set_xlim(-0.4, 0.63)
    axb.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
    axb.set_xlabel("Change in standardised model score per SD,\nwithin the same consensus grade (95% CI)")
    axb.set_title("b  Lesion tracking of the model score", loc="left", fontsize=8.5)
    hb = [Line2D([], [], color=S.EXT, lw=1.6, marker="o", ms=5, mec="white", mew=0.9),
          Line2D([], [], color=S.INK, lw=1.6, marker="s", ms=5.2, mfc="white", mec=S.INK, mew=1.0)]
    axb.legend(hb, ["External multi-source model", "Single-source models (mean of 4)"], loc="upper center",
               bbox_to_anchor=(0.5, -0.19), ncol=1, fontsize=6.4)

    axa.set_ylim(len(FEATS) - 0.4, -0.6)
    axa.set_yticks(range(len(FEATS)))
    axa.set_yticklabels([f[1] for f in FEATS])
    fig.savefig(path, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1])
