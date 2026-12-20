"""Fig. 3: score distributions and referral ROC on all labelled images (main configuration).

Data: the json written by figures/fig_site_cases_data.py
(same weights and Spec85 function as step1_diagnosis, so values match Supplementary Table 5).
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as S  # noqa: E402

S.setup()

TITLES = {"APTOS": ("APTOS", "threshold problem"),
          "RLDR": ("Retinal-Lesions", "ordering problem"),
          "NMC": ("NMC", "ordering problem")}
SRC = {"lodo-APTOS": "APTOS", "lodo-RLDR": "Retinal-Lesions", "lodo-MESSIDOR": "Messidor-2",
       "lodo-FGADR": "FGADR", "lodo-DEEPDR": "DeepDR", "lodo-IDRID": "IDRiD"}


def main(data_json, out_pdf, out_png=None):
    panels = json.load(open(data_json))["panels"]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.4),
                             gridspec_kw={"height_ratios": [0.8, 1.2], "hspace": 0.38, "wspace": 0.28})
    bins = np.linspace(0, 4, 33)
    for j, p in enumerate(panels):
        ah, ar = axes[0, j], axes[1, j]
        ah.hist(p["E_neg"], bins=bins, weights=p["w_neg"], density=True, color=S.SHADE, lw=0)
        ah.hist(p["E_pos"], bins=bins, weights=p["w_pos"], density=True, histtype="step",
                color="#333333", lw=1.0)
        ah.set_xlim(0, 4)
        ah.set_yticks([])
        ah.spines["left"].set_visible(j == 0)
        ah.set_xlabel("Expected grade $s$ (external model)")
        if j == 0:
            ah.set_ylabel("Density")

        ar.add_patch(plt.Rectangle((0, 0.85), 0.175, 0.15, color=S.SHADE, lw=0, zorder=0))
        ar.text(0.006, 0.99, "target", fontsize=6.8, color="#777777", va="top")
        ar.axhline(0.85, color="#777777", lw=0.7, ls=(0, (3, 2)), zorder=1)
        ar.plot(p["fpr"], p["tpr"], color=S.GREY, lw=1.6, zorder=2)
        ar.plot(1 - p["locked_spec"], p["locked_sens"], "o", color=S.DARK, ms=5, zorder=4)
        ar.plot(1 - p["spec85"], 0.85, "D", mfc="white", mec="#333333", mew=1.2, ms=6, zorder=5)
        ar.text(1 - p["spec85"] + 0.012, 0.835, f"Spec$_{{85}}$ = {p['spec85']:.2f}",
                fontsize=7, va="top", color="#333333")
        ar.set_xlim(0, 0.6)
        ar.set_ylim(0.4, 1.0)
        ar.grid(color=S.GRID, lw=0.6)
        if j == 0:
            ar.set_ylabel("Referral sensitivity")
        name, diag = TITLES[p["site"]]
        n = f"{p['n']:,}"
        ar.set_xlabel(f"1 $-$ specificity\n({'abc'[j]}) {name}, {diag}\n(n = {n})")
    handles = [
        Patch(color=S.SHADE, label="Not referable"),
        Patch(facecolor="white", edgecolor="#333333", label="Referable"),
        Line2D([], [], color=S.GREY, lw=1.6, label="External model ROC"),
        Line2D([], [], marker="o", ls="", color=S.DARK, ms=5, label="Locked decision rule"),
        Line2D([], [], marker="D", ls="", mfc="white", mec="#333333", ms=6,
               label="Highest specificity at sensitivity $\\geq$ 0.85 (Spec$_{85}$)"),
    ]
    fig.subplots_adjust(top=0.9)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.91), ncol=3,
               handletextpad=0.4, columnspacing=1.2)
    fig.savefig(out_pdf, bbox_inches="tight")
    if out_png:
        fig.savefig(out_png, bbox_inches="tight", dpi=160)


if __name__ == "__main__":
    main(*sys.argv[1:])
