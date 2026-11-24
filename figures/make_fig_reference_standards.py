"""Fig. Grades of two reader groups for the same images (main text, reference standards; reference_standard task 1).

(a) Cross-tabulation of EyePACS and consensus-panel grades of the 1,593 Retinal-Lesions images
    (reference_standard/task1/table_CxE.csv; rows = consensus, columns = EyePACS).
(b) EyePACS minus consensus thresholds on the latent severity axis of the graded response model, logistic link,
    equal reader slopes (reference_standard/task1/delta_tau.csv, model H1eq, 95% interval). Bands: range of the point estimates
    over reader-slope ratios 0.25-4 (reference_standard/task1/profile_ratio.csv, logistic).

  python figures/make_fig_reference_standards.py out.pdf
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

import figstyle as S  # noqa: E402

T1 = os.path.join(S.DATA, "reference_standard", "task1")


def load():
    tab = np.loadtxt(os.path.join(T1, "table_CxE.csv"), delimiter=",", comments="#").astype(int)
    assert tab.shape == (5, 5) and tab.sum() == 1593
    d = {r["k"]: r for r in csv.DictReader(open(os.path.join(T1, "delta_tau.csv")))
         if r["link"] == "logistic" and r["model"] == "H1eq"}
    pt = np.array([[float(d[str(k)][c]) for c in ("point", "lo95", "hi95")] for k in range(1, 5)])
    prof = [r for r in csv.DictReader(open(os.path.join(T1, "profile_ratio.csv")))
            if r["link"] == "logistic" and 0.25 - 1e-9 <= float(r["ratio_aE_over_aC"]) <= 4 + 1e-9]
    band = np.array([[min(float(r[f"dtau{k}"]) for r in prof), max(float(r[f"dtau{k}"]) for r in prof)]
                     for k in range(1, 5)])
    return tab, pt, band


def main(path):
    S.setup_inter()
    tab, pt, band = load()
    fig = plt.figure(figsize=(6.6, 3.15))
    axa = fig.add_axes([0.08, 0.2, 0.33, 0.66])
    axb = fig.add_axes([0.575, 0.2, 0.38, 0.75])

    # (a) cross-tabulation
    axa.imshow(tab, cmap="Blues", vmin=0, vmax=tab.max(), aspect="equal")
    for i in range(5):
        for j in range(5):
            axa.text(j, i, str(tab[i, j]), ha="center", va="center", fontsize=7,
                     color="white" if tab[i, j] > 0.5 * tab.max() else S.INK)
        axa.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=S.INK, lw=1.2, zorder=3))
    axa.set_xticks(range(5))
    axa.set_yticks(range(5))
    axa.set_xlabel("EyePACS grade")
    axa.set_ylabel("Consensus-panel grade")
    for s in axa.spines.values():
        s.set_visible(False)
    axa.set_title("a  Same 1,593 images, two grades", loc="left", fontsize=8.5)

    # (b) threshold differences
    x = np.arange(1, 5)
    for k in range(4):
        axb.add_patch(Rectangle((x[k] - 0.225, band[k, 0]), 0.45, band[k, 1] - band[k, 0], color=S.BAND, lw=0,
                                zorder=1))
        axb.plot([x[k], x[k]], pt[k, 1:], color=S.INK, lw=1.8, solid_capstyle="round", zorder=3)
        axb.plot(x[k], pt[k, 0], "o", ms=7, color=S.INK, mec="white", mew=1.1, zorder=4)
    axb.axhline(0, color=S.MUTED, lw=1.0, zorder=2)
    axb.set_xlim(0.45, 4.55)
    axb.set_xticks(x)
    axb.set_xticklabels(["0|1", "1|2\n(referral)", "2|3", "3|4"])
    axb.set_yticks([-0.8, -0.6, -0.4, -0.2, 0.0])
    axb.yaxis.grid(True, color=S.GRID2, lw=0.6, zorder=0)
    axb.set_axisbelow(True)
    axb.set_ylabel("EyePACS − consensus threshold\n(latent severity units)")
    axb.set_title("b  Threshold difference on a shared severity axis", loc="left", fontsize=8.5)
    handles = [Line2D([], [], color=S.INK, lw=1.8, marker="o", ms=7, mec="white", mew=1.1),
               Patch(color=S.BAND, lw=0)]
    axb.legend(handles, ["equal discrimination (95% CI)", "range over discrimination ratio 0.25–4"],
               loc="upper left", bbox_to_anchor=(0.05, -0.2), fontsize=6.5, handlelength=2.0)
    fig.savefig(path, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1])
