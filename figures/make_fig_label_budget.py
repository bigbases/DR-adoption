"""How many labels a site needs for the Step 1 diagnosis (score s).

(a) Agreement (balanced accuracy) of small-set diagnoses with the all-image
    diagnosis, public sites pooled (GDRBench without FGADR + DDR), label_amount task 1.
(b) Per site and configuration: proportion of draws giving the all-image
    diagnosis at 20 images per grade and with the whole adjustment side,
    against the all-image Spec85 (label_amount task 1, step1_diagnosis/seeds).
(c) Agreement between diagnoses on the two disjoint halves (additional_checks R6).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as S  # noqa: E402
from make_fig_overview import load as load_diag  # noqa: E402

S.setup()

CELLS = [("main", "s42", "ResNet-50 (main)"), ("seed43", "s43", "ResNet-50 seed 43"),
         ("seed44", "s44", "ResNet-50 seed 44"), ("vit", "vit", "ViT-B/16"),
         ("retfound", "ret", "RETFound")]
SIZES = ["k5", "k10", "k20", "k50", "k100", "half"]
SIZE_LAB = ["5", "10", "20", "50", "100", "Half"]
POOLED = "public sites pooled (GDRBench without FGADR + DDR)"
SITES = {"site: APTOS": "APTOS", "site: DEEPDR": "DEEPDR", "site: IDRID": "IDRID",
         "site: MESSIDOR": "MESSIDOR", "site: RLDR": "RLDR", "site: FGADR": "FGADR",
         "site: DDR": "DDR", "NMC": "NMC"}
CFG_STYLE = {"main": dict(color="#333333", lw=1.8, ms=4.5, zorder=4),
             "seed43": dict(color=S.GREY, lw=0.9, ms=3, zorder=3),
             "seed44": dict(color=S.GREY, lw=0.9, ms=3, zorder=3, ls=(0, (3, 1.5))),
             "vit": dict(color=S.BLUE, lw=0.9, ms=3, zorder=3),
             "retfound": dict(color=S.ORANGE, lw=0.9, ms=3, zorder=3)}


def site_agreement(r):
    """Proportion of units giving the all-image diagnosis (weights = truth counts)."""
    no, nr = r.n_truth_order, r.n_truth_reach
    a_o = r.agree_sens if no else 0.0
    a_r = r.agree_spec if nr else 0.0
    return (no * a_o + nr * a_r) / (no + nr)


def main(out_pdf, out_png=None):
    label_amount = pd.read_csv(f"{S.DATA}/label_amount/task1_curve.csv")
    label_amount = label_amount[label_amount.score == "E"]
    r6 = pd.read_csv(f"{S.DATA}/additional_checks/r6_halfagree.csv")
    r6 = r6[(r6.score == "E") & (r6.group == POOLED)]
    diag = load_diag()
    diag = diag[(diag.model_type == "S2") & (diag.score == "E") & (diag.set.isin(["-", "main"]))]

    fig = plt.figure(figsize=(7.2, 3.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 0.8], wspace=0.42)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))

    # (a) pooled agreement curve
    x = np.arange(len(SIZES))
    for cell, _, lab in CELLS:
        d = label_amount[(label_amount.cell == cell) & (label_amount.group == POOLED)].set_index("size").loc[SIZES]
        st = dict(CFG_STYLE[cell])
        ms = st.pop("ms")
        if cell == "main":
            ax_a.fill_between(x, d.agree_bacc_lo, d.agree_bacc_hi, color=S.SHADE, lw=0, zorder=1)
        ax_a.plot(x, d.agree_bacc, marker="o", ms=ms, label=lab, **st)
    ax_a.axhline(0.5, color="#999999", lw=0.7, ls=":")
    ax_a.text(5.0, 0.505, "chance", fontsize=6.5, color="#777777", va="bottom", ha="right")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(SIZE_LAB)
    ax_a.set_xlabel("Labelled images per grade\n(a) Public sites pooled")
    ax_a.set_ylabel("Agreement with all-image diagnosis\n(balanced accuracy)")
    ax_a.set_ylim(0.4, 1.02)
    ax_a.grid(axis="y", color=S.GRID, lw=0.6)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
                fontsize=6.3, handlelength=1.8, borderaxespad=0.2, columnspacing=1.0)

    # (b) main configuration, split by the all-image diagnosis
    pm = label_amount[(label_amount.cell == "main") & (label_amount.group == POOLED)].set_index("size").loc[SIZES]
    nmc = label_amount[(label_amount.cell == "main") & (label_amount.group == "NMC")].set_index("size").loc[SIZES]
    series = [
        (pm.agree_spec, pm.agree_spec_lo, pm.agree_spec_hi, S.BLUE, "-",
         f"Public, reachable ({int(pm.n_truth_reach.iloc[0])})"),
        (pm.agree_sens, pm.agree_sens_lo, pm.agree_sens_hi, S.ORANGE, "-",
         f"Public, ordering problem ({int(pm.n_truth_order.iloc[0])})"),
        (nmc.agree_sens, nmc.agree_sens_lo, nmc.agree_sens_hi, S.ORANGE, (0, (3, 1.5)),
         "NMC, ordering problem (6)"),
    ]
    for y, lo, hi, col, ls, lab in series:
        ax_b.fill_between(x, lo, hi, color=col, alpha=0.13, lw=0)
        ax_b.plot(x, y, marker="o", ms=3.8, color=col, ls=ls, lw=1.4, label=lab)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(SIZE_LAB)
    ax_b.set_xlabel("Labelled images per grade\n(b) Main configuration, by diagnosis")
    ax_b.set_ylabel("Share of draws giving the\nall-image diagnosis")
    ax_b.set_ylim(0, 1.04)
    ax_b.grid(axis="y", color=S.GRID, lw=0.6)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1,
                fontsize=6.3, handlelength=2.0, borderaxespad=0.2)

    # (c) disjoint halves
    for i, (cell, _, lab) in enumerate(CELLS):
        r = r6[r6.cell == cell].iloc[0]
        st = CFG_STYLE[cell]
        ax_c.plot([r.agree_halves_lo, r.agree_halves_hi], [i, i], color=st["color"],
                  lw=1.6 if cell == "main" else 1.0, solid_capstyle="butt")
        ax_c.plot(r.agree_halves, i, "o", color=st["color"], ms=5 if cell == "main" else 4)
        ax_c.text(1.075, i, f"κ {r.kappa_halves:.2f}", va="center", fontsize=6.5, color=S.DARK,
                  clip_on=False)
    ax_c.set_yticks(range(len(CELLS)))
    ax_c.set_yticklabels([c[2] for c in CELLS], fontsize=6.6)
    ax_c.set_ylim(len(CELLS) - 0.5, -0.5)
    ax_c.set_xlim(0.7, 1.02)
    ax_c.set_xlabel("Agreement between halves\n(c) Disjoint halves")
    ax_c.grid(axis="x", color=S.GRID, lw=0.6)
    ax_c.tick_params(axis="y", length=0)

    fig.savefig(out_pdf, bbox_inches="tight")
    if out_png:
        fig.savefig(out_png, bbox_inches="tight", dpi=160)


if __name__ == "__main__":
    main(*sys.argv[1:])
