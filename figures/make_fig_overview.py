"""Step 1 diagnosis at every site and configuration.

Spec85 [95% interval] on both scores against the 0.825 bound; marker colour =
diagnosis, open marker = borderline (interval contains 0.825).
Sources: step1_diagnosis correction_20261013 (ResNet-50 seed 42, ViT-B/16, RETFound) and
seeds diag_s43 / diag_s44 (ResNet-50 seeds 43, 44).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as S  # noqa: E402

S.setup()

CONFIGS = [  # (key, label, file, backbone)
    ("s42", "ResNet-50 (main)", f"{S.DATA}/step1_diagnosis/correction_20261013/diag_site_corrected.csv", "resnet50"),
    ("s43", "ResNet-50 seed 43", f"{S.DATA}/seeds/diag_s43/diag_site.csv", "resnet50"),
    ("s44", "ResNet-50 seed 44", f"{S.DATA}/seeds/diag_s44/diag_site.csv", "resnet50"),
    ("vit", "ViT-B/16", f"{S.DATA}/step1_diagnosis/correction_20261013/diag_site_corrected.csv", "vit"),
    ("ret", "RETFound", f"{S.DATA}/step1_diagnosis/correction_20261013/diag_site_corrected.csv", "retfound"),
]

# (row label, model_type, target, set)
ROWS = [
    ("APTOS", "S2", "APTOS", "-"),
    ("DeepDR", "S2", "DEEPDR", "-"),
    ("IDRiD", "S2", "IDRID", "-"),
    ("Messidor-2", "S2", "MESSIDOR", "-"),
    ("Retinal-Lesions", "S2", "RLDR", "-"),
    ("FGADR", "S2", "FGADR", "-"),
    ("DDR", "S2", "DDR", "-"),
    ("NMC", "S2", "NMC", "main"),
    ("DDR, pooled model", "S3", "DDR", "-"),
    ("NMC, pooled model", "S3", "NMC", "main"),
    ("NMC, excluding referable\nimages without MA", "S2", "NMC", "sens3"),
]
BLOCK_BREAKS = [6, 8, 10]  # draw a separator before these row indices


def load():
    out = []
    for key, _, path, bb in CONFIGS:
        d = pd.read_csv(path, dtype=str)
        d = d[(d.metric == "spec_at_sens85") & (d.level == "group") & (d["head"] == "ce")
              & (d.backbone == bb)]
        d = d.assign(cfg=key)
        out.append(d)
    d = pd.concat(out)
    for c in ("estimate", "lo", "hi"):
        d[c] = d[c].astype(float)
    d["diag"] = d.category.map(S.CAT_KO)
    d["border"] = d.boundary == "True"
    return d


def main(out_pdf, out_png=None):
    d = load()
    n_cfg = len(CONFIGS)
    step = 0.17
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 6.4), sharey=True,
                             gridspec_kw={"wspace": 0.06})
    yticks, ylabels = [], []
    y0 = 0.0
    ypos = []
    for i, _ in enumerate(ROWS):
        if i in BLOCK_BREAKS:
            y0 += 0.55
        ypos.append(y0)
        y0 += n_cfg * step + 0.35
    for ax, score, title in zip(axes, ["E", "P2"],
                                ["(a) Score $s$ (expected grade)", "(b) Score $P(y\\geq2\\mid x)$"]):
        ax.axvspan(0.2, 0.825, color=S.SHADE, alpha=0.55, lw=0, zorder=0)
        ax.axvline(0.825, color="#333333", ls=(0, (4, 2)), lw=0.9, zorder=1)
        for i, (lab, mt, tgt, st) in enumerate(ROWS):
            base = ypos[i]
            for j, (key, *_rest) in enumerate(CONFIGS):
                r = d[(d.model_type == mt) & (d.target == tgt) & (d.set == st)
                      & (d.score == score) & (d.cfg == key)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = base + j * step
                col = S.CAT_COLOUR[r.diag]
                main_cfg = key == "s42"
                ax.plot([r.lo, r.hi], [y, y], color=col, lw=1.6 if main_cfg else 1.0,
                        solid_capstyle="butt", zorder=2, alpha=1 if main_cfg else 0.85)
                ax.plot(r.estimate, y, "o", ms=5.2 if main_cfg else 3.6,
                        mfc="white" if r.border else col, mec=col,
                        mew=1.1, zorder=3)
            if score == "E":
                yticks.append(base + (n_cfg - 1) * step / 2)
                ylabels.append(lab)
        for b in BLOCK_BREAKS:
            yb = ypos[b] - 0.45
            ax.axhline(yb, color="#bbbbbb", lw=0.6, zorder=0)
        ax.set_xlim(0.25, 1.0)
        ax.set_xlabel("Spec$_{85}$ (specificity at sensitivity $\\geq$ 0.85)\n" + title)
        ax.grid(axis="x", color=S.GRID, lw=0.6, zorder=0)
        ax.tick_params(axis="y", length=0)
    ax = axes[0]
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_ylim(y0 - 0.2, -0.35)
    ax.text(0.53, -0.27, "no threshold meets\nthe target", ha="center", va="top",
            fontsize=7, color=S.DARK)
    handles = [
        Line2D([], [], marker="o", ls="", mfc=S.DARK, mec=S.DARK, ms=5, label="Target met"),
        Line2D([], [], marker="o", ls="", mfc=S.BLUE, mec=S.BLUE, ms=5, label="Threshold problem"),
        Line2D([], [], marker="o", ls="", mfc=S.ORANGE, mec=S.ORANGE, ms=5, label="Ordering problem"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=S.DARK, ms=5, label="Borderline (interval contains 0.825)"),
        Line2D([], [], color="#333333", ls=(0, (4, 2)), lw=0.9, label="Bound 0.825"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.3, columnspacing=1.2)
    fig.text(0.5, 0.925, "Within each site, top to bottom: " + ", ".join(c[1] for c in CONFIGS)
             + " (larger marker = main configuration)", ha="center", va="top",
             fontsize=7, color=S.DARK)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.86, bottom=0.17)
    fig.savefig(out_pdf, bbox_inches="tight")
    if out_png:
        fig.savefig(out_png, bbox_inches="tight", dpi=160)


if __name__ == "__main__":
    main(*sys.argv[1:])
