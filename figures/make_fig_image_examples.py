"""Supp. Fig. Image examples from the lesion-profile audit (split 0, evaluation side).

Images, values and cells: image_examples/export/selected_examples.csv and image_examples/export/examples/ (rank 1 of each cell; the
single-lesion "missed" column shows the largest such cell at each site). NMC images exist only on the server that
holds the NMC data (image_examples export); they are de-identified images (date-time text and corner marks removed).
Retinal-Lesions circles: each official lesion mask (896 x 896) is brought to the GDRBench image geometry with the
GDRBench preprocessing (as in image_examples/examples_export.py) and resized to 512; mask pixels of one lesion type closer than
MERGE_PX are grouped, and each group gets a circle around it (centre = group centre, radius = farthest group pixel
+ PAD_PX, at least MIN_R_PX). Microaneurysm, haemorrhage, hard exudate and cotton-wool spot are marked.

  DR_PROJ=<folder with datasets/> python figures/make_fig_image_examples.py out.pdf
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
import figstyle as S  # noqa: E402

PROJ_ROOT = os.environ.get("DR_PROJ", os.path.dirname(HERE))
EXP = os.path.join(S.DATA, "image_examples", "export")
RL_RAW = os.path.join(PROJ_ROOT, "datasets/_downloads/retinal_lesions_raw/retinal-lesions-v20191227/"
                      "retinal-lesions-v20191227")
LESIONS = ["retinal_hemorrhage", "microaneurysm", "hard_exudate", "cotton_wool_spots"]   # drawing order
LESION_EN = {"microaneurysm": "Microaneurysm", "retinal_hemorrhage": "Haemorrhage", "hard_exudate": "Hard exudate",
             "cotton_wool_spots": "Cotton-wool spot"}
MERGE_PX, PAD_PX, MIN_R_PX = 12, 5, 9          # in the 512 x 512 image

SITES = [("NMC", "NMC", "stage"), ("RLDR", "Retinal-Lesions", "grade")]
COLS = [("correct referral", "Correctly referred"),
        ("missed", "Missed: one lesion type,\nno microaneurysm"),
        ("false referral", "Falsely referred"),
        ("fixed by backbone retraining", "Fixed by fine-tuning"),
        ("newly missed after retraining", "Newly missed after\nfine-tuning")]
PROFILE_EN = {">=2 referable lesion types": "≥2 lesion types", "no lesion": "No lesion", "MA only": "Microaneurysm only",
              "HE only": "Haemorrhage only", "EX only": "Exudate only", "CWS only": "Cotton-wool spot only",
              "MA+HE only": "MA + haemorrhage", "MA + EX or CWS": "MA + exudate or CWS"}


def pick(rows, site, cell):
    """Rank-1 image of the cell; for 'missed', the single-lesion cell with the most images."""
    if cell == "missed":
        cand = [r for r in rows if r["site"] == site and r["cell"].startswith("missed:") and r["rank"] == "1"]
        return max(cand, key=lambda r: int(r["cell_size"]))
    r = [r for r in rows if r["site"] == site and r["cell"] == cell and r["rank"] == "1"]
    assert len(r) == 1, (site, cell)
    return r[0]


def rl_circles(iid):
    """Circles (x, y, r, lesion) in 512-pixel coordinates of the GDRBench image."""
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "data_prep"))
    import nmc_images as PREP  # GDRBench rvsize code, as in nmc / image_examples export
    ns = PREP.rv()
    img = ns["imread"](os.path.join(RL_RAW, "images_896x896", iid + ".jpg"))
    _, borders, _ = ns["process_without_gb"](img.copy())
    out = []
    for les in LESIONS:
        p = os.path.join(RL_RAW, "lesion_segs_896x896", iid, les + ".png")
        if not os.path.exists(p):
            continue
        m = (np.asarray(Image.open(p).convert("L")) > 0).astype(np.uint8)
        m, _ = ns["remove_back_area"](m, border=borders[0])
        m, _ = ns["supplemental_black_area"](m, border=borders[1])
        m = np.asarray(Image.fromarray(m * 255).resize((512, 512), Image.NEAREST)) > 0
        if not m.any():
            continue
        grp, n = ndimage.label(ndimage.binary_dilation(m, iterations=MERGE_PX // 2))
        for g in range(1, n + 1):
            yy, xx = np.nonzero(m & (grp == g))
            if len(xx) == 0:
                continue
            cx, cy = (xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2
            r = max(np.sqrt(((xx - cx) ** 2 + (yy - cy) ** 2).max()) + PAD_PX, MIN_R_PX)
            out.append((cx, cy, r, les))
    return out


def caption(r, gname):
    prof = PROFILE_EN.get(r["lesion_combination"], r["lesion_combination"])
    lk = "refer" if r["received_refer"] == "True" else "no"
    ft = "refer" if r["backbone_refer"] == "True" else "no"
    return (f"{prof} · {gname} {r['grade_or_stage']}\nLocked: {lk} (E {float(r['received_E']):.2f})\n"
            f"Fine-tuned: {ft} (p {float(r['backbone_score']):.2f})")


def main(path):
    S.setup_inter()
    rows = list(csv.DictReader(open(os.path.join(EXP, "selected_examples.csv"))))
    FW, FH = 6.0, 4.15                        # inches; positions below are in inches from the top left
    IMG, PITCH, LEFT = 1.08, 1.128, 0.30
    ROW_TOP = [0.37, 2.25]
    fig = plt.figure(figsize=(FW, FH))
    for si, (site, sname, gname) in enumerate(SITES):
        for ci, (cell, title) in enumerate(COLS):
            r = pick(rows, site, cell)
            box = [(LEFT + ci * PITCH) / FW, 1 - (ROW_TOP[si] + IMG) / FH, IMG / FW, IMG / FH]
            ax = fig.add_axes(box)
            im = np.asarray(Image.open(os.path.join(EXP, "examples", r["file"])).convert("RGB"))
            ax.imshow(im, extent=(0, im.shape[1], im.shape[0], 0), interpolation="lanczos")
            if site == "RLDR":
                for cx, cy, rad, les in rl_circles(r["image"]):
                    ax.add_patch(Circle((cx, cy), rad, fill=False, ec=S.LESION_COLOUR[les], lw=0.9))
            ax.set_xlim(0, im.shape[1])
            ax.set_ylim(im.shape[0], 0)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.text(0, -0.04, caption(r, gname), transform=ax.transAxes, ha="left", va="top", fontsize=5.4,
                    color=S.INK, linespacing=1.9)
            if si == 0:
                ax.set_title(title, fontsize=7, pad=3)
            if ci == 0:
                ax.text(-0.09, 0.5, sname, transform=ax.transAxes, rotation=90, ha="center", va="center",
                        fontsize=7.5, fontweight="bold")
    handles = [Line2D([], [], ls="none", marker="o", ms=7, mfc="none", mec=S.LESION_COLOUR[k], mew=0.9)
               for k in ("microaneurysm", "retinal_hemorrhage", "hard_exudate", "cotton_wool_spots")]
    fig.legend(handles, [LESION_EN[k] for k in ("microaneurysm", "retinal_hemorrhage", "hard_exudate",
                                                  "cotton_wool_spots")],
               loc="upper center", bbox_to_anchor=(0.5, 1 - 3.68 / FH), ncol=4, fontsize=6.4, columnspacing=2.5,
               title="Retinal-Lesions mask outlines", title_fontsize=7)
    fig.savefig(path, bbox_inches="tight", dpi=300)


if __name__ == "__main__":
    main(sys.argv[1])
