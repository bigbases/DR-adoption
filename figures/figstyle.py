"""Shared style for the manuscript figures (colours sampled from fig2/fig6)."""
import matplotlib as mpl
from matplotlib import font_manager

GREY = "#8a8a85"
DARK = "#5b5a55"
BLUE = "#4176cf"
ORANGE = "#db7043"
SHADE = "#e9e8e3"
GRID = "#e6e6e6"

import os
DATA = os.environ.get("DR_RESULTS", os.path.join(os.environ.get("DR_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")), "results"))

CAT_COLOUR = {"met": DARK, "thr": BLUE, "ord": ORANGE}
CAT_KO = {"target met": "met", "threshold problem": "thr", "ordering problem": "ord"}


def setup():
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = "Helvetica"
    if family not in names:   # metric-compatible clone (URW base35, e.g. Debian fonts-urw-base35)
        for d in (os.environ.get("DR_FONT_DIR", ""), "/usr/share/fonts/opentype/urw-base35"):
            if d and os.path.exists(os.path.join(d, "NimbusSans-Regular.otf")):
                for f in ("NimbusSans-Regular.otf", "NimbusSans-Bold.otf", "NimbusSans-Italic.otf"):
                    font_manager.fontManager.addfont(os.path.join(d, f))
                family = "Nimbus Sans"
                break
    mpl.rcParams.update({
        "font.family": family,
        "font.size": 8,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    })
    return family


# ---- style of the figures drawn with Inter (ordering branch, lesion-profile audit, reference standards,
#      lesion weights, image examples)
INK = "#2b2b29"        # text, points of single-colour panels
AXIS = "#3a3a38"       # target line
MUTED = "#6b6a64"      # notes, zero lines
RULE = "#c9c8c0"       # separators inside a panel
GRID2 = "#e6e5e0"
BAND = "#e3e2dc"
EXT = "#8a8a85"        # external model
LAST = "#2a78d6"       # last-layer retraining
FULL = "#eb6834"       # full fine-tuning
PINK = "#e87ba4"       # EyePACS
LESION_COLOUR = {"microaneurysm": "#e5484d", "retinal_hemorrhage": "#8e4ec6", "hard_exudate": "#f5a623",
                 "cotton_wool_spots": "#2a78d6"}
FONT_DIRS = [os.environ.get("DR_FONT_DIR", ""), "/usr/share/texlive/texmf-dist/fonts/opentype/public/inter",
             "/usr/share/fonts/opentype/inter", "/usr/share/fonts/truetype/inter"]


def setup_inter():
    """Inter (Regular, Bold) from DR_FONT_DIR or a TeX Live install; stops if it is not found."""
    for d in FONT_DIRS:
        if d and os.path.exists(os.path.join(d, "Inter-Regular.otf")):
            for f in ("Inter-Regular.otf", "Inter-Bold.otf"):
                font_manager.fontManager.addfont(os.path.join(d, f))
            break
    names = {f.name for f in font_manager.fontManager.ttflist}
    assert "Inter" in names, "Inter font not found: set DR_FONT_DIR to a folder with Inter-Regular.otf"
    mpl.rcParams.update({
        "font.family": "Inter",
        "font.size": 7.5,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.frameon": False,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    })
