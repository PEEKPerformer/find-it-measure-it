"""Shared style for the write-up figures (docs/figures/).

One hue per meaning across all four figures:
    OURS    blue    measured registration, our BSD height, the planner
    VENDOR  orange  vendor products (landmark overlay, saved height)
    STAGE   aqua    nominal stage coordinates
    AFM     gray    AFM repeatability ceiling and other references
Palette checked with the dataviz validator (blue/orange/aqua pass all pairs, including
deutan/protan/tritan). Orange and aqua fall below 3:1 against white, so every series also
carries a marker shape or line style and a direct label.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
FIG = ROOT / "docs" / "figures"

OURS = "#257de0"
VENDOR = "#f47230"
STAGE = "#00b894"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SHADE = "#f2f2f2"

WIDTH_IN = 6.5          # text width of a US-letter page with 1 in margins (Google Docs default)

_ARIAL = Path("/System/Library/Fonts/Supplemental/Arial.ttf")


def setup():
    if _ARIAL.exists():
        font_manager.fontManager.addfont(str(_ARIAL))
        for p in ("Arial Bold.ttf", "Arial Italic.ttf"):
            q = _ARIAL.with_name(p)
            if q.exists():
                font_manager.fontManager.addfont(str(q))
        family = ["Arial"]
    else:
        family = ["DejaVu Sans"]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": family,
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.titleweight": "regular", "axes.titlelocation": "left",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "legend.frameon": False, "text.color": INK,
        "mathtext.default": "regular",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 300, "figure.dpi": 100,
    })


HALO = [pe.withStroke(linewidth=2.2, foreground="white")]
DARK_HALO = [pe.withStroke(linewidth=1.8, foreground="black")]


def panel_label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right", color=INK)


def scale_bar(ax, length_um, px_um, label=True, loc="lower left", color="white", pad_frac=0.05, lw=2.0, fontsize=7.5,
              extent_px=None):
    """Draw a scale bar on an imshow axis whose data units are pixels (px_um = um per pixel).
    extent_px: (width, height) of the displayed region in pixels (default: the current axis limits)."""
    x0, x1 = sorted(ax.get_xlim())
    y0, y1 = sorted(ax.get_ylim())
    w, h = (x1 - x0, y1 - y0) if extent_px is None else extent_px
    L = length_um / px_um
    if "left" in loc:
        xs = x0 + pad_frac * w
    else:
        xs = x1 - pad_frac * w - L
    inverted = ax.yaxis_inverted()
    if "lower" in loc:
        yb = (y1 - pad_frac * h) if inverted else (y0 + pad_frac * h)
        ytxt = yb - 0.035 * h if inverted else yb + 0.035 * h
        va = "bottom"
    else:
        yb = (y0 + pad_frac * h) if inverted else (y1 - pad_frac * h)
        ytxt = yb + 0.035 * h if inverted else yb - 0.035 * h
        va = "top"
    halo = DARK_HALO if color == "white" else HALO
    ax.plot([xs, xs + L], [yb, yb], color=color, lw=lw, solid_capstyle="butt", path_effects=halo, zorder=20)
    if label:
        txt = f"{length_um:g} µm"
        ax.text(xs + L / 2, ytxt, txt, color=color, fontsize=fontsize, ha="center", va=va, path_effects=halo, zorder=20)


def load_json(rel):
    return json.loads((ROOT / rel).read_text())


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, metadata={"Creator": "scripts/figures", "Author": None}
                    if ext == "pdf" else None)
    plt.close(fig)
    print(f"wrote {FIG / name}.png and .pdf")
