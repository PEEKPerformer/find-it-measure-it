"""Figure 1: registration. (a) Brass AFM pit outline placed on the SE image three ways: nominal
stage coordinates, the vendor's single-landmark overlay, and our measured affine. (b) Offset from
nominal stage coordinates and its error budget for every registered pair.

Reads: data/ (brass SE, AFM trace, vendor AFM-on-SE product) through fimi.io, and
outputs/registration/transforms.json (affines, offsets, error budgets, vendor landmark).
Run:   .venv/bin/python -I scripts/figures/fig1_registration.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from skimage.measure import find_contours  # noqa: E402

from fimi.io import load_sample  # noqa: E402
from fimi.registration import affine_for, apply_affine, load_transforms  # noqa: E402

PIT_DEPTH_LEVEL_UM = 0.06      # outline drawn 60 nm below the median height (the pit is ~400 nm deep)

# rows of panel b: (sample, pair id in transforms.json, label)
ROWS = [
    ("brass", "bsd_to_se", "brass BSD"),
    ("brass", "afm_trace_to_se", "brass AFM"),
    ("brass", "eds_to_se", "brass EDS"),
    ("polymer", "fine_bsd_to_se7p5", "fine BSD"),
    ("polymer", "fine_se15_to_se7p5", "fine SE 15 kV"),
    ("polymer", "fine_fire_trace_to_se7p5", "fine FIRE"),
    ("polymer", "fine_afm_trace_to_se7p5", "fine AFM"),
    ("polymer", "broad_bsd_to_se", "broad BSD"),
    ("polymer", "broad_afm_trace_to_se", "broad AFM"),
    ("wire", "eds_to_se", "wire EDS"),
    ("wire", "afm60file_to_se", "wire AFM, “60 µm” file"),
    ("wire", "afm20file_to_se", "wire AFM, “20 µm” file"),
]


def pit_contour(arr, sigma_px=1.0):
    a = np.asarray(arr, float)
    ok = np.isfinite(a)
    med = np.nanmedian(a)
    a = np.where(ok, a, med)
    a = ndi.gaussian_filter(a, sigma_px)
    cs = find_contours(a, med - PIT_DEPTH_LEVEL_UM)
    return max(cs, key=len)            # (row, col) of the largest closed outline: the pit


def main():
    S.setup()
    t = load_transforms()
    s = load_sample("brass")
    se, afm, ven = s["main/se"], s["main/afm_trace"], s["main/vendor_afm_trace_on_se"]
    pair = t["pairs"]["brass"]["afm_trace_to_se"]
    A, _ = affine_for("brass", afm.key, t)

    c = pit_contour(afm.data)
    xn, yn = afm.pixel_to_world(c[:, 1], c[:, 0])              # nominal stage coordinates
    xm, ym = apply_affine(A, xn, yn)                           # measured registration
    cv = pit_contour(ven.data, sigma_px=1.5)
    xv, yv = se.pixel_to_world(cv[:, 1], cv[:, 0])             # vendor product, already on the SE grid

    off_stage = float(np.hypot(pair["dx_um"], pair["dy_um"]))
    off_vendor = float(np.hypot(*pair["vendor_landmark"]["vendor_minus_measured_at_anchor_um"]))

    fig = plt.figure(figsize=(S.WIDTH_IN, 2.75))
    ax = fig.add_axes([0.01, 0.03, 0.46, 0.88])
    bx = fig.add_axes([0.665, 0.165, 0.325, 0.745])

    # ---- (a) SE with three placements of the AFM pit outline
    x0, x1, y0, y1 = se.extent
    dx, dy = se.pixel_size
    img = np.asarray(se.data, float)
    lo, hi = np.percentile(img, (1, 99.5))
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest",
              extent=(x0 - dx / 2, x1 + dx / 2, y1 + dy / 2, y0 - dy / 2))
    ax.set_xlim(514.3, 536.3)
    ax.set_ylim(-248.6, -266.6)          # stage y grows downward on screen, as in the SE raster
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=S.AXIS, lw=0.6, zorder=0.5))
    styles = [((xn, yn), S.STAGE, (0, (1.2, 1.2)), "stage coordinates"),
              ((xv, yv), S.VENDOR, (0, (4, 1.5)), "vendor landmark"),
              ((xm, ym), S.OURS, "-", "measured")]
    for (xx, yy), col, ls, _ in styles:
        ax.plot(xx, yy, color=col, lw=1.6, ls=ls, path_effects=[S.pe.withStroke(linewidth=3.2, foreground="white")])
    # direct labels: number of um each placement is off from ours
    ax.text(np.max(xn) + 0.5, np.mean(yn), f"stage\n{off_stage:.1f} µm off", fontsize=7.5, va="center", ha="left",
            path_effects=S.HALO)
    ax.text(np.min(xv) - 0.4, np.min(yv) + 1.2, f"vendor\n{off_vendor:.1f} µm off", fontsize=7.5, va="bottom",
            ha="right", path_effects=S.HALO)
    ax.text(np.max(xm) + 0.9, np.mean(ym) + 1.2, "measured", fontsize=7.5, va="center", ha="left", path_effects=S.HALO)
    S.scale_bar(ax, 5, 1.0, loc="lower right", pad_frac=0.05)
    fig.text(0.01, 0.985, "a", fontsize=10, fontweight="bold", va="top", ha="left")

    # ---- (b) offsets from nominal and error budgets
    rows = []
    for sm, pid, lab in ROWS:
        p = t["pairs"][sm][pid]
        rows.append((lab, float(np.hypot(p["dx_um"], p["dy_um"])), float(p["pixelwise_error_budget_um"]), p["grade"]))
    yy = np.arange(len(rows))[::-1]
    for (lab, off, bud, grade), y in zip(rows, yy):
        bx.plot([bud, off], [y, y], color=S.AXIS, lw=0.8, zorder=1)
        bx.plot(off, y, "o", ms=4.6, color=S.INK, zorder=3)
        bx.plot(bud, y, "D", ms=4.0, mfc="white", mec=S.OURS, mew=1.2, zorder=3)
    bx.set_yticks(yy)
    bx.set_yticklabels([r[0] for r in rows])
    bx.set_xscale("log")
    bx.set_xlim(0.008, 40)
    bx.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    bx.set_ylim(-0.7, len(rows) - 0.3)
    bx.tick_params(axis="y", length=0)
    bx.spines["left"].set_visible(False)
    bx.grid(axis="x", which="major")
    bx.set_axisbelow(True)
    bx.set_xlabel("distance (µm)")
    h = [Line2D([], [], marker="o", ls="", ms=4.6, color=S.INK, label="offset from stage"),
         Line2D([], [], marker="D", ls="", ms=4.0, mfc="white", mec=S.OURS, mew=1.2, label="error budget")]
    bx.legend(handles=h, loc="lower left", bbox_to_anchor=(-0.04, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.0,
              borderaxespad=0.1)
    fig.text(0.50, 0.985, "b", fontsize=10, fontweight="bold", va="top", ha="left")
    S.save(fig, "fig1_registration")
    for r in rows:
        print(f"  {r[0]:28s} offset {r[1]:7.3f} um  budget {r[2]:.3f} um  {r[3]}")
    print(f"  stage offset {off_stage:.2f} um; vendor landmark off by {off_vendor:.2f} um at the anchor")


if __name__ == "__main__":
    main()
