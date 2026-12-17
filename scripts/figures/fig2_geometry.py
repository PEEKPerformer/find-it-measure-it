"""Figure 2: surface geometry from the four BSD quadrants against AFM.
(a) Polymer fine field: AFM height and our calibrated BSD height on the same color scale.
(b-d) Held-out agreement (Pearson r) per spatial band for the three AFM-covered fields: our BSD
Poisson height, the vendor's saved height, and the AFM trace/retrace repeatability ceiling; open
markers repeat the score with the field's dominant feature removed.

Reads: outputs/task2/summary.json (held-out r per band, ceiling, in-sample gain and plane),
outputs/task2/parts/q2.json (per-fold scores for the error bars), and data/ through fimi.calibrate
(BSD reconstruction and registered AFM for panel a).
Run:   .venv/bin/python -I scripts/figures/fig2_geometry.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from fimi import calibrate as C  # noqa: E402

TARGETS = [("brass/main/afm", "brass"), ("polymer/fine/afm", "polymer, fine"), ("polymer/broad/afm", "polymer, broad")]
BANDS = ["0.1-0.5", "0.5-2", "2-8", ">8"]
BAND_LABELS = ["<0.5", "0.5–2", "2–8", ">8"]     # first band is 0.1-0.5 um (caption)
IMG_FIELD = ("polymer", "fine")
NM = 1e3


def band_scores(entry, method):
    """Held-out r per band and the min/max over the four spatial folds."""
    m = entry["methods"][method]
    r = [m["holdout"]["band"][b]["r"] for b in BANDS]
    folds = np.array([[f["band"][b]["r"] for b in BANDS] for f in m["folds"]])
    return np.array(r), folds.min(0), folds.max(0)


def image_pair():
    s, f = IMG_FIELD
    summ = S.load_json("outputs/task2/summary.json")
    lk = summ["calibration"][f"{s}/{f}"]["leak_correction"]
    mname = "bsd_poisson_leak" if lk else "bsd_poisson"
    p = summ["q2_agreement"][f"{s}/{f}/afm"]["methods"][mname]["in_sample"]
    r = C._reconstruct(s, f, lk)
    px = float(r.pixel_size_um[0])
    afm, _, valid = C.afm_on_grid(s, f)
    m = valid & np.isfinite(r.height)
    ny, nx = afm.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr, cc = np.nonzero(m)
    xc = (xx - cc.mean()) * px
    yc = (yy - rr.mean()) * px
    cal = p["gain"] * r.height + p["offset_um"] + p["tilt_x_per_um"] * xc + p["tilt_y_per_um"] * yc
    sl = C._bbox(np.isfinite(afm), -12)         # crop inside the (slightly rotated) AFM footprint edge
    A = afm[sl] * NM
    B = np.where(np.isfinite(afm), cal, np.nan)[sl] * NM
    C._reconstruct.cache_clear()
    return A, B, px, p["gain"]


def main():
    S.setup()
    summ = S.load_json("outputs/task2/summary.json")
    q2 = S.load_json("outputs/task2/parts/q2.json")
    A, B, px, gain = image_pair()

    fig = plt.figure(figsize=(S.WIDTH_IN, 2.85))
    # ---- (a) image pair, stacked
    lo, hi = np.nanpercentile(A, (1, 99.5))
    ia = fig.add_axes([0.0, 0.50, 0.175, 0.40])
    ib = fig.add_axes([0.0, 0.03, 0.175, 0.40])
    cax = fig.add_axes([0.182, 0.10, 0.011, 0.72])
    for ax, a, t in ((ia, A, "AFM"), (ib, B, "BSD, ours")):
        im = ax.imshow(a, cmap="viridis", vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(t, fontsize=8, pad=2, loc="center")
        S.scale_bar(ax, 5, px, loc="lower left", pad_frac=0.06, label=(ax is ib), fontsize=7)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("height (nm)", labelpad=2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2)
    fig.text(0.005, 0.985, "a", fontsize=10, fontweight="bold", va="top")

    # ---- (b-d) agreement by band
    x = np.arange(len(BANDS))
    left, width, gap = 0.375, 0.192, 0.022
    axs = []
    for i, (key, title) in enumerate(TARGETS):
        ax = fig.add_axes([left + i * (width + gap), 0.17, width, 0.70], sharey=axs[0] if axs else None)
        axs.append(ax)
        e = summ["q2_agreement"][key]
        ex = q2["scores_without_dominant_feature"][key]
        ax.axvspan(0.5, 2.5, color=S.SHADE, lw=0, zorder=0)
        ceil = [e["afm_ceiling"]["band"][b]["r"] for b in BANDS]
        for xi, c in zip(x, ceil):
            ax.plot([xi - 0.32, xi + 0.32], [c, c], color=S.INK2, lw=1.4, solid_capstyle="butt", zorder=2)
        for meth, col, mk, ls, dxo in (("bsd_poisson", S.OURS, "o", "-", -0.09), ("vendor", S.VENDOR, "s", (0, (3, 1.5)), 0.09)):
            r, rlo, rhi = band_scores(q2["scores"][key], meth)
            r_s = np.array([e["methods"][meth]["holdout"]["band"][b]["r"] for b in BANDS])
            assert np.allclose(r, r_s), (key, meth)          # parts/q2.json and summary.json agree
            ax.plot(x + dxo, r, color=col, lw=1.0, ls=ls, zorder=3)
            ax.errorbar(x + dxo, r, yerr=[r - rlo, rhi - r], fmt=mk, ms=3.8, color=col, mec=col, elinewidth=0.8,
                        capsize=0, zorder=4)
            rx, rxlo, rxhi = band_scores(ex, meth)
            ax.errorbar(x + dxo, rx, yerr=[rx - rxlo, rxhi - rx], fmt=mk, ms=3.8, mfc="white", mec=col, mew=1.0,
                        ecolor=col, elinewidth=0.6, capsize=0, zorder=5, alpha=1.0)
        ax.axhline(0, color=S.AXIS, lw=0.6, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(BAND_LABELS)
        ax.set_xlim(-0.55, 3.55)
        ax.set_title(title, fontsize=8, pad=3)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        if i:
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis="y", length=0)
    axs[0].set_ylim(-0.35, 1.05)
    axs[0].set_yticks([-0.25, 0, 0.25, 0.5, 0.75, 1.0])
    axs[0].set_ylabel("held-out r")
    axs[1].set_xlabel("spatial band (µm)")
    fig.text(left - 0.045, 0.985, "b", fontsize=10, fontweight="bold", va="top")
    h = [Line2D([], [], color=S.OURS, marker="o", ms=3.8, lw=1.0, label="BSD, ours"),
         Line2D([], [], color=S.VENDOR, marker="s", ms=3.8, lw=1.0, ls=(0, (3, 1.5)), label="vendor"),
         Line2D([], [], color=S.INK2, lw=1.4, label="AFM ceiling"),
         Line2D([], [], color=S.INK2, marker="o", ms=3.8, mfc="white", ls="", label="dominant feature removed")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(left - 0.01, 1.0), ncol=4, handlelength=1.8,
               handletextpad=0.4, columnspacing=1.2, borderaxespad=0.2)
    S.save(fig, "fig2_geometry")
    for key, _ in TARGETS:
        for meth in ("bsd_poisson", "vendor"):
            r, _, _ = band_scores(q2["scores"][key], meth)
            rx, _, _ = band_scores(q2["scores_without_dominant_feature"][key], meth)
            print(f"  {key:18s} {meth:12s} r {np.round(r, 2)}  without dominant {np.round(rx, 2)}")
    print(f"  panel a: {IMG_FIELD}, in-sample gain {gain:.2f}, color range {lo:.0f}..{hi:.0f} nm")


if __name__ == "__main__":
    main()
