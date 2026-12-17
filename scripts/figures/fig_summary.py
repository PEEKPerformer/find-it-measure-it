"""Summary figure for docs/summary.md: what the plan looks like, and how long it takes.

    .venv/bin/python -I scripts/figures/fig_summary.py

a  the brass field (SE image) with the first scans the one-shot planner chose for the sponsor's
   example request while the AFM data was hidden, in the order scanned, up to the third one that
   qualifies. Tile grid position (0, 1.5) um: its scan count equals the mean over the four positions.
b  AFM minutes to find 3 qualifying tiles, per field: mean over that field's requests and four
   tile-grid positions, image acquisition not charged (outputs/loop/results.json, by_field)

Panel a reads the sponsor's brass images (data/, not in the repository) through fimi.loop_eval.
Writes docs/figures/fig_summary.{png,pdf}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

import _style as S  # noqa: E402

RANDOM = "#c2c2c2"      # context, not a series hue
OFFSET = (0.0, 1.5)
FIELDS = [("brass/main", "Brass"), ("polymer/fine", "Polymer film,\nfine field"), ("polymer/broad", "Polymer film,\nbroad field"),
          ("wire/60um", "Nb$_3$Sn wire\n(no BSD recorded)")]
POL = [("oneshot", "my plan", S.OURS), ("se_texture", "SE image only", S.VENDOR),
       ("whole_field", "one scan of the whole area", S.STAGE), ("random", "random order", RANDOM)]


def panel_a(ax):
    from fimi import loop_eval as E
    st = E.setup("brass", "main", OFFSET)
    ev = E.Evaluator(st, E.requests_for("brass")["sponsor"], False)
    img, px = np.asarray(st.maps.se_image, float), st.maps.px
    lo, hi = np.nanpercentile(img, [1, 99])
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    df = st.tiles.df
    tpx = st.tiles.box_um / px                       # tile corners r0, c0 are pixels on the SE image grid
    x0, y0 = df["c0"].to_numpy(float), df["r0"].to_numpy(float)
    x1, y1 = x0 + tpx, y0 + tpx
    sc = ev.scorable
    ax.add_patch(Rectangle((x0[sc].min(), y0[sc].min()), x1[sc].max() - x0[sc].min(), y1[sc].max() - y0[sc].min(),
                           fill=False, edgecolor="white", lw=0.9, ls=(0, (4, 2.5)), zorder=3))
    order = [i for i in ev.orders()["oneshot"] if sc[i]]
    hits = 0
    for n, i in enumerate(order, 1):
        q = bool(ev.qual[i])
        hits += q
        w, h = x1[i] - x0[i], y1[i] - y0[i]
        if q:
            ax.add_patch(Rectangle((x0[i], y0[i]), w, h, facecolor=S.OURS, alpha=0.40, edgecolor="none", zorder=4))
        ax.add_patch(Rectangle((x0[i] + 3, y0[i] + 3), w - 6, h - 6, fill=False, edgecolor=S.OURS if q else "white", lw=1.6, zorder=5))
        ax.text(x0[i] + w / 2, y0[i] + h / 2, str(n), ha="center", va="center", fontsize=8, fontweight="bold",
                color="white", path_effects=S.DARK_HALO, zorder=6)
        if hits == 3:
            break
    print(f"panel a: {n} scans to the third qualifying tile, {n * ev.t_site / 60:.1f} min")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    S.scale_bar(ax, 5, px, loc="lower right")
    ax.legend(handles=[Line2D([], [], marker="s", ls="", mfc=S.OURS, mec=S.OURS, ms=6, label="scan met the request"),
                       Line2D([], [], marker="s", ls="", mfc="none", mec="white", ms=6, label="scan did not"),
                       Line2D([], [], ls=(0, (4, 2.5)), color="white", lw=0.9, label="AFM record (hidden)")],
              loc="upper right", fontsize=6.8, frameon=True, facecolor="#333333", framealpha=0.85, edgecolor="none",
              labelcolor="white", handletextpad=0.5, borderpad=0.5, handlelength=1.5)
    return n


def panel_b(ax, R):
    bh, gap = 0.19, 0.02
    ys = np.arange(len(FIELDS))[::-1].astype(float)
    for y, (key, _name) in zip(ys, FIELDS):
        free = R["by_field"][f"{key}|with_dominant"]["free"]
        for k, (p, _lab, color) in enumerate(POL):
            v = free[p]
            yy = y + (1.5 - k) * (bh + gap)
            ax.barh(yy, v, height=bh, color=color, zorder=2, lw=0)
            ax.text(v + 0.7, yy, f"{v:.0f}" if p != "oneshot" else f"{v:.0f} min", va="center", ha="left", fontsize=7,
                    color=S.INK, fontweight="bold" if p == "oneshot" else "regular")
    ax.set_yticks(ys)
    ax.set_yticklabels([n for _, n in FIELDS], fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.55, len(FIELDS) - 0.45)
    ax.set_xlim(0, 46)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("AFM minutes to three real targets", x=0.35)
    ax.legend(handles=[Patch(color=c, label=lab) for _p, lab, c in POL], loc="lower left", bbox_to_anchor=(-0.52, 1.03),
              ncol=2, columnspacing=1.4, labelspacing=0.3, handlelength=1.0, handleheight=0.8, handletextpad=0.4, borderaxespad=0, fontsize=7.2)


def main():
    S.setup()
    R = S.load_json("outputs/loop/results.json")
    fig = plt.figure(figsize=(S.WIDTH_IN, 2.5))
    ax_a = fig.add_axes([0.05, 0.03, 0.342, 0.89])
    ax_b = fig.add_axes([0.61, 0.15, 0.375, 0.65])
    panel_a(ax_a)
    panel_b(ax_b, R)
    for x, s in ((0.015, "a"), (0.43, "b")):
        fig.text(x, 0.995, s, fontsize=10, fontweight="bold", va="top", ha="left", color=S.INK)
    S.save(fig, "fig_summary")


if __name__ == "__main__":
    main()
