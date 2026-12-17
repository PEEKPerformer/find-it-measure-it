"""Figure 6: the closed loop on the replay twin.

    .venv/bin/python -I scripts/figures/fig6_loop.py

a  brass field (SE) with the sequential planner's measurement sequence for the sponsor request, numbered
b  AFM minutes to 3 targets for every policy, per field and request (mean over four tile-grid offsets)
c  learning curve: error of the field-wide roughness prediction on never-measured tiles against AFM minutes

Reads outputs/loop/results.json (scripts/run_loop.py) and the SE image of the brass field.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import _style as S  # noqa: E402

FIELDS = [("brass/main", "brass"), ("polymer/fine", "polymer, fine"), ("polymer/broad", "polymer, broad"), ("wire/60um", "Nb$_3$Sn wire")]
REQ = {"roughest": "roughest", "highest_relief": "most relief", "smoothest": "smoothest", "sponsor": "Cu-rich + relief"}
# policy -> (label, marker, face, edge, size, row offset)
POL = [
    ("oracle", "oracle (3 boxes)", "|", S.AXIS, S.AXIS, 55, 0.0),
    ("random", "random order", "x", S.INK2, S.INK2, 16, 0.26),
    ("raster", "raster", "4", S.INK2, S.INK2, 26, 0.26),
    ("serpentine", "serpentine", "3", S.INK2, S.INK2, 26, 0.26),
    ("whole_field", "whole-field AFM scan", "|", S.STAGE, S.STAGE, 75, 0.0),
    ("vendor_bsd", "vendor BSD height", "D", "white", S.VENDOR, 15, -0.26),
    ("se_texture", "SE texture (operator)", "v", S.INK, S.INK, 20, -0.26),
    ("static_prior", "sequential model, never updated", "o", "white", S.OURS, 9, 0.13),
    ("seq_shipping", "sequential, no BSD (shipping)", "^", "white", S.OURS, 20, 0.13),
    ("seq_greedy", "sequential, no lookahead", ".", S.OURS, S.OURS, 22, -0.13),
    ("oneshot", "one-shot planner", "s", "white", S.OURS, 24, 0.0),
    ("seq_lookahead", "sequential planner", "o", S.OURS, S.OURS, 26, 0.0),
]


def panel_a(ax, R):
    from fimi.twin import load_field_maps
    m = load_field_maps("brass", "main")
    img, px = np.asarray(m.se_image, float), m.px
    lo, hi = np.nanpercentile(img, [1, 99])
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    tr = [t for t in R["cells"]["brass/main|sponsor|with_dominant"]["trace_offset0"]["seq_lookahead"] if t["status"] == "ok"]
    k3 = None
    hits = 0
    for n, t in enumerate(tr, 1):
        q = bool(t.get("qualifies"))
        hits += q
        if q and hits == 3 and k3 is None:
            k3 = n
        w = t["w_um"] / px
        x0, y0 = t["x_um"] / px - w / 2, t["y_um"] / px - w / 2
        after = k3 is not None and n > k3
        if q:
            ax.add_patch(Rectangle((x0, y0), w, w, facecolor=S.OURS, alpha=0.38, edgecolor="none", zorder=4))
        ax.add_patch(Rectangle((x0 + 3, y0 + 3), w - 6, w - 6, fill=False, edgecolor=S.OURS if q else "white",
                               lw=1.5 if q else 1.0, ls="-" if not after else (0, (2, 1.5)), zorder=5))
        ax.text(x0 + w / 2, y0 + w / 2, str(n), ha="center", va="center", fontsize=7.5, fontweight="bold",
                color="white", path_effects=S.DARK_HALO, zorder=6)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    S.scale_bar(ax, 5, px, loc="lower right")
    ax.set_title(f"Brass, request “Cu-rich + relief”: boxes in the\norder measured; 3rd target at box {k3} (dashed: after it)",
                 fontsize=8, pad=4)
    ax.legend(handles=[Line2D([], [], marker="s", ls="", mfc=S.OURS, mec=S.OURS, ms=6, label="qualifies (AFM)"),
                       Line2D([], [], marker="s", ls="", mfc="none", mec="white", ms=6, label="does not")],
              loc="upper right", fontsize=7, frameon=True, facecolor="#444444", edgecolor="none", labelcolor="white",
              handletextpad=0.3, borderpad=0.4)
    S.panel_label(ax, "a", x=-0.01, y=1.1)


def panel_b(ax, R):
    rows, labels, seps = [], [], []
    y = 0
    for fld, fname in FIELDS:
        keys = [k for k in R["cells"] if k.startswith(fld + "|") and k.endswith("|with_dominant")]
        keys = sorted(keys, key=lambda k: list(REQ).index(k.split("|")[1]))
        for k in keys:
            rows.append((y, R["cells"][k]))
            labels.append((y, REQ[k.split("|")[1]]))
            y += 1
        seps.append((y - len(keys), y - 1, fname))
        y += 0.5
    for yy, c in rows:
        ax.axhspan(yy - 0.45, yy + 0.45, color=S.SHADE, lw=0, zorder=0)
        for p, _lab, mk, fc, ec, sz, dy in POL:
            m = c["minutes"][p]
            if m["mean"] is None:
                continue
            if p in ("seq_lookahead", "oneshot", "se_texture") and m["max"] - m["min"] > 0.05:
                ax.plot([m["min"], m["max"]], [yy + dy] * 2, color=ec, lw=0.7, alpha=0.55, zorder=2, solid_capstyle="butt")
            ax.scatter([m["mean"]], [yy + dy], marker=mk, s=sz, facecolors=fc, edgecolors=ec,
                       linewidths=1.6 if mk == "|" else (0.9 if mk in "x43" else 1.0), zorder=4 if p.startswith("seq_look") else 3)
    ax.set_xscale("log")
    ax.set_xlim(4.3, 95)
    ax.set_xticks([5, 7, 10, 15, 20, 30, 50, 80])
    ax.set_xticklabels(["5", "7", "10", "15", "20", "30", "50", "80"])
    ax.minorticks_off()
    ax.set_ylim(y - 0.9, -0.7)
    ax.set_yticks([yy for yy, _ in labels])
    ax.set_yticklabels([s for _, s in labels])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", zorder=1)
    ax.set_axisbelow(True)
    for y0, y1, name in seps:
        ax.text(-0.215, (y0 + y1) / 2, name, transform=ax.get_yaxis_transform(), rotation=90, ha="center", va="center",
                fontsize=8, fontweight="bold")
    ax.set_xlabel("AFM minutes to find 3 qualifying tiles (mean of 4 tile-grid offsets; bar: range)")
    hs = [Line2D([], [], marker=mk, ls="", mfc=fc, mec=ec, ms=np.sqrt(sz) * 1.05, mew=1.6 if mk == "|" else 1.0, label=lab)
          for _p, lab, mk, fc, ec, sz, _dy in POL[::-1]]
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.36, -0.105), ncol=4, columnspacing=0.9, handletextpad=0.3,
              fontsize=7.5)
    S.panel_label(ax, "b", x=-0.235, y=1.0)


def panel_c(axs, axl, R):
    for ax, (fld, fname) in zip(axs.ravel(), FIELDS):
        cu = R["cells"][f"{fld}|roughest|with_dominant"]["curves"]
        sq = cu["seq_lookahead"]
        x = [p["minutes"] for p in sq]
        ax.plot(x, [100 * p["mare"] for p in sq], color=S.OURS, lw=1.4, zorder=4)
        for p in sq:
            if p.get("mare_ci95"):
                ax.plot([p["minutes"]] * 2, [100 * v for v in p["mare_ci95"]], color=S.OURS, lw=0.9, zorder=3)
                ax.scatter([p["minutes"]], [100 * p["mare"]], s=9, color=S.OURS, zorder=5, clip_on=False)
        rl = cu["random+learner"]
        ax.plot([p["minutes"] for p in rl], [100 * p["mare"] for p in rl], color=S.INK, lw=1.0, ls=(0, (4, 1.5)), zorder=3)
        nm = [(p["minutes"], 100 * p["mare_mean_so_far"]) for p in rl if p.get("mare_mean_so_far") is not None]
        ax.plot([a for a, _ in nm], [b for _, b in nm], color=S.INK2, lw=0.8, ls=":", zorder=2)
        st = cu.get("oneshot_static")
        if st:
            ax.axhline(100 * st["mare"], color=S.OURS, lw=0.8, ls=(0, (1, 1)), zorder=2)
            ax.scatter([0], [100 * st["mare"]], marker="s", s=20, facecolors="white", edgecolors=S.OURS, zorder=6, clip_on=False)
        ax.set_yscale("log")
        ax.set_ylim(9, 330)
        ax.set_yticks([10, 30, 100, 300])
        ax.set_yticklabels(["10", "30", "100", "300"])
        ax.minorticks_off()
        ax.set_xlim(0, 27.5)
        ax.set_xticks([0, 10, 20])
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.text(0.97, 0.94, fname, transform=ax.transAxes, ha="right", va="top", fontsize=8, path_effects=S.HALO)
    for ax in axs[:, 1]:
        ax.set_yticklabels([])
    for ax in axs[0, :]:
        ax.set_xticklabels([])
    for ax in axs[1, :]:
        ax.set_xlabel("AFM minutes", labelpad=1)
    axs[1, 0].set_ylabel("error of predicted roughness on\ntiles not yet measured (median, %)", y=1.05)
    hs = [Line2D([], [], color=S.OURS, lw=1.4, marker="o", ms=3, label="sequential planner (95 % bars)"),
          Line2D([], [], color=S.INK, lw=1.0, ls=(0, (4, 1.5)), label="same model, random tiles"),
          Line2D([], [], color=S.OURS, lw=0.8, ls=(0, (1, 1)), marker="s", mfc="white", ms=4.5, label="one-shot planner (static)"),
          Line2D([], [], color=S.INK2, lw=0.8, ls=":", label="no model: mean of measured")]
    axl.axis("off")
    axl.legend(handles=hs, loc="center right", bbox_to_anchor=(1.0, 0.5), ncol=2, columnspacing=0.8, handlelength=2.0,
               fontsize=7, handletextpad=0.4, borderaxespad=0)
    S.panel_label(axl, "c", x=-0.3, y=0.35)


def main():
    S.setup()
    R = S.load_json("outputs/loop/results.json")
    fig = plt.figure(figsize=(S.WIDTH_IN, 7.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.55, 4.3], width_ratios=[2.75, 3.3], left=0.035, right=0.985, top=0.945,
                          bottom=0.125, hspace=0.2, wspace=0.36)
    panel_a(fig.add_subplot(gs[0, 0]), R)
    sub = gs[0, 1].subgridspec(3, 2, height_ratios=[0.26, 1, 1], hspace=0.12, wspace=0.08)
    axs = np.array([[fig.add_subplot(sub[i + 1, j]) for j in range(2)] for i in range(2)])
    panel_c(axs, fig.add_subplot(sub[0, :]), R)
    gb = gs[1, :].subgridspec(1, 1)
    axb = fig.add_subplot(gb[0, 0])
    p = axb.get_position()
    axb.set_position([p.x0 + 0.21, p.y0, p.width - 0.21, p.height])
    panel_b(axb, R)
    S.save(fig, "fig6_loop")


if __name__ == "__main__":
    main()
