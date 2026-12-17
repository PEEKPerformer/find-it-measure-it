"""Figure 4: from a request to a measurement plan.
(a) The sponsor's example request on the brass field: top-ranked features (numbered by rank), the
existing AFM scan, and the two recommended AFM boxes. (b) Retrospective test with AFM hidden: AFM
time to find three qualifying sites for the planner and three baselines, per field and request.

Reads: outputs/planner/sponsor_20min/plan.json and ranked.csv, outputs/planner/retrospective.json,
outputs/registration/transforms.json, and the brass SE image (data/) through fimi.io.
Run:   .venv/bin/python -I scripts/figures/fig4_planning.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from fimi.io import load_sample  # noqa: E402
from fimi.registration import affine_for, apply_affine, load_transforms  # noqa: E402

PLAN = S.OUT / "planner" / "sponsor_20min"
N_RANK = 10
FIELDS = [("brass/main", "brass"), ("polymer/fine", "polymer, fine"), ("polymer/broad", "polymer, broad")]
QUERIES = [("roughest", "roughest"), ("highest_relief", "most relief"), ("smoothest", "smoothest"),
           ("sponsor", "sponsor request")]


def main():
    S.setup()
    plan = S.load_json("outputs/planner/sponsor_20min/plan.json")
    ranked = pd.read_csv(PLAN / "ranked.csv")
    retro = S.load_json("outputs/planner/retrospective.json")
    t = load_transforms()
    s = load_sample("brass")
    se, afm = s["main/se"], s["main/afm_trace"]

    fig = plt.figure(figsize=(S.WIDTH_IN, 3.0))
    ax = fig.add_axes([0.0, 0.02, 0.47, 0.90])
    bx = fig.add_axes([0.68, 0.13, 0.24, 0.77])

    # ---- (a) annotated SE field
    x0, x1, y0, y1 = se.extent
    dx, dy = se.pixel_size
    img = np.asarray(se.data, float)
    lo, hi = np.percentile(img, (1, 99.5))
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest",
              extent=(x0 - dx / 2, x1 + dx / 2, y1 + dy / 2, y0 - dy / 2))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    # existing AFM scan: its nominal rectangle through the measured affine
    A, _ = affine_for("brass", afm.key, t)
    ax0, ax1, ay0, ay1 = afm.extent
    cx = np.array([ax0, ax1, ax1, ax0, ax0]); cy = np.array([ay0, ay0, ay1, ay1, ay0])
    px_, py_ = apply_affine(A, cx, cy)
    ax.plot(px_, py_, color="white", lw=1.0, ls=(0, (3, 2)), path_effects=[S.pe.withStroke(linewidth=2.0, foreground="black")])
    ax.text(x0 + 0.8, y1 - 0.8, "existing AFM scan", color="white", fontsize=7.5, ha="left", va="bottom",
            path_effects=S.DARK_HALO)
    # recommended boxes
    for a in plan["actions"]:
        (cxr, cyr), (w, h) = a["center_ref_um"], a["size_um"]
        ax.add_patch(plt.Rectangle((cxr - w / 2, cyr - h / 2), w, h, fill=False, ec=S.OURS, lw=1.6, clip_on=False,
                                   path_effects=[S.pe.withStroke(linewidth=3.0, foreground="white")], zorder=5))
        left = a["n"] == 1
        ax.text(cxr - w / 2 - 0.35 if left else cxr + w / 2 + 0.35, cyr - h / 2 + 0.2, f"{a['time_s'] / 60:.1f} min",
                fontsize=7.5, ha="right" if left else "left", va="top", color=S.INK, path_effects=S.HALO, zorder=6)
    served = {f for a in plan["actions"] for f in a["features"]}
    # markers at each feature's site point (inside its mask); its centroid can lie beside it
    if {"site_x_um", "site_y_um"} <= set(ranked.columns):
        ranked = ranked.assign(cx_um=ranked.site_x_um.fillna(ranked.cx_um), cy_um=ranked.site_y_um.fillna(ranked.cy_um))
    top = ranked.sort_values("rank").head(N_RANK)
    for _, r in ranked[ranked.feature_id.isin(served)].iterrows():
        ax.plot(r.cx_um, r.cy_um, "o", ms=4.2, color=S.OURS, mec="white", mew=0.8, zorder=7)
    for _, r in top.iterrows():
        if r.feature_id in served:
            mk = dict(color=S.OURS, mec="white", mew=0.8)
        else:
            mk = dict(mfc="white", mec=S.INK, mew=0.8)
        ax.plot(r.cx_um, r.cy_um, "o", ms=4.2, zorder=8, **mk)
        inbox = r.feature_id in served           # label to the lower left, clear of the box edge and other sites
        ax.text(r.cx_um - 0.35 if inbox else r.cx_um + 0.45, r.cy_um + 0.35 if inbox else r.cy_um - 0.35,
                f"{int(r['rank'])}", fontsize=7.5, ha="right" if inbox else "left", va="top" if inbox else "bottom",
                path_effects=S.HALO, zorder=9)
    S.scale_bar(ax, 5, 1.0, loc="lower right", pad_frac=0.05)
    h = [Line2D([], [], marker="o", ls="", ms=4.2, color=S.OURS, mec="white", label="to scan"),
         Line2D([], [], marker="o", ls="", ms=4.2, mfc="white", mec=S.INK, label="already in AFM"),
         Line2D([], [], color=S.OURS, lw=1.6, label="recommended box")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=1.4, handletextpad=0.3,
               columnspacing=1.0, borderaxespad=0.2)
    fig.text(0.0, 0.985, "a", fontsize=10, fontweight="bold", va="top", ha="left")
    for lg in fig.legends:
        lg.set_bbox_to_anchor((0.03, 1.0), transform=fig.transFigure)

    # ---- (b) retrospective: AFM minutes to find three qualifying sites
    rows, y, ylab, yt, heads = [], 0, [], [], []
    for fk, flab in FIELDS:
        heads.append((y, flab))
        y += 1
        for qk, qlab in QUERIES:
            if qk not in retro[fk]["queries"]:
                continue
            p = retro[fk]["queries"][qk]["pooled"]
            rows.append((y, p))
            ylab.append(qlab); yt.append(y)
            y += 1
        y += 0.3
    for yy, p in rows:
        pl, rnd, wf, orc = (p["time_planner_min"], p["time_random_median_min"], p["time_whole_field_min"],
                            p["time_oracle_min"])
        bx.plot([pl, rnd], [yy, yy], color=S.AXIS, lw=0.8, zorder=1)
        bx.plot(orc, yy, "|", ms=7, mew=1.3, color=S.INK, zorder=2)
        bx.plot(wf, yy, "s", ms=4.0, mfc="white", mec=S.INK2, mew=1.0, zorder=3)
        bx.plot(rnd, yy, "o", ms=4.4, color=S.INK2, zorder=3)
        bx.plot(pl, yy, "o", ms=4.6, color=S.OURS, zorder=4)
        bx.text(61.5, yy, f"{rnd / pl:.1f}×", fontsize=7.5, ha="left", va="center", color=S.INK)
    for yy, flab in heads:
        bx.text(-1.5, yy, flab, fontsize=8, ha="right", va="center", fontweight="bold", transform=bx.transData)
    bx.set_yticks(yt)
    bx.set_yticklabels(ylab)
    bx.set_ylim(y - 0.6, -0.6)
    bx.set_xlim(0, 60)
    bx.set_xticks([0, 20, 40, 60])
    bx.tick_params(axis="y", length=0)
    bx.spines["left"].set_visible(False)
    bx.grid(axis="x")
    bx.set_axisbelow(True)
    bx.set_xlabel("AFM time to find 3 (min)")
    bx.text(61.5, 0.15, "random\n÷ planner", fontsize=7, ha="left", va="center", color=S.INK2)
    h = [Line2D([], [], marker="o", ls="", ms=4.6, color=S.OURS, label="planner"),
         Line2D([], [], marker="o", ls="", ms=4.4, color=S.INK2, label="random"),
         Line2D([], [], marker="s", ls="", ms=4.0, mfc="white", mec=S.INK2, label="whole field"),
         Line2D([], [], marker="|", ls="", ms=7, mew=1.3, color=S.INK, label="oracle")]
    bx.legend(handles=h, loc="lower left", bbox_to_anchor=(-0.62, 1.0), ncol=4, handletextpad=0.2,
              columnspacing=0.8, borderaxespad=0.2)
    fig.text(0.50, 0.985, "b", fontsize=10, fontweight="bold", va="top", ha="left")
    S.save(fig, "fig4_planning")
    for a in plan["actions"]:
        print(f"  box {a['n']}: center {a['center_ref_um']} size {a['size_um']} time {a['time_s']:.0f} s stage {a['command']}")
    for yy, p in rows:
        print(f"  row {yy}: planner {p['time_planner_min']:.1f}, random {p['time_random_median_min']:.1f}, "
              f"whole {p['time_whole_field_min']:.1f}, oracle {p['time_oracle_min']:.1f}, "
              f"ratio {p['time_random_median_min'] / p['time_planner_min']:.2f}")


if __name__ == "__main__":
    main()
