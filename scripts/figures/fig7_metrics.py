"""Figure 7: detection recall against feature size, and segmentation / classification agreement of
the fast electron channels with the slow references (AFM, EDS, FIRE).

    .venv/bin/python -I scripts/figures/fig7_metrics.py

Reads outputs/metrics/{detect,brass,wire,polymer}.json (scripts/metrics/run_metrics.py).
Writes docs/figures/fig7_metrics.png and .pdf.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

M = S.OUT / "metrics"
GRAY = "#8a8a8a"
FIELDS = [("brass/main", "Brass"), ("polymer/fine", "Polymer, fine"), ("polymer/broad", "Polymer, broad")]
BIN_LABELS = ["<0.2", "0.2\nto\n0.35", "0.35\nto\n0.5", "0.5\nto 1", "1\nto 2", ">2"]


def load(name):
    return json.loads((M / f"{name}.json").read_text())


def recall_panel(ax, d, title, first):
    x = np.arange(len(BIN_LABELS))
    for key, color, marker, ls, label, dx in (("fimi_fast", S.OURS, "o", "-", "fimi detector on SE + BSD", -0.08),
                                              ("otsu_se", GRAY, "s", "--", "Otsu threshold on SE (baseline)", 0.08)):
        bins = d[key]["recall_by_size"]
        ok = np.array([b["n"] >= 3 for b in bins])
        r = np.array([b["recall"] if b["n"] else np.nan for b in bins], float)
        lo = np.array([b["ci"][0] if b["n"] else np.nan for b in bins], float)
        hi = np.array([b["ci"][1] if b["n"] else np.nan for b in bins], float)
        ax.errorbar(x[ok] + dx, r[ok], yerr=[np.clip(r[ok] - lo[ok], 0, None), np.clip(hi[ok] - r[ok], 0, None)], color=color, marker=marker, ms=3.5, lw=1.2,
                    ls=ls, elinewidth=0.7, capsize=0, label=label, zorder=3 if key == "fimi_fast" else 2)
        if key == "fimi_fast":
            for xi, b in zip(x, bins):
                ax.text(xi, 1.06, f"{b['n']}", ha="center", va="bottom", fontsize=6.5, color=S.INK2)
    ax.axhline(0.5, color=S.GRID, lw=0.6, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(BIN_LABELS, fontsize=6.5, linespacing=0.95)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_yticks([0, 0.5, 1.0])
    if not first:
        ax.set_yticklabels([])
    s = d["fimi_fast"]["strict"]
    b = d["otsu_se"]["strict"]
    ax.set_title(f"{title}\nprecision {s['precision']:.2f}, recall {s['recall']:.2f}\n(Otsu: {b['precision']:.2f}, {b['recall']:.2f})",
                 fontsize=7.5, linespacing=1.25, pad=13)


def lumping_panel(ax, seg):
    """Wire: EDS-distinct filaments held by each detected filament feature (erosion 0.5 um)."""
    h = seg["erosion_0.5um"]["shipped_table_filament_features"]["eds_filaments_per_feature_hist"]
    keys = ["0", "1", "2", "3", "4+"]
    v = [h[k] for k in keys]
    cols = [GRAY, S.OURS, S.VENDOR, S.VENDOR, S.VENDOR]
    ax.bar(range(len(keys)), v, color=cols, width=0.7, zorder=2)
    for i, n in enumerate(v):
        ax.text(i, n + 3, str(n), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys)
    ax.set_ylim(0, max(v) * 1.18)
    ax.set_yticks([0, 50, 100, 150])
    ax.set_xlabel("EDS-distinct filaments\nper detected feature", fontsize=7.5)
    ax.set_ylabel("Filament features", labelpad=2)
    n2 = sum(v[2:])
    ax.set_title(f"Wire\n{n2} of {sum(v)} features\nhold 2 or more", fontsize=7.5, linespacing=1.25, pad=13)


def confusion_panel(ax, cm, row_names, col_names, title, xlabel, ylabel):
    """cm[i][j]: predicted i, reference j. Shown as column-normalized shares (of each reference class)."""
    cm = np.asarray(cm, float)
    share = cm / cm.sum(0, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{share[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if share[i, j] > 0.55 else S.INK)
    ax.set_xticks(range(len(col_names))); ax.set_xticklabels(col_names, fontsize=7)
    ax.set_yticks(range(len(row_names))); ax.set_yticklabels(row_names, fontsize=7)
    ax.set_xlabel(xlabel, fontsize=7.5); ax.set_ylabel(ylabel, fontsize=7.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=7.5)


def main():
    S.setup()
    det, brass, wire, poly = load("detect"), load("brass"), load("wire"), load("polymer")
    fig = plt.figure(figsize=(S.WIDTH_IN, 5.9))
    lab = lambda x, y, t: fig.text(x, y, t, fontsize=10, fontweight="bold", va="bottom", ha="left", color=S.INK)
    # ---- a: recall of AFM-detected features against their size, three fields
    y0, h, w = 0.62, 0.195, 0.195
    axes = [fig.add_axes([0.075 + i * (w + 0.022), y0, w, h]) for i in range(3)]
    for i, (ax, (key, title)) in enumerate(zip(axes, FIELDS)):
        recall_panel(ax, det[key], title, i == 0)
    axes[0].set_ylabel("Recall of AFM features")
    axes[1].set_xlabel("Equivalent diameter of the AFM feature (µm). Gray numbers: AFM features in the bin", labelpad=3)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.62), ncol=2, columnspacing=1.5, handlelength=2.4, borderaxespad=0)
    lab(0.012, 0.955, "a")
    # ---- b: wire, filaments lumped per feature
    axw = fig.add_axes([0.81, y0, 0.175, h])
    lumping_panel(axw, wire["filament_segmentation"])
    lab(0.735, 0.955, "b")
    # ---- c: Dice of the fast-channel segmentation against the slow reference, with baseline
    ax = fig.add_axes([0.255, 0.085, 0.24, 0.285])
    b = brass["fimi_fast_left_right"]
    rows = [
        ("Brass β phase\nvs EDS Zn fraction", brass["fimi_fast_left_right"], brass["baselines"]["otsu_se_at_eds_resolution"]),
        ("Wire Nb filament core\nvs EDS class", wire["nb_core_vs_rest"]["fimi_se"], wire["nb_core_vs_rest"]["otsu_se_raw"]),
        ("Polymer soft domain\nvs FIRE stiffness", poly["polymer/fine"]["vs_fire_soft"]["fimi_fast"],
         poly["polymer/fine"]["vs_fire_soft"]["otsu_se_dark"]),
        ("Polymer raised region\nvs AFM height", poly["polymer/broad"]["otsu_smoothed_bsd_contrast_dark"],
         poly["polymer/broad"]["otsu_raw_se_dark"]),
    ]
    y = np.arange(len(rows))[::-1]
    for yi, (name, ours, base) in zip(y, rows):
        for off, r, color, lb in ((0.17, ours, S.OURS, "Fast channels, settings chosen on the other half"),
                                  (-0.17, base, GRAY, "Otsu threshold on raw SE (baseline)")):
            v = r["dice"]
            ax.barh(yi + off, v, height=0.3, color=color, label=lb if yi == y[0] else None, zorder=2)
            ci = (r.get("ci") or {}).get("dice")
            if ci:
                ax.plot(ci, [yi + off] * 2, color=S.INK, lw=0.8, zorder=3)
            ax.text(max(v, ci[1] if ci else v) + 0.025, yi + off, f"{v:.2f}", va="center", fontsize=7, color=S.INK)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    ax.set_xlim(0, 1.16); ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel("Dice against the slow reference\n(line: 95 % block bootstrap)")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.92, 1.03), ncol=1, handlelength=1.2, borderaxespad=0)
    lab(0.012, 0.455, "c")
    # ---- d: brass confusion
    ax = fig.add_axes([0.59, 0.13, 0.14, 0.14 * S.WIDTH_IN / 5.9])
    cm = np.array(b["confusion"], float)              # [[tn, fn], [fp, tp]] : rows prediction (alpha, beta)
    confusion_panel(ax, cm, ["α", "β"], ["α", "β"], f"Brass: accuracy {b['accuracy']:.2f}",
                    "EDS phase\n(columns sum to 1)", "BSD-sum call")
    lab(0.53, 0.455, "d")
    # ---- e: wire confusion
    ax = fig.add_axes([0.835, 0.13, 0.15, 0.15 * S.WIDTH_IN / 5.9])
    w3 = wire["three_class"]["fimi_se"]
    names = ["mixed", "Nb", "Cu"]
    confusion_panel(ax, w3["confusion"], names, names, f"Wire: accuracy {w3['accuracy']:.2f}",
                    "EDS class\n(columns sum to 1)", "SE call")
    lab(0.765, 0.455, "e")
    S.save(fig, "fig7_metrics")


if __name__ == "__main__":
    main()
