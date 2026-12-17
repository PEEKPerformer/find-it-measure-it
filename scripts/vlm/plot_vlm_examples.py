#!/usr/bin/env python3
"""Figure: what the contrast explainer sees. Simulated val examples (one per label class, SE+sum+slopes
subset) above real test examples (first feature per field in sha1 order, variant A). Both rows come
from the same `fimi.vlm_data.render_feature`. LOCAL ONLY (real rows are sponsor-derived).

    .venv/bin/python -I scripts/vlm/plot_vlm_examples.py
Writes outputs/vlm/eval/examples_sim_vs_real.png.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "outputs/vlm/sim_data"
REAL = ROOT / "outputs/vlm/real_data"
OUT = ROOT / "outputs/vlm/eval/examples_sim_vs_real.png"


def load(p):
    return [json.loads(l) for l in open(p)]


def main():
    sim = {r["id"]: r for r in load(SIM / "val.jsonl")}
    smeta = load(ROOT / "outputs/vlm/sim_meta/val_meta.jsonl")
    rows = []
    for cls in ("topography", "composition", "both", "undetermined"):
        m = next(m for m in sorted(smeta, key=lambda m: m["id"]) if m["subset"] == "se_sum_slopes"
                 and m["label"]["contrast_cause"] == cls)
        r = sim[m["id"]]
        a = json.loads(r["answer"])
        rows.append((SIM, r, f"SIM {m['kind']}/{m['type']}, minor {m['minor_um']:.2f} um -> label {cls} "
                              f"({a['confidence']}); evidence: {'; '.join(a['evidence'])}"))
    real = {r["id"]: r for r in load(REAL / "real_A.jsonl")}
    rmeta = [m for m in load(REAL / "real_meta.jsonl") if m["variant"] == "A" and m["in_subsample"]]
    for f in ("main", "fine", "broad", "60um"):
        m = sorted((m for m in rmeta if m["field"] == f), key=lambda m: m["sha"])[0]
        rows.append((REAL, real[m["id"]], f"REAL {m['sample']}/{m['field']} {m['kind']}, minor {m['minor_um']:.2f} um "
                                           f"-> reference {m['ref']} (basis: {m['ref_basis']})"))
    fig, axes = plt.subplots(len(rows), 4, figsize=(8, 2.35 * len(rows)))
    for i, (d, r, title) in enumerate(rows):
        for k in range(4):
            ax = axes[i, k]
            ax.axis("off")
            if k < len(r["images"]):
                im = r["images"][k]
                ax.imshow(Image.open(d / im["path"]), cmap="gray", vmin=0, vmax=255)
                ax.set_title(im["label"], fontsize=7, pad=2)
        axes[i, 0].text(0, -0.2, textwrap.fill(title, 120), transform=axes[i, 0].transAxes, fontsize=6,
                        va="top", family="monospace")
    fig.subplots_adjust(hspace=0.55, wspace=0.03)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=120, bbox_inches="tight")
    print(OUT)


if __name__ == "__main__":
    main()
