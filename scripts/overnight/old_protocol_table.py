"""Old whole-overlap protocol (scripts/eval_recon_real.py: fimi.calibrate.score_heights, spatial halves of
the whole AFM overlap, 4 folds, 512/64 px tiles) for the smoke model and the three full seeds, as a
markdown table. Reads only the eval_real.json files.

    .venv/bin/python -I scripts/overnight/old_protocol_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = [("smoke", ROOT / "outputs/nn/real/eval_real.json")] + \
       [(f"full_s{k}", ROOT / f"outputs/nn/real_full_s{k}/eval_real.json") for k in range(3)]
FIELDS = [("brass_main", "brass"), ("polymer_fine", "fine"), ("polymer_broad", "broad")]


def cell(h, band=None):
    if band is None:
        return f"{h['r']:.3f} / {h['rmse_nm']:.1f}"
    b = h["band"][band]
    return f"{b['r']:.3f} / {b['rmse_nm']:.1f}"


def main():
    have = [(n, json.loads(p.read_text())) for n, p in RUNS if p.exists()]
    print("| field | method | all | 0.5–2 µm | 2–8 µm | > 8 µm | gain | cov68 / cov95 |")
    print("|---|---|---|---|---|---|---|---|")
    for fk, short in FIELDS:
        first = True
        ref = have[0][1]["fields"][fk]["score"]["methods"]
        for n, d in have:
            f = d["fields"][fk]
            h = f["score"]["methods"]["neural"]["holdout"]
            u = f.get("neural_uncertainty_vs_afm", {})
            print(f"| {short if first else ''} | {n} | {cell(h)} | {cell(h, '0.5-2')} | {cell(h, '2-8')} | {cell(h, '>8')} | "
                  f"{h['gain']:.2f} | {u.get('cov68', float('nan')):.2f} / {u.get('cov95', float('nan')):.2f} |")
            first = False
        for m in ("classical", "classical_leak", "vendor"):
            if m in ref:
                h = ref[m]["holdout"]
                print(f"| | {m} | {cell(h)} | {cell(h, '0.5-2')} | {cell(h, '2-8')} | {cell(h, '>8')} | {h['gain']:.2f} | |")
    print(f"\nruns found: {[n for n, _ in have]}; cells are hold-out r / RMSE (nm)")


if __name__ == "__main__":
    main()
