"""Baseline ledger rows on the SELECT region: classical integration (the documented default:
fimi.bsd.reconstruct, weighted Poisson, data-fitted geometry, no leak correction), the vendor's
saved height, and two classical variants (leak correction on; Frankot-Chellappa).

    .venv/bin/python -I scripts/overnight/baselines.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger  # noqa: E402
import protocol as P  # noqa: E402


def main():
    t0 = time.time()
    from fimi.bsd import reconstruct
    preds = {}
    with ledger.mac_lock():
        for s, f in P.FIELDS:
            k = P.fkey(s, f)
            r = P.classical(s, f)
            rl = reconstruct(s, f, leak_correction=True)
            d = P.baseline_preds(s, f)
            d["classical_leak"] = rl.height
            d["classical_fc"] = r.height_fc
            preds[k] = d
        ev = P.evaluate(preds, "select")
    (P.OUT / "evals").mkdir(parents=True, exist_ok=True)
    (P.OUT / "evals" / "baselines.json").write_text(json.dumps(ev, indent=1, default=float))
    wall = time.time() - t0
    notes = {"classical": ("classical", "baseline: fimi.bsd.reconstruct defaults (weighted Poisson, data-fitted geometry, no leak "
                                        "correction by LEAK_CORRECTION_RULE); the reference of every ratio"),
             "vendor": ("vendor", "baseline: the instrument's saved height map, as is"),
             "classical_leak": ("classical", "classical with leak correction on (off by the AFM-free rule)"),
             "classical_fc": ("classical", "classical, Frankot-Chellappa integration instead of weighted Poisson")}
    for m, (fam, note) in notes.items():
        row = {"name": m, "family": fam, "what_changed": note, "kind": "baseline", "status": "ok",
               "select": P.ledger_select(ev, m), "wall_s": wall}
        ledger.append(row)
        sm = row["select"]["summary"]
        print(f"{m}: geo {sm['geo_ratio_all']:.3f} / nodom {sm['geo_ratio_nodom']:.3f}; " +
              ", ".join(f"{k} {v['rmse_0.5-8']:.2f} nm (r 0.5-2 {v['r_0.5-2']:.2f}, 2-8 {v['r_2-8']:.2f}, df {v['rmse_df']:.1f}, "
                        f"gain {v['gain']:.2f}±{100 * v['gain_spread_rel']:.0f}%)" for k, v in row["select"]["fields"].items()))


if __name__ == "__main__":
    main()
