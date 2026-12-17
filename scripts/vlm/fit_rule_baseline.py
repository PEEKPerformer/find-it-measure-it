#!/usr/bin/env python3
"""Fit the simple threshold rule (`fimi.vlm_data.rule_predict`) on SIMULATED TRAINING examples only.

Inputs: <sim-dir>/train_meta.jsonl (measured statistics of every training example, written by
make_sim_vlm_data.py). The rule uses only the channels shown in each example (a statistic is NaN
when its channel is absent). The four thresholds are chosen by exhaustive grid search maximizing
contrast_cause accuracy on the training split; ties are broken toward the smallest thresholds.
The fitted thresholds are then frozen and applied to val, shifted and the real set by eval_vlm.py.

    .venv/bin/python -I scripts/vlm/fit_rule_baseline.py --sim-dir outputs/vlm/sim_meta
Writes outputs/vlm/rule_thresholds.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["topography", "composition", "both", "undetermined"]


def arrays(meta):
    g = lambda k: np.array([m["stats"].get(k) if m["stats"].get(k) is not None else np.nan for m in meta], float)
    return g("slope_z"), g("sum_z"), g("eds_z")


def predict(sz, su, ez, t, c, r, e):
    T = np.isfinite(sz) & (sz >= t)
    C1 = np.isfinite(su) & (np.abs(su) >= c) & (~np.isfinite(sz) | (sz < r * np.abs(su)))
    C2 = np.isfinite(ez) & (np.abs(ez) >= e)
    C = C1 | C2
    out = np.full(sz.shape, 3)
    out[T & ~C] = 0
    out[C & ~T] = 1
    out[T & C] = 2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-dir", type=Path, default=ROOT / "outputs" / "vlm" / "sim_meta")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "vlm" / "rule_thresholds.json")
    a = ap.parse_args()
    meta = [json.loads(l) for l in open(a.sim_dir / "train_meta.jsonl")]
    y = np.array([CLASSES.index(m["label"]["contrast_cause"]) for m in meta])
    sz, su, ez = arrays(meta)
    grid_t = np.arange(0.0, 12.01, 0.25)
    grid_c = np.arange(0.5, 12.01, 0.5)
    grid_r = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 1e9])
    grid_e = np.arange(0.5, 12.01, 0.5)
    best = (-1, None)
    for t, c, r, e in itertools.product(grid_t, grid_c, grid_r, grid_e):
        acc = float(np.mean(predict(sz, su, ez, t, c, r, e) == y))
        if acc > best[0] + 1e-12:
            best = (acc, (t, c, r, e))
    t, c, r, e = best[1]
    thr = {"t": float(t), "c": float(c), "r": float(r), "e": float(e)}
    out = {"thresholds": thr, "train_accuracy": round(best[0], 4), "n_train": len(meta),
           "grid": {"t": [float(grid_t[0]), float(grid_t[-1]), 0.25], "c": [float(grid_c[0]), float(grid_c[-1]), 0.5],
                    "r": grid_r.tolist(), "e": [float(grid_e[0]), float(grid_e[-1]), 0.5]},
           "rule": "relief = slope_z >= t; composition = (|sum_z| >= c and slope_z < r |sum_z|) or |eds_z| >= e"}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
