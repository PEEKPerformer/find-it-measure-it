"""Gap 3 check on SYNTHETIC training draws only (no real data): how much of the true height variance
sits at wavelengths above 8 um, and how many scenes contain a labeled feature wider than 8 um,
for a simulator config. Writes outputs/overnight/v2_longwave_stats.json.

  python scripts/overnight/v2_longwave_stats.py --configs configs/sim_full.json configs/sim_v2.json --n 300 --size 512 --procs 31
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def _one(job):
    from fimi import sim
    cfg_path, i, size = job
    o = sim.simulate(np.random.default_rng([5, i]), size, cfg=sim.load_config(str(ROOT / cfg_path)))
    h = o["truth"]["height"].astype(float) * 1000.0                      # nm
    p = float(o["meta"]["pixel_um"])
    ny, nx = h.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    A = np.c_[np.ones(h.size), xx.ravel(), yy.ravel()]
    h = h - (A @ np.linalg.lstsq(A, h.ravel(), rcond=None)[0]).reshape(h.shape)   # plane removed
    w = np.outer(np.hanning(ny), np.hanning(nx))
    F = np.abs(np.fft.fft2(h * w)) ** 2
    fy = np.fft.fftfreq(ny, p)[:, None]; fx = np.fft.fftfreq(nx, p)[None, :]
    f = np.hypot(fx, fy)
    tot = F[f > 0].sum()
    frac_gt8 = float(F[(f > 0) & (f < 1 / 8.0)].sum() / tot) if tot > 0 else 0.0
    feats = o["truth"]["features"]
    sides = [((ft["bbox"][2] - ft["bbox"][0]) * p, (ft["bbox"][3] - ft["bbox"][1]) * p) for ft in feats if "bbox" in ft]
    return {"config": cfg_path, "i": i, "pixel_um": p, "frame_um": nx * p, "kind": o["truth"]["kind"],
            "var_frac_gt8um": frac_gt8, "rms_nm": float(h.std()),
            "n_features": len(sides),
            "n_feat_long_gt8": int(sum(max(s) > 8 for s in sides)),
            "n_feat_short_gt8": int(sum(min(s) > 8 for s in sides)),
            "broad_step": int(any(ft.get("type") == "broad_step" for ft in feats))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["configs/sim_full.json", "configs/sim_v2.json"])
    ap.add_argument("--n", type=int, default=300); ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    from multiprocessing import Pool
    jobs = [(c, i, a.size) for c in a.configs for i in range(a.n)]
    t0 = time.time()
    with Pool(a.procs) as pool:
        res = pool.map(_one, jobs, chunksize=2)
    summ = {}
    for c in a.configs:
        R = [r for r in res if r["config"] == c]
        v = np.array([r["var_frac_gt8um"] for r in R])
        nf = sum(r["n_features"] for r in R)
        summ[c] = {"n_scenes": len(R), "var_frac_gt8um_mean": float(v.mean()), "var_frac_gt8um_median": float(np.median(v)),
                   "scenes_with_var_frac_gt8um_above_0.5": float(np.mean(v > 0.5)),
                   "scenes_with_feature_long_side_gt8um": float(np.mean([r["n_feat_long_gt8"] > 0 for r in R])),
                   "features_long_side_gt8um": float(sum(r["n_feat_long_gt8"] for r in R) / max(nf, 1)),
                   "features_short_side_gt8um": float(sum(r["n_feat_short_gt8"] for r in R) / max(nf, 1)),
                   "scenes_with_broad_step": float(np.mean([r["broad_step"] for r in R])),
                   "frame_um_median": float(np.median([r["frame_um"] for r in R]))}
        print(c, json.dumps({k: round(x, 4) for k, x in summ[c].items()}))
    out = ROOT / "outputs/overnight/v2_longwave_stats.json"
    out.write_text(json.dumps({"size": a.size, "summary": summ, "results": res}, indent=0))
    print(f"{len(jobs)} scenes in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
