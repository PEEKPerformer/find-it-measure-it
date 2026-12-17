"""Synthetic validation of one or more reconstruction checkpoints on one or more saved validation
sets (synthetic only; never reads data/). Runs on the cluster at the end of each sweep job and
anywhere else.

    python scripts/overnight/sim_val.py --ckpt outputs/nn/runs/v2_ctrl_s0/final_fp16.pt --name v2_ctrl_s0 \
        --val configs/sim_full.json:outputs/sim/val_256_full --val configs/sim_v2.json:outputs/sim/val_256_v2 \
        --out outputs/nn/runs/v2_ctrl_s0/sim_val.json

Each --val is SIM_CONFIG:SET_PATH; the set (64 scenes, 256^2, seed 12345, the trainer's defaults) is
loaded if it exists and matches the config hash, else generated and saved (fimi.nn.data.ensure_set).
Per checkpoint and set it reports fimi.nn.train.validate (slope RMSE, coverage, FC relative height
error, cause accuracy, loss terms) plus height metrics in physical units, per scene, then the median
over scenes: Frankot-Chellappa heights of the predicted and true (mean-removed) slopes, plane removed,
relative total RMSE, relative band RMSE (rms error / rms truth) in the wavelength bands of
fimi.nn.metrics (>8, 2-8, 0.5-2, 0.1-0.5 um; a band is skipped in a scene when its true rms is
below 0.1 nm), and the least-squares gain truth ~ g * pred (median and interquartile range).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def height_metrics(model, vs, device, bs: int = 8) -> dict:
    import torch
    from fimi import bsd
    from fimi.nn import metrics as MT
    rel, gains = [], []
    bands = {n: [] for n in MT.BAND_NAMES}
    n = vs["x"].shape[0]
    model.eval()
    for i0 in range(0, n, bs):
        with torch.no_grad():
            out = model(torch.from_numpy(vs["x"][i0:i0 + bs].astype(np.float32)).to(device)).float().cpu().numpy()
        for j in range(out.shape[0]):
            i = i0 + j
            valid = vs["valid"][i] > 0
            px = float(vs["metas"][i]["meta"]["pixel_um"])
            sp = np.where(valid, out[j, :2].astype(np.float64), 0.0)
            st = np.where(valid, vs["slope"][i].astype(np.float64), 0.0)
            hp = bsd.integrate_frankot_chellappa(sp[0], sp[1], px, px)
            ht = bsd.integrate_frankot_chellappa(st[0], st[1], px, px)
            hp0 = MT.remove_plane(hp, valid); ht0 = MT.remove_plane(ht, valid)
            e = MT.remove_plane(hp - ht, valid)
            m = valid & np.isfinite(e) & np.isfinite(ht0) & np.isfinite(hp0)
            if m.sum() < 100:
                continue
            tr = float(np.sqrt(np.mean(ht0[m] ** 2)))
            rel.append(float(np.sqrt(np.mean(e[m] ** 2))) / max(tr, 1e-9))
            den = float(np.sum(hp0[m] ** 2))
            gains.append(float(np.sum(hp0[m] * ht0[m]) / den) if den > 0 else np.nan)
            for b in MT.band_errors(np.where(m, hp0, 0.0), np.where(m, ht0, 0.0), m, px):
                bands[b["band_um"]].append(b["rms_err"] / b["rms_truth"] if b["rms_truth"] > 1e-4 else np.nan)
    g = np.asarray(gains, float)
    res = {"height_relrmse_median": float(np.median(rel)) if rel else None, "n_scenes": len(rel),
           "gain_median": float(np.nanmedian(g)) if g.size else None,
           "gain_iqr": [float(np.nanpercentile(g, 25)), float(np.nanpercentile(g, 75))] if g.size else None,
           "band_relrmse_median": {}, "band_n": {}}
    for k, v in bands.items():
        v = np.asarray(v, float)
        res["band_relrmse_median"][k] = float(np.nanmedian(v)) if np.isfinite(v).any() else None
        res["band_n"][k] = int(np.isfinite(v).sum())
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--name", action="append", default=None, help="one per --ckpt (default: parent dir name)")
    ap.add_argument("--val", action="append", required=True, metavar="SIM_CONFIG:SET_PATH")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n", type=int, default=64); ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args(argv)
    import torch
    from fimi import sim
    from fimi.nn import data as D
    from fimi.nn.infer import load_checkpoint, pick_device
    from fimi.nn.train import resolve, validate
    dev = pick_device(a.device)
    names = a.name or [Path(c).parent.name for c in a.ckpt]
    sets = {}
    for spec in a.val:
        cpath, spath = spec.split(":", 1)
        t = time.time()
        sets[Path(spath).name] = (cpath, spath, D.ensure_set(resolve(spath), a.n, a.size, a.seed, sim.load_config(resolve(cpath))))
        print(f"set {spath} ({cpath}): {time.time() - t:.0f} s", flush=True)
    allres = []
    for ck_path, name in zip(a.ckpt, names):
        model, cfg, ck = load_checkpoint(resolve(ck_path), dev)
        amp = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else None
        rec = {"name": name, "ckpt": str(ck_path), "step": ck.get("step"), "weights": ck.get("weights", "full"),
               "sim_config_trained": cfg.get("sim_config"), "results": {}}
        for tag, (cpath, spath, vs) in sets.items():
            t = time.time()
            v = validate(model, vs, cfg, dev, amp)
            v.update(height_metrics(model, vs, dev))
            v.update({"val_sim_config": cpath, "val_path": spath, "seconds": round(time.time() - t, 1)})
            rec["results"][tag] = v
            print(name, tag, json.dumps({k: v[k] for k in ("val_slope_rmse", "val_height_relrmse_fc", "height_relrmse_median",
                                                           "gain_median")}), flush=True)
        allres.append(rec)
    out = allres[0] if len(allres) == 1 else {"runs": allres}
    Path(resolve(a.out)).parent.mkdir(parents=True, exist_ok=True)
    Path(resolve(a.out)).write_text(json.dumps(out, indent=1, default=float))
    print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
