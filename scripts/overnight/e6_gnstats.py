"""E6 diagnostic: why does whole-field inference (one 1024 px tile) beat 512 px tiles?

The network normalizes with GroupNorm, whose statistics are computed over each input tile. Two
candidate explanations of the tile effect: (i) each 512 px tile gets its own normalization statistics,
so the slope bias differs from tile to tile and integrates into long-wavelength height error; (ii) the
network needs context beyond 512 px (receptive field). This script runs the usual 512/64 tiled
inference with every GroupNorm layer frozen to the statistics of a whole-field pass of the same input.
If (i) is the mechanism, the result approaches the whole-field score; if (ii), it stays near the
512 px score. AFM-free inference; scored on SELECT like eval_ckpt.py.

    .venv/bin/python -I scripts/overnight/e6_gnstats.py --ckpt outputs/nn/runs/full_s1/best.pt --name full_s1_tile512_gnwhole
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import ledger  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=64)
    a = ap.parse_args(argv)
    t0 = time.time()
    settings = {"tta": "none", "tile": a.tile, "overlap": a.overlap, "inputs": "default", "n_samples": 16,
                "groupnorm_stats": "whole_field"}
    row = {"name": a.name, "family": "network", "kind": "checkpoint", "ckpt": a.ckpt, "settings": settings,
           "what_changed": f"E6 diagnostic: {a.tile}/{a.overlap} px tiles with every GroupNorm frozen to the whole-field "
                           "statistics of the same input (tests whether the whole-field gain is normalization statistics "
                           "or receptive field)", "config_hash": ledger.config_hash(settings)}
    try:
        ck = ROOT / a.ckpt
        row["ckpt_sha256"] = ledger.sha256_file(ck)
        with ledger.mac_lock():
            import torch
            import torch.nn as tnn
            import nnutil as N
            import protocol as P
            from eval_ckpt import score_select
            dev = N.device_for("auto")
            model, cfg, meta = N.load_any(ck, dev)
            gns = [m for m in model.modules() if isinstance(m, tnn.GroupNorm)]
            stats = {}

            def capture(mod, inp):
                x = inp[0]
                g = x.reshape(x.shape[0], mod.num_groups, -1).float()
                stats[id(mod)] = (g.mean(-1).detach(), g.var(-1, unbiased=False).detach())

            def frozen(mod, x):
                mu, var = stats[id(mod)]
                n, c = x.shape[:2]
                g = x.reshape(n, mod.num_groups, -1)
                g = (g - mu[..., None].to(g.dtype)) / torch.sqrt(var[..., None].to(g.dtype) + mod.eps)
                y = g.reshape(x.shape)
                return y * mod.weight[None, :, None, None] + mod.bias[None, :, None, None]

            maps = {}
            for s, f in P.FIELDS:
                t1 = time.time()
                k = P.fkey(s, f)
                inp = N.field_inputs(s, f, "default")
                x = inp["x"]
                valid = x[5] > 0
                hs = [m.register_forward_pre_hook(capture) for m in gns]
                xt = torch.from_numpy(np.ascontiguousarray(x, np.float32))[None].to(dev)
                with torch.no_grad():
                    o_ref = model(xt).float().cpu().numpy()[0]
                for h in hs:
                    h.remove()
                orig = {id(m): m.forward for m in gns}
                for m in gns:
                    m.forward = (lambda mod: (lambda xx: frozen(mod, xx)))(m)
                try:
                    with torch.no_grad():
                        if not row.get("sanity"):           # frozen stats on the whole field must reproduce the plain pass
                            o_chk = model(xt).float().cpu().numpy()[0]
                            row["sanity"] = {"field": k, "max_abs_diff_slopes": float(np.nanmax(np.abs(o_chk[:2] - o_ref[:2]))),
                                             "slope_rms": float(np.sqrt(np.nanmean(o_ref[:2] ** 2)))}
                            print(f"[gn] sanity {row['sanity']}", flush=True)
                        del o_ref
                        o = N.run_model(model, x, tta="none", device=dev, tile=a.tile, overlap=a.overlap,
                                        azimuth_deg=inp["azimuth_deg"], pairs=inp["pairs"])
                finally:
                    for m in gns:
                        m.forward = orig[id(m)]
                pred, integ = N.integrate_pred(o, inp["pixel_um"], valid, inflate=meta["inflate"], n_samples=16)
                h = np.where(valid, integ["height"], np.nan)
                sd = np.where(valid, integ.get("height_sd", np.full(h.shape, np.nan)), np.nan)
                arrays = {"slope_x": pred["slope_x"], "slope_y": pred["slope_y"], "sigma_x": pred["sigma_x"],
                          "sigma_y": pred["sigma_y"], "height": h, "height_sd": sd}
                N.save_preds(a.name, k, arrays)
                maps[k] = arrays
                stats.clear()
                print(f"[gn] {k}: {time.time() - t1:.0f} s, {len(gns)} GroupNorm layers frozen", flush=True)
            del model
            if dev.type == "mps":
                torch.mps.empty_cache()
            ev = score_select(maps, a.name)
        row["select"] = P.ledger_select(ev, a.name)
        row["status"] = "ok"
        (P.OUT / "evals" / f"{a.name}.json").write_text(json.dumps(ev, indent=1, default=float))
        sm = row["select"]["summary"]
        print(f"[gn] {a.name}: SELECT geo {sm['geo_ratio_all']:.3f} / nodom {sm['geo_ratio_nodom']:.3f}; "
              + ", ".join(f"{k} {v['rmse_0.5-8']:.2f}" for k, v in row["select"]["fields"].items()), flush=True)
    except Exception as e:  # noqa: BLE001
        row["status"] = "failed"
        row["error"] = f"{type(e).__name__}: {e}"
        row["traceback"] = traceback.format_exc()[-2000:]
        print(row["traceback"], file=sys.stderr)
    row["wall_s"] = time.time() - t0
    ledger.append(row)
    return 0 if row["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
