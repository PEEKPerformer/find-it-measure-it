"""Score one reconstruction checkpoint on the SELECT region of the three AFM fields and append the
result to the overnight ledger (outputs/overnight/ledger.jsonl).

Usage (from the repo root; reads sponsor data, so always with -I):

    .venv/bin/python -I scripts/overnight/eval_ckpt.py --ckpt outputs/nn/runs/<name>/best.pt --name <trial> \
        [--note "what changed"] [--tta none|flips|d8] [--tile 512] [--overlap 64] [--inputs default] \
        [--device auto|cpu|mps] [--n-samples 16] [--family network] [--force]

* --ckpt accepts a full training checkpoint ({"model", "opt", "config", "step", "calibration"}), a
  weights-only state dict (float32 or float16), or either with "module." / "_orig_mod." prefixes.
  Architecture hyperparameters are read from the config.json beside the checkpoint (its "model"
  block); if that is missing, from the checkpoint's own config; else they are inferred from the
  tensor shapes. The height-sd inflation factor comes from the checkpoint's "calibration" block or
  the result.json beside it (1.0 if neither exists; the row says which).
* The script takes the shared Mac lock (outputs/overnight/.mac_lock; waits, retrying every 30 s) for
  the whole run, so it can be called while another heavy job runs. It never touches the REPORT region.
* Outputs: one ledger row (status "ok" or "failed", with the error), the per-field maps in
  outputs/overnight/preds/<trial>/ (slopes, sigmas, height, height sd; float32 .npy), and
  outputs/overnight/evals/<trial>.json with the full SELECT scores.
* The same checkpoint (by sha256) with the same inference settings is not scored twice unless --force.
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
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ledger  # noqa: E402


def infer_fields(model, meta, *, tta="none", tile=512, overlap=64, inputs="default", device="cpu", n_samples=16,
                 name=None, log=print):
    """Run the network on the three fields; returns {fkey: {"height", "height_sd", ...}} and saves maps."""
    import nnutil as N
    import protocol as P
    res = {}
    for s, f in P.FIELDS:
        t0 = time.time()
        k = P.fkey(s, f)
        inp = N.field_inputs(s, f, inputs)
        x = inp["x"]
        valid = x[5] > 0
        o = N.run_model(model, x, tta=tta, device=device, tile=tile, overlap=overlap,
                        azimuth_deg=inp["azimuth_deg"], pairs=inp["pairs"])
        pred, integ = N.integrate_pred(o, inp["pixel_um"], valid, inflate=meta["inflate"], n_samples=n_samples)
        h = np.where(valid, integ["height"], np.nan)
        sd = np.where(valid, integ.get("height_sd", np.full(h.shape, np.nan)), np.nan)
        arrays = {"slope_x": pred["slope_x"], "slope_y": pred["slope_y"], "sigma_x": pred["sigma_x"],
                  "sigma_y": pred["sigma_y"], "height": h, "height_sd": sd}
        if name:
            N.save_preds(name, k, arrays)
        res[k] = arrays
        log(f"[infer] {k}: {time.time() - t0:.0f} s (tta {tta}, tile {tile}/{overlap}, inputs {inputs})")
    return res


def score_select(maps: dict, method: str, sds: bool = True):
    """SELECT evaluation of one method next to classical and vendor."""
    import protocol as P
    preds, sdd = {}, {}
    for s, f in P.FIELDS:
        k = P.fkey(s, f)
        d = P.baseline_preds(s, f)
        d[method] = maps[k]["height"]
        preds[k] = d
        if sds and "height_sd" in maps[k] and np.isfinite(maps[k]["height_sd"]).any():
            sdd[k] = {method: maps[k]["height_sd"]}
    return P.evaluate(preds, "select", sds=sdd)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--family", default="network")
    ap.add_argument("--tta", default="none")
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--inputs", default="default")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    settings = {"tta": a.tta, "tile": a.tile, "overlap": a.overlap, "inputs": a.inputs, "n_samples": a.n_samples}
    row = {"name": a.name, "family": a.family, "what_changed": a.note or f"checkpoint {a.ckpt}", "kind": "checkpoint",
           "ckpt": str(a.ckpt), "settings": settings, "config_hash": ledger.config_hash(settings)}
    try:
        ck = Path(a.ckpt)
        if not ck.is_absolute():
            ck = ROOT / ck
        if not ck.exists():
            raise FileNotFoundError(ck)
        sha = ledger.sha256_file(ck)
        row["ckpt_sha256"] = sha
        if not a.force:
            for r in ledger.read():
                if r.get("ckpt_sha256") == sha and r.get("status") == "ok" and r.get("settings") == settings:
                    print(f"[eval_ckpt] already scored as {r['name']} with the same settings; use --force to re-score")
                    return 0
        with ledger.mac_lock():
            import torch
            import nnutil as N
            dev = N.device_for(a.device)
            model, cfg, meta = N.load_any(ck, dev)
            row["ckpt_meta"] = {k: v for k, v in meta.items() if k != "path"}
            print(f"[eval_ckpt] {a.name}: {meta['form']} ({meta['dtype_in_file']}), config from {meta['config_source']}, "
                  f"{meta['n_params']:,} params, step {meta.get('step')}, inflate {meta['inflate']:.2f} ({meta['inflate_source']}), "
                  f"device {dev}", flush=True)
            maps = infer_fields(model, meta, tta=a.tta, tile=a.tile, overlap=a.overlap, inputs=a.inputs, device=dev,
                                n_samples=a.n_samples, name=a.name)
            del model
            if dev.type == "mps":
                torch.mps.empty_cache()
            ev = score_select(maps, a.name)
        import protocol as P
        row["select"] = P.ledger_select(ev, a.name)
        row["select_vendor"] = P.ledger_select(ev, "vendor")["summary"]
        row["status"] = "ok"
        (P.OUT / "evals").mkdir(parents=True, exist_ok=True)
        (P.OUT / "evals" / f"{a.name}.json").write_text(json.dumps(ev, indent=1, default=float))
        sm = row["select"]["summary"]
        print(f"[eval_ckpt] {a.name}: SELECT geo-mean RMSE ratio to classical (0.5-8 um) {sm['geo_ratio_all']:.3f} "
              f"(without dominant features {sm['geo_ratio_nodom']:.3f}); per field "
              + ", ".join(f"{k} {v['rmse_0.5-8']:.2f} nm (classical {row['select']['reference'][k]['rmse_0.5-8']:.2f})"
                          for k, v in row["select"]["fields"].items()), flush=True)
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
