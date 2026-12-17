"""Convert any reconstruction checkpoint (e.g. a v1 last.pt / best.pt with optimizer state, 64 MB)
into the weights-only float16 format the sweep jobs write (final_fp16.pt, about 11 MB), which
fimi.nn.infer.load_checkpoint reads unchanged. Synthetic data only.

    python scripts/overnight/export_fp16.py --in outputs/nn/runs/full_s2/last.pt --out outputs/nn/runs/full_s2/last_fp16.pt \
        --calibrate --val-config configs/sim_full.json --val-path outputs/sim/val_256_full

Without --calibrate the checkpoint's own "calibration" (height-sd inflation) is copied if present.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--val-config"); ap.add_argument("--val-path")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    from fimi import sim
    from fimi.nn import data as D
    from fimi.nn.infer import load_checkpoint, pick_device
    from fimi.nn.train import calibrate_height_uncertainty, export_fp16, resolve
    dev = pick_device(a.device)
    model, cfg, ck = load_checkpoint(resolve(a.inp), dev)
    cal = ck.get("calibration")
    if a.calibrate:
        if not (a.val_config and a.val_path):
            ap.error("--calibrate needs --val-config and --val-path")
        vs = D.ensure_set(resolve(a.val_path), 64, 256, 12345, sim.load_config(resolve(a.val_config)))
        cc = cfg.get("calibration", {})
        cal = calibrate_height_uncertainty(model, vs, dev, cc.get("n_scenes", 16), cc.get("n_samples", 8))
    name = Path(a.inp).name
    export_fp16(resolve(a.out), model, cfg, ck.get("step", -1), f"converted:{name}", calibration=cal,
                extra={"source_best_val_nll": ck.get("best")})
    print(json.dumps({"out": a.out, "step": ck.get("step"), "calibration": cal}, default=float))


if __name__ == "__main__":
    sys.exit(main())
