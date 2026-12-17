"""Train (or benchmark) the neural BSD slope/height reconstruction on synthetic data only.

Runs unchanged on a laptop (CPU/MPS) and on a SLURM GPU node; no sponsor data is read.

    # local smoke run (minutes)
    .venv/bin/python scripts/train_recon.py --config configs/recon_smoke.json
    # full run on a GPU node (see hpc/train_recon.sbatch); resume after a time-out:
    python scripts/train_recon.py --config configs/recon_full.json --resume
    # override any config value
    python scripts/train_recon.py --config configs/recon_full.json --set train.batch_size=32 --set seed=3 \
        --set out_dir=outputs/nn/runs/full_s3
    # synthetic benchmark of a checkpoint against the classical and oracle-linear baselines
    python scripts/train_recon.py --eval-sim outputs/nn/runs/smoke/best.pt [--eval-n 30 --eval-size 512]

Outputs (out_dir): config.json, log.csv, last.pt (resume), best.pt (lowest validation NLL, with the
height-uncertainty calibration), result.json; --eval-sim writes sim_eval.json and figures next to
the checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/recon_smoke.json")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value (dotted key; value parsed as JSON if possible)")
    ap.add_argument("--resume", action="store_true", help="continue from out_dir/last.pt if it exists")
    ap.add_argument("--eval-sim", metavar="CKPT", help="benchmark a checkpoint on the synthetic evaluation set")
    ap.add_argument("--eval-n", type=int, default=30)
    ap.add_argument("--eval-size", type=int, default=512)
    ap.add_argument("--eval-seed", type=int, default=54321)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)

    from fimi.nn.train import resolve, set_by_path, train
    if a.eval_sim:
        from fimi.nn.evaluate import benchmark
        res = benchmark(resolve(a.eval_sim), n=a.eval_n, size=a.eval_size, seed=a.eval_seed, device=a.device or "auto")
        print(json.dumps(res["summary"], indent=1))
        return
    cfg = json.loads(resolve(a.config).read_text())
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        set_by_path(cfg, k, v)
    if a.device:
        cfg["train"]["device"] = a.device
    res = train(cfg, resume=a.resume, log=lambda s: print(s, flush=True))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
