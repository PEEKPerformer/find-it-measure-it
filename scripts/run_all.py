"""The whole analysis pipeline, in dependency order, one step at a time.

    .venv/bin/python -I scripts/run_all.py                      # everything (~45 min)
    .venv/bin/python -I scripts/run_all.py --from task2         # task2 and everything after it
    .venv/bin/python -I scripts/run_all.py --only features planner
    .venv/bin/python -I scripts/run_all.py --skip verify tests

Steps (each a separate process, so memory is returned between steps):
    manifest      scripts/build_manifest.py           -> outputs/manifest.csv
    registration  scripts/run_registration.py         -> outputs/registration/ (transforms used by every later step)
    bsd           scripts/run_bsd.py                  -> outputs/bsd/
    eds           scripts/run_eds.py                  -> outputs/eds/ (class maps read by features / planner)
    afm           scripts/run_afm.py                  -> outputs/afm/ (ground truth, segmentation, z-scale check)
    task2         scripts/run_task2.py                -> outputs/task2/ (BSD gain + sigmas: the single source
                                                         read by features and planner via fimi.calibrate.gain_record)
    features      scripts/run_features.py             -> outputs/features/
    planner       scripts/run_planner.py --batch --retrospective -> outputs/planner/
    verify        the independent checks in scripts/verify/ (read-only for this script)
    tests         pytest tests -q

Order matters: features and planner read the task2 calibration and raise
fimi.calibrate.CalibrationMissing if it is absent (no silent fallback), so they cannot run before task2.
Each step's wall time and exit code are written to outputs/run_all_log.json; the run stops at the
first failing step.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")
LOG = ROOT / "outputs" / "run_all_log.json"

# verifier scripts that recompute claims (helpers, shadow-rerun tools and the neural-network rerun excluded;
# eds_offset_fig.py needs eds_offset.py first)
VERIFY = ["v_registration.py", "v_afm.py", "v_bsd_vendor.py", "v_bsd_task2.py", "v_task2_masks.py", "v_domains.py",
          "v_fusion.py", "v_fusion_probe.py", "v_planner.py", "eds_brass.py", "eds_polymer.py", "eds_polymer_cwindow.py",
          "eds_offset.py", "eds_offset_fig.py", "feat_alphabeta.py", "feat_polymer_gauge.py", "feat_audit.py",
          "feat_scratch0008.py", "feat_spotcheck.py", "simnn_ko_reuter.py"]

SPONSOR = "Find Cu-rich regions with notable surface relief and recommend where to measure roughness"

STEPS = {
    "manifest": [["scripts/build_manifest.py"]],
    "registration": [["scripts/run_registration.py"]],
    "bsd": [["scripts/run_bsd.py"]],
    "eds": [["scripts/run_eds.py"]],
    "afm": [["scripts/run_afm.py"]],
    "task2": [["scripts/run_task2.py"]],
    "features": [["scripts/run_features.py"]],
    "planner": [["scripts/run_planner.py", "--batch", "--retrospective"],
                # the sponsor examples and the 2 um tile-size check quoted in docs/findings/task3_planner.md
                ["scripts/run_planner.py", SPONSOR, "--sample", "brass", "--budget-min", "20", "--name", "sponsor_20min"],
                ["scripts/run_planner.py", SPONSOR, "--sample", "brass", "--budget-min", "20", "--source", "grid",
                 "--name", "sponsor_20min_sitegrid"],
                ["scripts/run_planner.py", "--retrospective", "--tile-um", "2"]],
    "verify": [[f"scripts/verify/{v}"] for v in VERIFY],
    "tests": [["-m", "pytest", "tests", "-q"]],
}
ORDER = list(STEPS)


def run(cmd: list, log: dict) -> int:
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0")
    args = [PY] + (cmd if cmd[0] == "-m" else ["-I"] + cmd)
    t0 = time.time()
    print(f"--- {' '.join(cmd)}", flush=True)
    rc = subprocess.run(args, cwd=ROOT, env=env).returncode
    dt = time.time() - t0
    log.setdefault("commands", []).append({"cmd": " ".join(cmd), "exit": rc, "seconds": round(dt, 1)})
    print(f"--- {' '.join(cmd)}: exit {rc}, {dt / 60:.1f} min", flush=True)
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", choices=ORDER, help="start at this step")
    ap.add_argument("--only", nargs="*", choices=ORDER, help="run only these steps (in pipeline order)")
    ap.add_argument("--skip", nargs="*", choices=ORDER, default=[], help="skip these steps")
    a = ap.parse_args(argv)
    steps = ORDER[ORDER.index(a.start):] if a.start else ORDER
    if a.only:
        steps = [s for s in ORDER if s in a.only]
    steps = [s for s in steps if s not in a.skip]
    log = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": {}}
    t_all = time.time()
    rc = 0
    for s in steps:
        t0 = time.time()
        print(f"=== {s}", flush=True)
        sl = {}
        for cmd in STEPS[s]:
            rc = run(cmd, sl)
            if rc != 0 and s != "verify":     # a failing verifier script is recorded, not fatal
                break
        if s == "verify":
            sl["failed"] = [c["cmd"] for c in sl["commands"] if c["exit"] != 0]
            rc = 0
        sl["seconds"] = round(time.time() - t0, 1)
        sl["exit"] = rc
        log["steps"][s] = sl
        print(f"=== {s}: {'ok' if rc == 0 else f'FAILED (exit {rc})'} in {sl['seconds'] / 60:.1f} min", flush=True)
        if rc != 0:
            break
    log["total_seconds"] = round(time.time() - t_all, 1)
    log["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    tmp = LOG.with_name(LOG.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(log, indent=1))
    os.replace(tmp, LOG)
    print(f"total {log['total_seconds'] / 60:.1f} min -> {LOG.relative_to(ROOT)}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
