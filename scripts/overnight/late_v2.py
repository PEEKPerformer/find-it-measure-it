"""Late-night step (about 06:10-06:50): bring the cluster's v2 sweep into the SELECT ledger before FINAL.

    .venv/bin/python -I scripts/overnight/late_v2.py [--deadline 06:50]

1. scan_runs.py: whole-field (`_tile1024`) scoring of every v1_/v2_ run (the cluster agent scores its
   own runs at default settings).
2. Ensembles at whole field, if their members exist: the v2 control seeds (`ensv2ctrl_tile1024`), and
   the current 6-member ensemble plus the v2 control seeds (`ens6v2_tile1024`).
3. If the network-only family's pick (selection rule, SELECT only) is no longer ens6_tile1024, the E2
   (interval calibration), E3 (Wiener) and E4 (transferred gauge on network and hybrid, full-band and
   band-limited) trials are re-run on the new pick so that every family can use it.
Every step checks the deadline and stops starting new work after it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import ledger  # noqa: E402

PY = [sys.executable, "-I"]


def before(deadline: str) -> bool:
    h, m = map(int, deadline.split(":"))
    now = dt.datetime.now()
    return now < now.replace(hour=h, minute=m, second=0, microsecond=0)


def sh(args):
    print("[late]", " ".join(map(str, args)), flush=True)
    return subprocess.run(PY + list(map(str, args)), cwd=ROOT).returncode


def have(name):
    return (ROOT / "outputs" / "overnight" / "preds" / name).exists()


def network_pick():
    import select_final as SF
    rows = [r for r in ledger.read() if SF.family_of(r) in ("network",)]
    r, _ = SF.pick(rows)
    return r["name"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline", default="06:50")
    a = ap.parse_args(argv)
    if before(a.deadline):
        sh([HERE / "scan_runs.py"])
    ctrl = [f"v2_ctrl_s{k}_tile1024" for k in range(3) if have(f"v2_ctrl_s{k}_tile1024")]
    ens6 = ["full_s0_tile1024", "full_s1_tile1024", "full_s2_tile1024",
            "v1_full_s0_last_tile1024", "v1_full_s1_last_tile1024", "v1_full_s2_last_tile1024"]
    names = ledger.names()
    if len(ctrl) < 3 and before("06:15"):            # wait for all three control seeds unless it is late
        ctrl = []
    if len(ctrl) >= 2 and before(a.deadline) and "ensv2ctrl_tile1024" not in names:
        sh([HERE / "ensemble.py", "--members", ",".join(ctrl), "--name", "ensv2ctrl_tile1024",
            "--note", f"E1/v2: ensemble of the v2 control seeds at whole-field tile ({len(ctrl)} members)"])
    if len(ctrl) >= 1 and before(a.deadline) and "ens6v2_tile1024" not in names:
        sh([HERE / "ensemble.py", "--members", ",".join(ens6 + ctrl), "--name", "ens6v2_tile1024",
            "--note", f"E1/v2: 6-member v1 ensemble plus {len(ctrl)} v2 control seeds, whole-field tile"])
    pick = network_pick()
    print(f"[late] network-only pick on SELECT: {pick}", flush=True)
    if pick != "ens6_tile1024" and f"e2_raw[{pick}]" in ledger.names():
        print(f"[late] E2-E4 already run for {pick}", flush=True)
    elif pick != "ens6_tile1024" and before(a.deadline):
        sh([HERE / "experiments.py", "e2", "--net", pick])
        if before(a.deadline):
            sh([HERE / "experiments.py", "e3", "--net", pick, "--only", f"e3_wiener[{pick}]"])
        if before(a.deadline):
            sh([HERE / "experiments.py", "e4", "--net", pick, "--with-hybrid", "--only",
                f"e4_xfer_n[{pick}],e4_xfer_h[{pick}],e4_xfer_n_band[{pick}],e4_xfer_h_band[{pick}]"])
    print("[late] LATE_DONE", flush=True)


if __name__ == "__main__":
    main()
