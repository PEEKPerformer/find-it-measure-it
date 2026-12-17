"""Closed-loop evaluation on the replay twin (protocol: outputs/loop/protocol.md).

    .venv/bin/python -I scripts/run_loop.py                 # everything -> outputs/loop/results.json, results.md
    .venv/bin/python -I scripts/run_loop.py --stage main    # one stage: verify | main | jackknife | position | report
    .venv/bin/python -I scripts/run_loop.py --workers 8

Stages write outputs/loop/stage_<name>.json; "report" assembles results.json and results.md from them.
Reads data/ (run with -I). Nothing leaves the machine.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fimi import loop_eval as E  # noqa: E402
from fimi import planner as P  # noqa: E402

OUT = ROOT / "outputs" / "loop"


def cells(excl_values=(False, True)):
    out = []
    for s, f in E.FIELDS:
        for q in E.requests_for(s):
            for off in E.OFFSETS:
                for excl in excl_values:
                    if excl and (s, f) not in P.BSD_FIELDS:
                        continue           # no dominant feature is defined on the wire
                    out.append((s, f, q, off, excl))
    return out


def pmap(fn, tasks, workers, label):
    t0 = time.time()
    if workers <= 1:
        res = [fn(t) for t in tasks]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            res = []
            for k, r in enumerate(pool.imap(fn, tasks, chunksize=1)):
                res.append(r)
                if (k + 1) % 20 == 0:
                    print(f"  {label}: {k + 1}/{len(tasks)}  {time.time() - t0:.0f} s", flush=True)
    print(f"{label}: {len(tasks)} tasks in {time.time() - t0:.0f} s", flush=True)
    return res


def stage_verify(workers):
    """The order-based accounting reproduces the existing retrospective for the one-shot planner, random and
    grid, with and without the dominant feature (those files are read, never written)."""
    out = {"checks": [], "max_abs_diff_min": 0.0}
    for name, excl in (("retrospective.json", False), ("retrospective_without_dominant_feature.json", True)):
        ref = json.loads((ROOT / "outputs" / "planner" / name).read_text())
        for s, f in P.BSD_FIELDS:
            for q, text in E.requests_for(s).items():
                for off in E.OFFSETS:
                    po = [x for x in ref[f"{s}/{f}"]["queries"][q]["per_offset"] if tuple(x["offset_um"]) == tuple(off)]
                    ev = E.Evaluator(E.setup(s, f, off), text, excl)
                    if not po:
                        out["checks"].append({"file": name, "cell": f"{s}/{f}/{q}/{off}", "note": "offset not in the file"})
                        continue
                    mine = ev.sites_to_m(ev.orders()["oneshot"]) * ev.t_site / 60
                    theirs = po[0]["time_to_find_s"]["planner"] / 60
                    d = abs(mine - theirs)
                    out["max_abs_diff_min"] = max(out["max_abs_diff_min"], float(d))
                    out["checks"].append({"file": name, "cell": f"{s}/{f}/{q}/{list(off)}", "loop_eval_min": mine,
                                          "retrospective_min": theirs})
    out["n_checked"] = len([c for c in out["checks"] if "loop_eval_min" in c])
    print(f"verify: {out['n_checked']} one-shot cells, max |difference| {out['max_abs_diff_min']:.4f} min")
    return out


def stage_main(workers):
    E.all_field_fits()                      # write outputs/loop/prior_fits.json once, before the workers start
    return pmap(E.task_main, cells(), workers, "main")


def stage_jackknife(workers):
    E.all_field_fits()
    return pmap(E.task_jackknife, cells(), workers, "jackknife")


def stage_position(workers):
    E.all_field_fits()
    lock_tasks = [(s, f, kind, L, 40) for s, f in E.FIELDS for kind in ("bsd", "se") for L in E.REG_SIZES_UM]
    table = {r["key"]: r["value"] for r in pmap(E.task_lock, lock_tasks, workers, "lock rates")}
    choice = {f"{s}/{f}": {kind: E.choose_reg_box(s, f, kind, table) for kind in ("bsd", "se")} for s, f in E.FIELDS}
    draws = E.observed_offset_draws(4, 0)
    tasks = [(s, f, q, d, choice[f"{s}/{f}"]) for s, f in E.FIELDS for q in E.requests_for(s) for d in draws]
    return {"lock_table": table, "reg_choice": choice, "cells": pmap(E.task_position, tasks, workers, "positioning")}


STAGES = {"verify": stage_verify, "main": stage_main, "jackknife": stage_jackknife, "position": stage_position}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "report", *STAGES])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = list(STAGES) if a.stage == "all" else ([] if a.stage == "report" else [a.stage])
    for name in todo:
        res = STAGES[name](a.workers)
        (OUT / f"stage_{name}.json").write_text(json.dumps(E.jsonable(res)))
    if a.stage in ("all", "report"):
        from fimi import loop_report
        loop_report.write_report(OUT)


if __name__ == "__main__":
    main()
