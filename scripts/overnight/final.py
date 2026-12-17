"""FINAL: score the baselines and the configurations chosen in outputs/overnight/selection.json on the
REPORT region, once.

    FIMI_OVERNIGHT_OPEN_REPORT=1 .venv/bin/python -I scripts/overnight/final.py

* Refuses to run without selection.json, and refuses to run a second time (it checks
  outputs/overnight/report_scores.json and the FINAL entries of report_openings.jsonl).
* REPORT folds: fit on TR -> score BL and fit on BL -> score TR. Every parameter a configuration
  fits (gain + plane; fusion weights; gauge coefficients; interval scale) comes from the REPORT fit
  quadrant, exactly as on SELECT; leave-one-field-out parameters come from the other fields' SELECT.
  Networks and their maps are fixed (trained on synthetic data, or adapted on SELECT AFM only).
* With and without the dominant feature. Spatial block bootstrap (3 um blocks inside each scored
  quadrant, 2000 paired resamples) for the 0.5-8 um RMSE, the per-field ratio to classical and the
  geometric-mean ratio.
Writes outputs/overnight/report_scores.json.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger  # noqa: E402
import perfold as PF  # noqa: E402
import protocol as P  # noqa: E402

N_BOOT = 2000


def builders_from_selection(sel: dict):
    """Turn the selection's entries into fixed maps / sds and per-fold builders."""
    import experiments as E
    import nnutil as N
    fixed, sds, builders = {}, {}, {}
    entries = dict(sel.get("report_baselines", {}))
    entries.update({v["name"]: v for v in sel["families"].values()})
    entries.update({v["name"]: v for v in sel.get("extra", {}).values()})
    for name, e in entries.items():
        kind = e["kind"]
        if kind in ("classical", "vendor"):
            continue                                  # always present (baseline_preds)
        if kind in ("classical_leak", "classical_fc"):  # classical variants (as in baselines.py)
            from fimi.bsd import reconstruct
            for s, f in P.FIELDS:
                k = P.fkey(s, f)
                fixed.setdefault(k, {})[name] = (reconstruct(s, f, leak_correction=True).height if kind == "classical_leak"
                                                 else P.classical(s, f).height_fc)
            continue
        if kind == "e5_within":                       # adapted on this field's SELECT AFM (run e5 --mode select_all first)
            e = dict(e, kind="fixed", maps=f"{name}__select_all")
            kind = "fixed"
        if kind == "fixed":                           # network maps saved under preds/<maps>
            for s, f in P.FIELDS:
                k = P.fkey(s, f)
                m = N.load_preds(e["maps"], k, ("height", "height_sd"))
                fixed.setdefault(k, {})[name] = m["height"]
                if e.get("sd", True) and "height_sd" in m:
                    sds.setdefault(k, {})[name] = m["height_sd"]
        elif kind in ("e2", "e3", "e4"):
            bf = {"e2": E.e2_all_builders, "e3": E.e3_builders, "e4": E.e4_builders}[kind]
            b, _ = bf(e["net"], with_hybrid=True) if (kind == "e4" and "xfer_h" in e["method"]) else bf(e["net"])
            fn = b[e["method"]]
            builders[name] = fn
        else:
            raise ValueError(f"unknown selection kind {kind}")
    return fixed, sds, builders


def bootstrap(ev: dict, n=N_BOOT, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for variant in ("all", "nodom"):
        per_field = {}
        for k, bv in ev["blocks"].items():
            if variant not in bv:                     # a field/variant that failed in evaluate (recorded there)
                continue
            B = bv[variant]
            ref = B["classical"]                      # list of folds: {block: [sum, cnt]}
            ids = [np.array(sorted(fb)) for fb in ref]
            reps = {m: np.zeros(n) for m in B}
            for i in range(n):
                draw = [rng.choice(x, x.size) for x in ids]
                for m, folds in B.items():
                    r = []
                    for fb, d in zip(folds, draw):
                        s = sum(fb[int(j)][0] for j in d if int(j) in fb)
                        c = sum(fb[int(j)][1] for j in d if int(j) in fb)
                        r.append(np.sqrt(s / c) if c else np.nan)
                    reps[m][i] = np.nanmean(r)
            per_field[k] = reps
        res = {}
        methods = list(next(iter(per_field.values())).keys())
        for m in methods:
            d = {"fields": {}}
            logs = []
            for k, reps in per_field.items():
                if m not in reps:
                    continue
                v = reps[m]; ratio = v / reps["classical"]
                d["fields"][k] = {"rmse_ci95": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))],
                                  "ratio_ci95": [float(np.nanpercentile(ratio, 2.5)), float(np.nanpercentile(ratio, 97.5))],
                                  "p_ratio_below_1": float(np.nanmean(ratio < 1))}
                logs.append(np.log(ratio))
            if len(logs) == len(per_field):
                g = np.exp(np.mean(logs, 0))
                d["geo_ratio_ci95"] = [float(np.nanpercentile(g, 2.5)), float(np.nanpercentile(g, 97.5))]
                d["p_geo_below_1"] = float(np.nanmean(g < 1))
            res[m] = d
        out[variant] = res
    return out


def run(sel: dict, region: str, partial: Path | None = None):
    """Score, bootstrap, then the gauge diagnostic. With `partial`, the scores and per-block residual
    sums are written before the bootstrap and before the diagnostic, so that a later failure cannot
    force REPORT to be opened a second time (the bootstrap can be redone from the saved blocks)."""
    import traceback
    t0 = time.time()
    with ledger.mac_lock():
        fixed, sds, builders = builders_from_selection(sel)
        ev = PF.evaluate(builders, region, extra_fixed=fixed, extra_sds=sds, keep_blocks=True, on_error="record")
        if partial is not None:
            partial.write_text(json.dumps({"fields": ev["fields"], "summary": ev["summary"], "blocks": ev["blocks"],
                                           "errors": ev.get("errors", {})},
                                          indent=0, default=float))
        try:
            boot = bootstrap(ev)
        except Exception:  # noqa: BLE001
            boot = {"error": traceback.format_exc()[-1500:]}
            print(boot["error"], file=sys.stderr)
        # E4 diagnostic finished inside the same single opening (after the selection was fixed): the
        # fine-field gauge discrepancy on REPORT and on the whole overlap, one implementation difference at a time
        try:
            import experiments as E
            gauge = ({"report": E.gauge_check("report"), "overlap": E.gauge_check("overlap")} if region == "report"
                     else {"select": E.gauge_check("select")})
        except Exception:  # noqa: BLE001
            gauge = {"error": traceback.format_exc()[-1500:]}
            print(gauge["error"], file=sys.stderr)
        # "Measure It" diagnostic in the same opening (added 02:00, before selection.json): per-object heights
        # (fine particles, brass pit, broad step) for classical, vendor and the selected configurations
        try:
            import e6_features as F
            keep = [v["name"] for v in sel["families"].values()]
            if "gauge_band" in sel.get("extra", {}):
                keep.append(sel["extra"]["gauge_band"]["name"])
            fx = {k: {n: m for n, m in d.items() if n in keep} for k, d in fixed.items()}
            bd = {n: b for n, b in builders.items() if n in keep}
            objects = F.measure(region, fx, bd)
        except Exception:  # noqa: BLE001
            objects = {"error": traceback.format_exc()[-1500:]}
            print(objects["error"], file=sys.stderr)
    return ev, boot, {"gauge": gauge, "objects": objects}, time.time() - t0


def show(ev, boot, region):
    for variant in ("all", "nodom"):
        print(f"\n{region.upper()} ({variant}) 0.5-8 um RMSE nm [95 % block-bootstrap CI]; geo-mean ratio to classical")
        for m, sm in ev["summary"].items():
            b = boot.get(variant, {}).get(m, {}) if isinstance(boot.get(variant), dict) else {}
            per = "  ".join(f"{k.split('/')[1]} {ev['fields'][k][variant][m]['rmse_0.5-8']:.2f} "
                            f"[{b.get('fields', {}).get(k, {}).get('rmse_ci95', [np.nan, np.nan])[0]:.2f}-"
                            f"{b.get('fields', {}).get(k, {}).get('rmse_ci95', [np.nan, np.nan])[1]:.2f}]"
                            for k in ev["fields"] if m in ev["fields"][k].get(variant, {}))
            gci = b.get("geo_ratio_ci95", [np.nan, np.nan])
            print(f"  {m:40s} geo {sm[f'geo_ratio_{variant}']:.3f} [{gci[0]:.3f}-{gci[1]:.3f}]  {per}")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-select", default=None, metavar="SELECTION_LIKE_JSON",
                    help="test the whole FINAL code path on SELECT (REPORT stays sealed); writes evals/final_dryrun_select.json")
    a = ap.parse_args(argv)
    if a.dry_select:
        if os.environ.get("FIMI_OVERNIGHT_OPEN_REPORT"):
            sys.exit("unset FIMI_OVERNIGHT_OPEN_REPORT for a dry run")
        sel = json.loads(Path(a.dry_select).read_text())
        ev, boot, diag, wall = run(sel, "select", partial=P.OUT / "evals" / "final_dryrun_select_partial.json")
        (P.OUT / "evals" / "final_dryrun_select.json").write_text(json.dumps(
            {"fields": ev["fields"], "summary": ev["summary"], "bootstrap": boot, "gauge_check": diag["gauge"],
             "objects": diag["objects"], "wall_s": wall}, indent=1, default=float))
        show(ev, boot, "select")
        return
    sel_p = P.SELECTION_FILE
    if not sel_p.exists():
        sys.exit("selection.json missing: write the selection before opening REPORT")
    outp = P.OUT / "report_scores.json"
    if outp.exists():
        sys.exit(f"{outp} exists: REPORT has already been scored once; refusing to score it again")
    prior = []
    if P.OPENINGS_FILE.exists():
        prior = [json.loads(l) for l in P.OPENINGS_FILE.read_text().splitlines() if l.strip()]
    if any("final" in " ".join(map(str, r.get("argv", []))) for r in prior):
        sys.exit("report_openings.jsonl already records a FINAL run; refusing to score REPORT again")
    os.environ["FIMI_OVERNIGHT_OPEN_REPORT"] = "1"
    sel = json.loads(sel_p.read_text())
    ev, boot, diag, wall = run(sel, "report", partial=P.OUT / "report_scores_partial.json")
    res = {"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "selection_file": str(sel_p.relative_to(P.ROOT)),
           "selection_sha256": ledger.sha256_file(sel_p), "fields": ev["fields"], "summary": ev["summary"], "bootstrap": boot,
           "n_boot": N_BOOT, "boot_block_um": P.BOOT_BLOCK_UM, "gauge_check": diag["gauge"], "objects": diag["objects"], "wall_s": wall,
           "blocks": ev["blocks"], "errors": ev.get("errors", {})}
    outp.write_text(json.dumps(res, indent=1, default=float))
    ledger.append({"name": "FINAL_report_scoring", "family": "final", "kind": "final", "status": "ok",
                   "what_changed": "REPORT region opened once: baselines + selected configurations (see report_scores.json)",
                   "report_summary": ev["summary"], "wall_s": wall})
    try:
        show(ev, boot, "report")
    except Exception as e:  # noqa: BLE001  (scores are already on disk)
        print(f"show failed: {e}")


if __name__ == "__main__":
    main()
