"""Markdown table of the overnight sweep: synthetic validation (sim_val.json), steps (result.json) and
the SELECT-region scores already in outputs/overnight/ledger.jsonl (written by the Mac agent's
eval_ckpt.py). Reads files only; computes nothing against AFM.

  .venv/bin/python scripts/overnight/sweep_table.py [--out outputs/overnight/sweep_table.md]
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ["v1_full_s0_last", "v1_full_s1_last", "v1_full_s2_last",
        "v2_ctrl_s0", "v2_ctrl_s1", "v2_ctrl_s2", "v2_spec_s0", "v2_crop384_s0", "v2_aux_s0", "v2_nuis_s0", "v2_wide_s0"]
FIELDS = ["brass/main", "polymer/fine", "polymer/broad"]


def ledger():
    rows = {}
    p = ROOT / "outputs/overnight/ledger.jsonl"
    for line in p.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("status", "ok") == "ok" and "select" in r:
                rows[r["name"]] = r                   # last row per name wins
    return rows


def _f(x, fmt="%.3f"):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else fmt % x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/overnight/sweep_table.md"))
    a = ap.parse_args()
    L = ledger()
    hdr = ("| trial | step of scored weights (stop) | sim val v1: slope RMSE / height relRMSE | sim val v2: slope RMSE / height relRMSE "
           "| SELECT ratio to classical | without dominant features | brass / fine / broad RMSE (nm) "
           "| mean fold gain spread | mean cov68 | whole-field (tile 1024) ratio, Mac agent |")
    lines = [hdr, "|" + "---|" * 10]
    for name in ["classical", "full_s0", "full_s1", "full_s2", "ens3"] + RUNS:
        d = ROOT / "outputs/nn/runs" / name
        steps, rj = "-", {}
        if (d / "result.json").exists():
            rj = json.loads((d / "result.json").read_text())
            steps = f"{rj.get('step')} ({rj.get('stop_reason', '-')})"
        sv = {}
        if (d / "sim_val.json").exists():
            s = json.loads((d / "sim_val.json").read_text())
            sets = s.get("results", s)
            for k, v in sets.items():
                if isinstance(v, dict):
                    sv[k] = v
        def simcol(key):
            v = sv.get(key) or {}
            return f"{_f(v.get('val_slope_rmse'))} / {_f(v.get('val_height_relrmse_fc'))}" if v else "-"
        r = L.get(name)
        if r is not None and (r.get("ckpt_meta") or {}).get("step") is not None:
            st = r["ckpt_meta"]["step"]
            stop = rj.get("stop_reason", "-") if rj.get("step") == st else "early ckpt (best val NLL)"
            steps = f"{st} ({stop})"
        if r is None and not sv and steps == "-":
            continue
        if r is not None:
            su = r["select"]["summary"]; fl = r["select"]["fields"]
            rm = " / ".join(_f(fl.get(f, {}).get("rmse_0.5-8"), "%.2f") for f in FIELDS)
            gs = [fl.get(f, {}).get("gain_spread_rel") for f in FIELDS]
            cv = [fl.get(f, {}).get("cov68_df") for f in FIELDS]
            gs = [g for g in gs if g is not None]; cv = [c for c in cv if c is not None]
            cols = [_f(su.get("geo_ratio_all")), _f(su.get("geo_ratio_nodom")), rm,
                    _f(sum(gs) / len(gs) if gs else None), _f(sum(cv) / len(cv) if cv else None)]
        else:
            cols = ["unscored", "-", "-", "-", "-"]
        t = L.get(name + "_tile1024")
        cols.append(_f(t["select"]["summary"].get("geo_ratio_all")) if t else "-")
        lines.append(f"| {name} | {steps} | {simcol('val_256_full')} | {simcol('val_256_v2')} | " + " | ".join(cols) + " |")
    txt = "\n".join(lines) + "\n"
    Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
