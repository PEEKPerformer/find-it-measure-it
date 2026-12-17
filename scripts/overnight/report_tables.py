"""Markdown tables for docs/findings/overnight_real.md from the FINAL scores (no data access).

    .venv/bin/python -I scripts/overnight/report_tables.py [--scores outputs/overnight/report_scores.json]
        [--select outputs/overnight/evals/final_dryrun_select.json] [--selection outputs/overnight/selection.json]

Prints: (1) the REPORT table (0.5-8 um RMSE per field with 95 % block-bootstrap intervals, geo-mean
ratio with interval), all and without dominant features; (2) SELECT vs REPORT for the selected
configurations; (3) secondary metrics on REPORT; (4) interval coverage before and after calibration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OV = ROOT / "outputs" / "overnight"
FIELDS = [("brass/main", "brass"), ("polymer/fine", "fine"), ("polymer/broad", "broad")]


def label(name, sel):
    fam = {v["name"]: f for f, v in sel["families"].items()}
    ext = {v["name"]: f for f, v in sel.get("extra", {}).items()}
    lab = {"classical": "classical integration", "vendor": "vendor height", "smoke": "smoke network (512 px tiles)",
           "ens3": "3-seed ensemble (512 px tiles)"}
    if name in lab:
        return lab[name]
    if name in fam:
        return f"selected {fam[name]}: `{name}`"
    if name in ext:
        return f"{ext[name]} (extra): `{name}`"
    return f"`{name}`"


def order(sc, sel):
    names = list(sc["summary"].keys())
    first = ["classical", "vendor", "smoke", "ens3"]
    fam = [v["name"] for v in sel["families"].values()]
    ext = [v["name"] for k, v in sel.get("extra", {}).items() if k not in ("calibrated", "uncalibrated")]
    out = [n for n in first + fam + ext if n in names]
    return list(dict.fromkeys(out))


def rmse_table(sc, sel, variant="all"):
    bs = sc["bootstrap"][variant]
    rows = ["| method | brass | fine | broad | ratio to classical (geo mean) | P(ratio < 1) |", "|---|---|---|---|---|---|"]
    for m in order(sc, sel):
        cells = []
        for k, _ in FIELDS:
            v = sc["fields"][k][variant].get(m)
            ci = bs[m]["fields"][k]["rmse_ci95"]
            cells.append(f"{v['rmse_0.5-8']:.2f} [{ci[0]:.2f}–{ci[1]:.2f}]" if v else "—")
        g = sc["summary"][m][f"geo_ratio_{variant}"]
        gci = bs[m]["geo_ratio_ci95"]
        p = bs[m]["p_geo_below_1"]
        rows.append(f"| {label(m, sel)} | " + " | ".join(cells) + f" | {g:.3f} [{gci[0]:.3f}–{gci[1]:.3f}] | "
                    + ("—" if m == "classical" else f"{p:.2f}") + " |")
    return "\n".join(rows)


def select_vs_report(sel_sc, rep_sc, sel):
    rows = ["| configuration | SELECT ratio | REPORT ratio | SELECT nodom | REPORT nodom | REPORT per field (nm) |",
            "|---|---|---|---|---|---|"]
    for m in order(rep_sc, sel):
        if m not in sel_sc["summary"]:
            continue
        s, r = sel_sc["summary"][m], rep_sc["summary"][m]
        bs, bss = rep_sc["bootstrap"]["all"][m], sel_sc["bootstrap"]["all"][m]
        pf = " / ".join(f"{rep_sc['fields'][k]['all'][m]['rmse_0.5-8']:.2f}" for k, _ in FIELDS)
        rows.append(f"| {label(m, sel)} | {s['geo_ratio_all']:.3f} [{bss['geo_ratio_ci95'][0]:.3f}–{bss['geo_ratio_ci95'][1]:.3f}] | "
                    f"{r['geo_ratio_all']:.3f} [{bs['geo_ratio_ci95'][0]:.3f}–{bs['geo_ratio_ci95'][1]:.3f}] | "
                    f"{s['geo_ratio_nodom']:.3f} | {r['geo_ratio_nodom']:.3f} | {pf} |")
    return "\n".join(rows)


def secondary(sc, sel):
    rows = ["| method | field | r 0.5–2 µm | r 2–8 µm | total plane-free RMSE (nm) | gain (fold 1, fold 2) |", "|---|---|---|---|---|---|"]
    for m in order(sc, sel):
        for k, short in FIELDS:
            v = sc["fields"][k]["all"].get(m)
            if not v:
                continue
            g = v["gains_by_fold"]
            gtxt = "fixed in builder" if abs(v["gain"] - 1) < 1e-9 and v["gain_spread_rel"] < 1e-9 else f"{v['gain']:.2f} ({g[0]:.2f}, {g[1]:.2f})"
            rows.append(f"| {label(m, sel)} | {short} | {v['r_0.5-2']:.2f} | {v['r_2-8']:.2f} | {v['rmse_df']:.1f} | {gtxt} |")
    return "\n".join(rows)


def coverage(sc, sel, sel_sc=None):
    ext = sel.get("extra", {})
    pairs = [(ext[k]["name"], k) for k in ("uncalibrated", "calibrated") if k in ext]
    rows = ["| interval | region | brass 68 / 95 % | fine 68 / 95 % | broad 68 / 95 % |", "|---|---|---|---|---|"]
    for src, reg in ((sel_sc, "SELECT"), (sc, "REPORT")):
        if src is None:
            continue
        for m, k in pairs:
            if m not in src["fields"]["brass/main"]["all"]:
                continue
            cells = []
            for f, _ in FIELDS:
                v = src["fields"][f]["all"][m]
                cells.append(f"{v['cov68_df']:.2f} / {v['cov95_df']:.2f}")
            rows.append(f"| {k} (`{m}`) | {reg} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def objects_table(sc, sel):
    ob = sc.get("objects")
    if not ob or "error" in ob:
        return f"(object diagnostic unavailable: {ob.get('error', '')[:200] if ob else 'missing'})"
    rows = ["| field | objects (AFM median, max nm) | method | median ratio to AFM | ≤ 60 nm | > 60 nm | RMSE (nm) | r |",
            "|---|---|---|---|---|---|---|---|"]
    for k, short in (("polymer/fine", "fine particles"), ("brass/main", "brass pit depth"), ("polymer/broad", "broad step height")):
        if k not in ob or not ob[k]["n_objects"]:
            continue
        d = ob[k]
        head = f"{d['n_objects']} ({d['afm_nm']['median']:.0f}, {d['afm_nm']['max']:.0f})"
        for m, v in d["methods"].items():
            le = v.get("le60nm"); gt = v.get("gt60nm")
            rows.append(f"| {short} | {head} | {label(m, sel)} | {v['median_ratio']:.2f} | "
                        f"{le['median_ratio']:.2f} (n {le['n']})" if le else f"| {short} | {head} | {label(m, sel)} | {v['median_ratio']:.2f} | —")
            rows[-1] += (f" | {gt['median_ratio']:.2f} (n {gt['n']})" if gt else " | —") + f" | {v['rmse_nm']:.1f} | " + \
                        (f"{v['r']:.2f}" if v['r'] == v['r'] else "—") + " |"
            head = ""
    return "\n".join(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=str(OV / "report_scores.json"))
    ap.add_argument("--select", default=str(OV / "evals" / "final_dryrun_select.json"))
    ap.add_argument("--selection", default=str(OV / "selection.json"))
    a = ap.parse_args(argv)
    sc = json.loads(Path(a.scores).read_text())
    ss = json.loads(Path(a.select).read_text())
    sel = json.loads(Path(a.selection).read_text())
    print("### 0.5–8 µm RMSE, all pixels\n"); print(rmse_table(sc, sel, "all"))
    print("\n### 0.5–8 µm RMSE, without dominant features\n"); print(rmse_table(sc, sel, "nodom"))
    print("\n### SELECT vs REPORT\n"); print(select_vs_report(ss, sc, sel))
    print("\n### Secondary metrics\n"); print(secondary(sc, sel))
    print("\n### Interval coverage (datum-free residual)\n"); print(coverage(sc, sel, ss))
    print("\n### Object heights\n"); print(objects_table(sc, sel))


if __name__ == "__main__":
    main()
