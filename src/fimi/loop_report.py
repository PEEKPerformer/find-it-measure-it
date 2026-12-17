"""Assemble outputs/loop/results.json and results.md from the stage files of scripts/run_loop.py.

Pure bookkeeping: no data access, no model. Every table reports every policy, request and field,
including the cells where the sequential planner loses or ties (protocol section 7)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

POLICIES = ["oracle", "seq_lookahead", "seq_greedy", "seq_shipping", "static_prior", "oneshot", "se_texture",
            "vendor_bsd", "raster", "serpentine", "random", "whole_field"]
LABEL = {"oracle": "oracle", "seq_lookahead": "sequential (lookahead)", "seq_greedy": "sequential (greedy)",
         "seq_shipping": "sequential, shipping (no BSD)", "static_prior": "sequential model, never updated",
         "oneshot": "one-shot planner", "se_texture": "SE texture (operator)", "vendor_bsd": "vendor BSD height",
         "raster": "raster", "serpentine": "serpentine", "random": "random (median)", "whole_field": "whole-field scan"}
APPROACH_S = (30.0, 60.0, 120.0)
BINS = [("<= 0.5 um", 0.0, 0.6), ("1.6-2.4 um", 1.0, 3.0), ("4.6-5.3 um", 4.0, 6.0), ("8.8 um", 8.0, 10.0),
        ("12.0 um", 11.0, 13.0), ("19.5 um", 19.0, 20.0)]
EPS = 1e-6


def _f(v):
    return float("nan") if v is None else float(v)


def _stats(vals) -> dict:
    v = np.array([_f(x) for x in vals], float)
    ok = np.isfinite(v)
    if not ok.any():
        return {"mean": None, "min": None, "max": None, "n": 0, "n_undefined": int(v.size)}
    return {"mean": float(v[ok].mean()), "min": float(v[ok].min()), "max": float(v[ok].max()), "n": int(ok.sum()),
            "n_undefined": int((~ok).sum())}


def _fmt(s, d=1) -> str:
    if not s or s.get("mean") is None:
        return "n/a"
    if abs(s["max"] - s["min"]) < 0.05:
        return f"{s['mean']:.{d}f}"
    return f"{s['mean']:.{d}f} [{s['min']:.{d}f}-{s['max']:.{d}f}]"


def _paired(a, b) -> dict:
    """a - b over offsets: mean difference, wins (a faster), ties, losses."""
    a, b = np.array([_f(x) for x in a]), np.array([_f(x) for x in b])
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return {"mean_diff": None, "win": 0, "tie": 0, "loss": 0, "n": 0}
    d = a[ok] - b[ok]
    return {"mean_diff": float(d.mean()), "min_diff": float(d.min()), "max_diff": float(d.max()),
            "ratio_of_means": float(b[ok].mean() / a[ok].mean()) if a[ok].mean() > 0 else None,
            "win": int((d < -EPS).sum()), "tie": int((np.abs(d) <= EPS).sum()), "loss": int((d > EPS).sum()), "n": int(ok.sum())}


def _jk_var(a, b) -> float:
    a, b = np.array([_f(x) for x in a]), np.array([_f(x) for x in b])
    n = min(a.size, b.size)
    d = a[:n] - b[:n]
    d = d[np.isfinite(d)]
    g = d.size
    return float((g - 1) / g * np.sum((d - d.mean()) ** 2)) if g >= 3 else float("nan")


def build(out_dir: Path) -> dict:
    main = json.loads((out_dir / "stage_main.json").read_text())
    load = lambda n: json.loads((out_dir / n).read_text()) if (out_dir / n).exists() else None
    verify, jack, pos = load("stage_verify.json"), load("stage_jackknife.json"), load("stage_position.json")
    R = {"generated": time.strftime("%Y-%m-%d %H:%M"), "protocol": "outputs/loop/protocol.md", "verification": None,
         "cells": {}, "pooled": {}, "notes": []}
    if verify:
        R["verification"] = {"n_one_shot_cells_checked": verify["n_checked"], "max_abs_difference_min": verify["max_abs_diff_min"],
                             "files": ["outputs/planner/retrospective.json", "outputs/planner/retrospective_without_dominant_feature.json"]}
    groups: dict = {}
    for c in main:
        groups.setdefault((f"{c['sample']}/{c['field']}", c["request"], bool(c["exclude_dominant"])), []).append(c)
    jgroups: dict = {}
    for c in (jack or []):
        jgroups[(f"{c['sample']}/{c['field']}", c["request"], bool(c["exclude_dominant"]), tuple(c["offset"]))] = c["loo_minutes"]

    for (fld, q, excl), cs in sorted(groups.items()):
        cs = sorted(cs, key=lambda c: c["offset"])
        key = f"{fld}|{q}|{'without_dominant' if excl else 'with_dominant'}"
        mins = {p: [c["free"]["minutes"].get(p) for c in cs] for p in POLICIES}
        sites = {p: [c["free"]["sites"].get(p) for c in cs] for p in POLICIES if p != "whole_field"}
        ch = {p: [c["charged"]["minutes"].get(p) for c in cs] for p in POLICIES}
        cell = {"field": fld, "request": q, "exclude_dominant": excl, "text": cs[0]["text"],
                "offsets": [c["offset"] for c in cs], "skipped_offsets": [c["offset"] for c in cs if "skipped" in c["free"]],
                "n_scored": [c["free"]["n_scored"] for c in cs], "n_qualifying": [c["free"]["n_qualifying"] for c in cs],
                "t_site_min": _f(cs[0]["free"]["t_site_s"]) / 60, "t_whole_min": _stats([_f(c["free"]["t_whole_s"]) / 60 for c in cs]),
                "minutes": {p: _stats(v) for p, v in mins.items()}, "minutes_per_offset": mins,
                "sites": {p: _stats(v) for p, v in sites.items()},
                "random_sites_95": [c["free"]["extra"].get("random_sites_95") for c in cs],
                "charged_minutes": {p: _stats(v) for p, v in ch.items()},
                "charged_uses": cs[0]["charged"].get("uses", {}), "charged_detail": [c["charged"].get("detail") for c in cs],
                "acquisitions": cs[0]["charged"].get("acquisitions"),
                "information_steps": {p: [((c["free"]["extra"].get(p) or {}).get("n_information_steps")) for c in cs]
                                      for p in ("seq_lookahead", "seq_shipping")},
                "twin_truth_mismatch": int(sum(((c["free"]["extra"].get(p) or {}).get("twin_truth_mismatch") or 0)
                                               for c in cs for p in ("seq_lookahead", "seq_greedy", "seq_shipping")))}
        # paired comparisons (+ jackknife)
        cell["paired"] = {}
        for a, b in (("seq_lookahead", "oneshot"), ("seq_lookahead", "se_texture"), ("seq_lookahead", "seq_greedy"),
                     ("seq_lookahead", "static_prior"), ("static_prior", "oneshot"), ("seq_lookahead", "vendor_bsd"),
                     ("seq_lookahead", "random"), ("seq_lookahead", "whole_field"), ("seq_shipping", "seq_lookahead"),
                     ("seq_shipping", "se_texture"), ("seq_shipping", "random"), ("seq_shipping", "oneshot"),
                     ("oneshot", "se_texture")):
            pr = _paired(mins[a], mins[b])
            vs = []
            for c in cs:
                loo = jgroups.get((fld, q, excl, tuple(c["offset"])))
                if loo and a in loo and b in loo:
                    vs.append(_jk_var(loo[a], loo[b]))
            vs = [v for v in vs if np.isfinite(v)]
            pr["jackknife_se"] = float(math.sqrt(np.mean(vs))) if vs else None
            cell["paired"][f"{a}-{b}"] = pr
        # approach-time sensitivity (analytic: the number of tiles does not depend on it)
        cell["approach"] = {}
        for a_s in APPROACH_S:
            d = {}
            for p in ("seq_lookahead", "seq_shipping", "oneshot", "se_texture", "random", "oracle"):
                d[p] = _stats([_f(s) * (_f(c["free"]["site_scan_s"]) + a_s) / 60 for s, c in zip(sites[p], cs)])
            d["whole_field"] = _stats([(_f(c["free"]["whole_scan_s"]) + a_s) / 60 for c in cs if "skipped" not in c["free"]])
            cell["approach"][f"{a_s:g}"] = d
        cell["overhead_check_s"] = _f(cs[0]["free"]["t_site_s"]) - _f(cs[0]["free"]["site_scan_s"])
        # learning curves: mean over offsets at each n
        curves = {}
        for name in ("seq_lookahead", "seq_greedy", "seq_shipping", "oneshot+learner", "se_texture+learner", "raster+learner",
                     "random+learner"):
            per = [c["free"]["curves"].get(name) for c in cs if c["free"]["curves"].get(name)]
            if not per:
                continue
            L = min(len(x) for x in per)
            pts = []
            for j in range(L):
                pt = {"n": j}
                for k in ("mare", "rmsle", "rho", "minutes", "gain", "gain_rel_sd", "gain_rel_sd_stat", "k", "k_sd", "mare_mean_so_far"):
                    v = [_f(x[j].get(k)) for x in per if x[j].get(k) is not None]
                    if v and np.isfinite(v).any():
                        pt[k] = float(np.nanmean(v))
                        if k == "mare":
                            pt["mare_offsets"] = [float(np.nanmin(v)), float(np.nanmax(v))]
                ci = [x[j].get("mare_ci95") or x[j].get("mare_orders_95") for x in per]
                ci = [z for z in ci if z and z[0] is not None]
                if ci:
                    pt["mare_ci95"] = [float(np.mean([z[0] for z in ci])), float(np.mean([z[1] for z in ci]))]
                pts.append(pt)
            curves[name] = pts
        st = [c["free"]["curves"].get("oneshot_static") for c in cs if c["free"]["curves"].get("oneshot_static")]
        if st:
            ci = [z["mare_ci95"] for z in st if z.get("mare_ci95") and z["mare_ci95"][0] is not None]
            curves["oneshot_static"] = {"mare": float(np.nanmean([_f(z["mare"]) for z in st])),
                                        "rmsle": float(np.nanmean([_f(z["rmsle"]) for z in st])),
                                        "rho": float(np.nanmean([_f(z["rho"]) for z in st])),
                                        "mare_ci95": [float(np.mean([z[0] for z in ci])), float(np.mean([z[1] for z in ci]))] if ci else None}
        cell["curves"] = curves
        cell["stat"] = cs[0]["free"].get("stat")
        tr = next((c for c in cs if c["offset"] == [0.0, 0.0]), None)
        if tr is not None and not excl:
            cell["trace_offset0"] = {p: (tr["free"]["extra"].get(p) or {}).get("trace") for p in ("seq_lookahead", "seq_shipping")}
            cell["final_belief_offset0"] = (tr["free"]["extra"].get("seq_lookahead") or {}).get("final_belief")
        R["cells"][key] = cell

    # pooled win / tie / loss over field-request-offset cells
    for variant in ("with_dominant", "without_dominant"):
        P_ = {}
        for comp in next(iter(R["cells"].values()))["paired"]:
            w = t = l = n = 0
            diffs = []
            by_field = {}
            for key, c in R["cells"].items():
                if not key.endswith("|" + variant):
                    continue
                p = c["paired"][comp]
                w, t, l, n = w + p["win"], t + p["tie"], l + p["loss"], n + p["n"]
                if p["mean_diff"] is not None:
                    diffs.append(p["mean_diff"])
                    by_field.setdefault(c["field"], []).append(p["mean_diff"])
            P_[comp] = {"win": w, "tie": t, "loss": l, "n": n, "mean_diff_min": float(np.mean(diffs)) if diffs else None,
                        "by_field_mean_diff_min": {k: float(np.mean(v)) for k, v in by_field.items()}}
        R["pooled"][variant] = P_

    # per field: mean over its requests of the offset-mean minutes (free and charged clock)
    R["by_field"] = {}
    for variant in ("with_dominant", "without_dominant"):
        for fld in sorted({c["field"] for c in R["cells"].values()}):
            cs = [c for k, c in R["cells"].items() if c["field"] == fld and k.endswith("|" + variant)]
            if not cs:
                continue
            row = {"n_requests": len(cs), "free": {}, "charged": {}}
            for p in POLICIES:
                for name, src in (("free", "minutes"), ("charged", "charged_minutes")):
                    v = [c[src][p]["mean"] for c in cs if c[src][p]["mean"] is not None]
                    row[name][p] = float(np.mean(v)) if v else None
            R["by_field"][f"{fld}|{variant}"] = row
    if pos:
        R["positioning"] = _positioning(pos, R)
    return R


def _positioning(pos: dict, R: dict) -> dict:
    out = {"lock_table": pos["lock_table"], "reg_choice": pos["reg_choice"], "by_field": {}, "by_field_request": {}}
    cells = pos["cells"]
    keys = sorted({k for c in cells for k in c["minutes"]})
    for fld in sorted({f"{c['sample']}/{c['field']}" for c in cells}):
        fc = [c for c in cells if f"{c['sample']}/{c['field']}" == fld]
        tab = {}
        for name, lo, hi in BINS:
            bc = [c for c in fc if lo <= c["offset_um"] < hi]
            if not bc:
                continue
            row = {"n_draws": len(bc), "unaware_replayable": int(sum("unaware_not_replayable" not in c for c in bc)),
                   "minutes": {}, "registration": {}}
            for k in keys:
                v = [_f(c["minutes"].get(k)) for c in bc if k in c["minutes"]]
                fin = [x for x in v if np.isfinite(x)]
                row["minutes"][k] = {"mean": float(np.mean(fin)) if fin else None, "median": float(np.median(fin)) if fin else None,
                                     "n": len(fin), "n_never_found_3": len(v) - len(fin)}
            for pol in ("seq_lookahead", "seq_shipping"):
                rr = [c["registration"].get(pol) for c in bc if c["registration"].get(pol)]
                rep = [r for r in rr if r.get("replayable")]
                row["registration"][pol] = {"n": len(rr), "replayable": len(rep), "good_lock": int(sum(r["good"] for r in rep)),
                                            "median_err_um": float(np.median([r["err_um"] for r in rep])) if rep else None,
                                            "box_um": rep[0]["box_um"] if rep else None, "kind": rep[0]["kind"] if rep else None,
                                            "reg_box_min": rep[0]["reg_box_min"] if rep else None}
            tab[name] = row
        # registered reference: the main result at offset (0, 0), mean over this field's requests
        ref = {}
        for p in ("oneshot", "seq_lookahead", "seq_shipping", "se_texture", "random"):
            v = [c["minutes_per_offset"][p][0] for k, c in R["cells"].items()
                 if c["field"] == fld and k.endswith("|with_dominant") and c["offsets"][0] == [0.0, 0.0]]
            v = [_f(x) for x in v]
            ref[p] = float(np.nanmean(v)) if np.isfinite(v).any() else None
        out["by_field"][fld] = {"registered_reference_min": ref, "bins": tab}
    return out


# =============================================================================== markdown

def _table(head, rows) -> str:
    L = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    L += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(L)


def _pd(p, with_se=True) -> str:
    if p["mean_diff"] is None:
        return "n/a"
    s = f"{p['mean_diff']:+.1f}"
    if with_se and p.get("jackknife_se") is not None:
        s += f" (se {p['jackknife_se']:.1f})"
    return s + f"; {p['win']}/{p['tie']}/{p['loss']}"


def markdown(R: dict) -> str:
    L = ["# Closed loop on the replay twin: results", "",
         f"Generated {R['generated']} by `scripts/run_loop.py` under the protocol in `outputs/loop/protocol.md`. "
         "Minutes are AFM minutes to the third qualifying tile: mean over the four tile-grid offsets [range]. "
         "Differences are A - B in minutes (negative: A is faster), with the block-jackknife standard error and "
         "wins / ties / losses over the offsets.", ""]
    v = R.get("verification")
    if v:
        L += [f"Check: the order-based accounting reproduces the one-shot planner's minutes in the existing retrospective "
              f"files for {v['n_one_shot_cells_checked']} field-request-offset cells (largest difference "
              f"{v['max_abs_difference_min']:.4f} min). Those files were read, not written.", ""]
    for clock in ("free", "charged"):
        rows = [[k.split("|")[0], k.split("|")[1].replace("_", " "), r["n_requests"]]
                + [("n/a" if r[clock][p] is None else f"{r[clock][p]:.1f}") for p in POLICIES] for k, r in R["by_field"].items()]
        L += [f"## 0{'a' if clock == 'free' else 'b'}. Summary by field: mean over the field's requests, "
              f"{'fast channels free' if clock == 'free' else 'fast-channel acquisition charged'}", "",
              _table(["field", "variant", "requests"] + [LABEL[p] for p in POLICIES], rows), ""]
    for variant, title in (("with_dominant", "1. Minutes to 3 targets, every policy (fast channels free)"),
                           ("without_dominant", "2. The same without each field's dominant feature")):
        L += [f"## {title}", ""]
        rows = []
        for key, c in R["cells"].items():
            if not key.endswith("|" + variant):
                continue
            rows.append([c["field"], c["request"], f"{np.mean(c['n_qualifying']):.0f}/{np.mean(c['n_scored']):.0f}"]
                        + [_fmt(c["minutes"][p]) for p in POLICIES]
                        + [f"{len(c['skipped_offsets'])}" if c["skipped_offsets"] else ""])
        L += [_table(["field", "request", "qualifying / scored"] + [LABEL[p] for p in POLICIES] + ["offsets undefined"], rows), ""]
    L += ["## 3. Headline comparisons", ""]
    for variant in ("with_dominant", "without_dominant"):
        rows = []
        for key, c in R["cells"].items():
            if not key.endswith("|" + variant):
                continue
            p = c["paired"]
            rows.append([c["field"], c["request"], _pd(p["seq_lookahead-oneshot"]), _pd(p["seq_lookahead-se_texture"]),
                         _pd(p["seq_lookahead-seq_greedy"]), _pd(p["seq_lookahead-static_prior"]), _pd(p["static_prior-oneshot"]),
                         _pd(p["oneshot-se_texture"]), _pd(p["seq_lookahead-random"], False), _pd(p["seq_lookahead-whole_field"], False)])
        L += [f"### {variant.replace('_', ' ')}", "",
              _table(["field", "request", "H1: sequential - one-shot", "H2: sequential - SE texture", "lookahead - greedy",
                      "sequential - its own static prior", "static prior - one-shot", "one-shot - SE texture",
                      "sequential - random", "sequential - whole field"], rows), ""]
        pl = R["pooled"][variant]
        rows = [[k.replace("-", " - "), f"{v['win']}/{v['tie']}/{v['loss']} of {v['n']}",
                 "n/a" if v["mean_diff_min"] is None else f"{v['mean_diff_min']:+.2f}",
                 ", ".join(f"{f}: {d:+.1f}" for f, d in v["by_field_mean_diff_min"].items())] for k, v in pl.items()]
        L += [_table(["pooled comparison (A - B)", "A wins / ties / loses (cells)", "mean difference (min)", "by field (min)"], rows), ""]
    # learning curve
    L += ["## 4. Learning curve (H3): median absolute relative error on never-measured tiles", "",
          "Mean over offsets; in parentheses the mean of the per-offset 95 % block-bootstrap bounds (for the random order: "
          "the 95 % range over 20 orders). The never-measured set differs between policies.", ""]
    for variant in ("with_dominant", "without_dominant"):
        rows = []
        for key, c in R["cells"].items():
            if not key.endswith("|" + variant):
                continue
            cu = c["curves"]

            def at(name, n):
                pts = cu.get(name)
                if not pts or n >= len(pts) or "mare" not in pts[n]:
                    return "n/a"
                s = f"{100 * pts[n]['mare']:.0f} %"
                if pts[n].get("mare_ci95"):
                    s += f" [{100 * pts[n]['mare_ci95'][0]:.0f}-{100 * pts[n]['mare_ci95'][1]:.0f}]"
                return s
            st = cu.get("oneshot_static")
            sst = "n/a" if not st else f"{100 * st['mare']:.0f} %" + (f" [{100 * st['mare_ci95'][0]:.0f}-{100 * st['mare_ci95'][1]:.0f}]" if st.get("mare_ci95") else "")
            nm = cu.get("random+learner")
            rows.append([c["field"], c["request"], c["stat"], sst, at("seq_lookahead", 0), at("seq_lookahead", 3), at("seq_lookahead", 6),
                         at("seq_lookahead", 12), at("random+learner", 3), at("random+learner", 6), at("random+learner", 12),
                         at("seq_shipping", 0), at("seq_shipping", 3), at("seq_shipping", 6), at("seq_shipping", 12),
                         "n/a" if not nm or len(nm) < 7 or "mare_mean_so_far" not in nm[6] else f"{100 * nm[6]['mare_mean_so_far']:.0f} %"])
        L += [f"### {variant.replace('_', ' ')}", "",
              _table(["field", "request", "statistic", "one-shot static (BSD at prior gain)", "sequential n=0", "n=3", "n=6", "n=12",
                      "same learner, random order n=3", "n=6", "n=12", "shipping n=0", "n=3", "n=6", "n=12",
                      "no model (mean of 6 random tiles)"], rows), ""]
    rows = []
    for key, c in R["cells"].items():
        if not key.endswith("|with_dominant") or c["request"] != "roughest":
            continue
        pts = c["curves"].get("seq_lookahead") or []
        if pts and "gain" in pts[0]:
            g = lambda n: f"{pts[n]['gain']:.2f} +- {100 * pts[n]['gain_rel_sd']:.0f} % (stat. {100 * pts[n]['gain_rel_sd_stat']:.0f} %)" if n < len(pts) else "n/a"
            k = lambda n: f"{pts[n]['k']:.1f} +- {pts[n]['k_sd']:.1f}" if (n < len(pts) and "k" in pts[n]) else ""
            rows.append([c["field"], g(0), g(1), g(3), g(6), g(12), k(0), k(3), k(12)])
    if rows:
        L += ["Gain (AFM / BSD at the prior gain) and thickness coefficient learned along the 'roughest' loop "
              "(relative sd including the AFM z-scale floor; statistical part in parentheses):", "",
              _table(["field", "gain n=0", "n=1", "n=3", "n=6", "n=12", "k (nm per 1 %) n=0", "n=3", "n=12"], rows), ""]
    # shipping
    L += ["## 5. Shipping configuration (SE + EDS + AFM, no BSD) (H4)", ""]
    rows = []
    for key, c in R["cells"].items():
        if not key.endswith("|with_dominant"):
            continue
        m = c["minutes"]
        surv = None
        if all(m[p]["mean"] is not None for p in ("random", "seq_lookahead", "seq_shipping")) and m["random"]["mean"] - m["seq_lookahead"]["mean"] > 0.5:
            surv = (m["random"]["mean"] - m["seq_shipping"]["mean"]) / (m["random"]["mean"] - m["seq_lookahead"]["mean"])
        p = c["paired"]
        rows.append([c["field"], c["request"], _fmt(m["seq_shipping"]), _fmt(m["seq_lookahead"]), _fmt(m["se_texture"]), _fmt(m["random"]),
                     _pd(p["seq_shipping-seq_lookahead"]), _pd(p["seq_shipping-se_texture"]), _pd(p["seq_shipping-random"], False),
                     "n/a" if surv is None else f"{100 * surv:.0f} %"])
    L += [_table(["field", "request", "shipping", "full (with BSD)", "SE texture", "random", "shipping - full", "shipping - SE texture",
                  "shipping - random", "share of the full planner's saving over random that survives"], rows), ""]
    # charged
    L += ["## 6. Full clock: fast-channel acquisition charged", ""]
    acq = {}
    for key, c in R["cells"].items():
        if key.endswith("|with_dominant") and c.get("acquisitions"):
            acq.setdefault(c["field"], c["acquisitions"])
    rows = [[f, f"{a['budget_s'] / 60:.1f}"] + [("n/a" if ch not in a else f"{a[ch]['time_s'] / 60:.1f} min ({a[ch]['status']}): "
                                                 f"{'acquire' if a[ch]['acquire'] else 'do not acquire'}") for ch in ("se", "bsd", "eds")]
            for f, a in acq.items()]
    L += [_table(["field", "budget: whole-field AFM minus 3 boxes (min)", "SE frame", "BSD", "EDS map"], rows), ""]
    rows = []
    for key, c in R["cells"].items():
        if not key.endswith("|with_dominant"):
            continue
        m = c["charged_minutes"]
        rows.append([c["field"], c["request"]] + [_fmt(m[p]) for p in ("seq_lookahead", "seq_shipping", "oneshot", "se_texture",
                                                                      "vendor_bsd", "raster", "random", "whole_field")]
                    + [", ".join(c["charged_uses"].get("seq_lookahead", [])), ", ".join(c["charged_uses"].get("oneshot", []))])
    L += [_table(["field", "request", "sequential (lookahead)", "sequential, shipping", "one-shot planner", "SE texture",
                  "vendor BSD height", "raster", "random", "whole-field scan", "sequential uses", "one-shot uses"], rows), ""]
    # approach
    L += ["## 7. Sensitivity to the assumed approach time per site", ""]
    rows = []
    for key, c in R["cells"].items():
        if not key.endswith("|with_dominant"):
            continue
        for a_s, d in c["approach"].items():
            sq, wf = d["seq_lookahead"]["mean"], d["whole_field"]["mean"]
            rows.append([c["field"], c["request"], f"{a_s} s", _fmt(d["seq_lookahead"]), _fmt(d["oneshot"]), _fmt(d["se_texture"]),
                         _fmt(d["random"]), _fmt(d["whole_field"]), "n/a" if not sq or not wf else f"{wf / sq:.2f}"])
    L += [_table(["field", "request", "approach", "sequential", "one-shot", "SE texture", "random", "whole-field scan",
                  "whole field / sequential"], rows), ""]
    # positioning
    if R.get("positioning"):
        Pz = R["positioning"]
        L += ["## 8. Positioning", "", "Registration box size chosen from the other fields' lock rates:", ""]
        rows = [[f, k, v["box_um"], v["rule"], ", ".join(f"{100 * r:.0f} %" for r in v["other_rates"])]
                for f, d in Pz["reg_choice"].items() for k, v in d.items()]
        L += [_table(["field", "reference", "box (um)", "rule", "other fields' lock rates at that size"], rows), ""]
        sizes = sorted({float(k.split("|")[2]) for k in Pz["lock_table"]})
        rows = []
        for f in Pz["reg_choice"]:
            for kind in ("bsd", "se"):
                r = [Pz["lock_table"].get(f"{f}|{kind}|{s:g}") for s in sizes]
                if all(x is None or x["n"] == 0 for x in r):
                    continue
                rows.append([f, kind] + [("n/a" if (x is None or x["n"] == 0) else f"{100 * x['rate']:.0f} % ({x['median_err_um']:.2f} um)") for x in r])
        L += ["Lock rate of one registration box (offset recovered to 0.3 um; median error in parentheses):", "",
              _table(["field", "reference"] + [f"{s:g} um" for s in sizes], rows), ""]
        cols = ["oneshot|unaware", "seq_lookahead|unaware", "seq_shipping|unaware", "se_texture|unaware", "random|unaware",
                "oneshot|registration_first", "seq_lookahead|registration_first", "seq_shipping|registration_first"]
        rows = []
        for f, d in Pz["by_field"].items():
            ref = d["registered_reference_min"]
            rows.append([f, "registered (reference)", "", ""] + [("n/a" if ref.get(k.split("|")[0]) is None else f"{ref[k.split('|')[0]]:.1f}")
                                                                 for k in cols[:5]] + ["", "", "", "", ""])
            for name, row in d["bins"].items():
                def cell(k):
                    m = row["minutes"].get(k)
                    if not m or m["mean"] is None:
                        return "n/a"
                    return f"{m['mean']:.1f} (n {m['n']}" + (f", {m['n_never_found_3']} never" if m["n_never_found_3"] else "") + ")"
                rg = row["registration"]["seq_lookahead"]
                rs = row["registration"]["seq_shipping"]
                rows.append([f, name, f"{row['unaware_replayable']}/{row['n_draws']}",
                             f"{rg['replayable']}/{rg['n']}"] + [cell(k) for k in cols]
                            + [f"{rg['good_lock']}/{rg['replayable']} ({rg['kind']}, {rg['box_um']} um)" if rg["replayable"] else "n/a",
                               f"{rs['good_lock']}/{rs['replayable']} ({rs['kind']}, {rs['box_um']} um)" if rs["replayable"] else "n/a"])
        L += ["Minutes to 3 (mean over the field's requests and the draws that can be replayed; 'never': all answerable "
              "tiles were measured without reaching 3):", "",
              _table(["field", "hidden offset", "unaware draws replayable", "registration draws replayable"]
                     + [c.replace("|", ", ").replace("_", " ") for c in cols] + ["good locks (full)", "good locks (shipping)"], rows), ""]
    L += ["## 9. Lookahead", ""]
    rows = []
    for key, c in R["cells"].items():
        if not key.endswith("|with_dominant"):
            continue
        p = c["paired"]["seq_lookahead-seq_greedy"]
        info = [x for x in c["information_steps"]["seq_lookahead"] if x is not None]
        rows.append([c["field"], c["request"], _fmt(c["minutes"]["seq_lookahead"]), _fmt(c["minutes"]["seq_greedy"]), _pd(p),
                     f"{sum(info)} in {len(info)} runs"])
    L += [_table(["field", "request", "lookahead", "greedy", "lookahead - greedy", "information steps taken (first 12 tiles)"], rows), ""]
    return "\n".join(L) + "\n"


def write_report(out_dir: Path) -> dict:
    R = build(out_dir)
    (out_dir / "results.json").write_text(json.dumps(R, indent=1))
    (out_dir / "results.md").write_text(markdown(R))
    print(f"wrote {out_dir / 'results.json'} and results.md")
    return R
