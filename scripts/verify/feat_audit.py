"""Verification (claim A.7): audit of the feature tables outputs/features/*.csv without calling fimi.features.

1. Re-derives the no-AFM relief call from the per-feature evidence strings (T items other than AFM,
   using the printed effective LRs) and the direct AFM call from the table columns, then recounts the
   validation table of task1_task4_contrast.md section 4 with the BSD-applicable denominator.
2. Counts composition verdicts that rest only on an 'eds_new_element' item (wire: Ta/Sn of the
   vendor-normalized maps) and items whose LR was set to the 0.1 floor despite a huge z
   (Sidak underflow in fimi.features.sidak_z for z >~ 37.5).
3. Ablation fractions by resolvability, from outputs/features/summary.json confidence_vs_size bins.

    .venv/bin/python -I scripts/verify/feat_audit.py   -> outputs/verify/features/audit.json
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "verify" / "features"
OUT.mkdir(parents=True, exist_ok=True)
TABLES = ["brass_main", "polymer_fine", "polymer_broad", "wire_60um"]
SYS_AFM_NM = 2.0          # features.SYS["afm_nm"], read from outputs/features/summary.json below
GROUP_CLIP = (-2.995732, 3.912023)
ITEM_RE = re.compile(r"^(T|C) (\w+): (.*) -> LR ([0-9.eE+-]+) \(effective ([0-9.eE+-]+)\)")
Z_RE = re.compile(r"z ([+-]?[0-9.]+)")


def items(ev):
    out = []
    for line in json.loads(ev):
        m = ITEM_RE.match(line)
        if m:
            zs = Z_RE.findall(m.group(3))
            out.append({"q": m.group(1), "item": m.group(2), "lr": float(m.group(4)), "eff": float(m.group(5)),
                        "z": float(zs[-1]) if zs else np.nan, "unres": "unresolved" in line, "text": line})
    return out


def post(its, q, drop=()):
    lt = sum(math.log(i["eff"]) for i in its if i["q"] == q and i["item"] not in drop)
    lt = float(np.clip(lt, *GROUP_CLIP))
    return 1 / (1 + math.exp(-lt))


def call(p):
    return "yes" if p >= 0.8 else ("no" if p <= 0.2 else "unsure")


def direct_afm(r):
    z1 = abs(r.afm_relief_mean_nm / math.hypot(r.afm_relief_sigma_nm, SYS_AFM_NM))
    z2 = abs(r.afm_peak_z) if np.isfinite(r.afm_peak_z) else 0.0
    zz = max(z1, z2)
    return "yes" if zz >= 3 else ("no" if (z1 <= 1.5 and z2 <= 1.5) else "unsure")


def main():
    summ = json.loads((ROOT / "outputs" / "features" / "summary.json").read_text())
    global SYS_AFM_NM
    SYS_AFM_NM = summ["settings"]["SYS"]["afm_nm"]
    res = {"validation": {}, "composition_only_new_element": {}, "lr_floor_with_huge_z": [], "ablation_by_resolvable": {}}
    tot = {"bsd_yes_afm_yes": 0, "bsd_yes_afm_no": 0, "afm_yes_all": 0, "afm_yes_bsd_fields": 0,
           "afm_yes_bsd_fields_bsd_resolvable": 0, "bsd_yes_among_afm_yes_bsd_resolvable": 0}
    for t in TABLES:
        d = pd.read_csv(ROOT / "outputs" / "features" / f"{t}.csv")
        ev = [items(e) for e in d.evidence]
        # --- validation recount
        sel = d.in_afm.astype(bool) & d.resolvable_afm.astype(bool) & d.afm_relief_mean_nm.notna()
        tab = {a: {b: 0 for b in ("yes", "no", "unsure")} for a in ("yes", "no", "unsure")}
        n_res_bsd_afm_yes = 0; n_bsdyes_res = 0; t_srcs = {}
        for i in np.flatnonzero(sel.to_numpy()):
            r = d.iloc[i]
            c_no = call(post(ev[i], "T", drop=("afm_relief", "afm_peak")))
            c_d = direct_afm(r)
            tab[c_no][c_d] += 1
            if c_no == "yes":
                src = tuple(sorted(x["item"] for x in ev[i] if x["q"] == "T" and x["item"] not in ("afm_relief", "afm_peak") and x["eff"] > 1))
                t_srcs[src] = t_srcs.get(src, 0) + 1
            if c_d == "yes" and bool(r.resolvable_bsd):
                n_res_bsd_afm_yes += 1
                n_bsdyes_res += c_no == "yes"
        afm_yes = sum(tab[a]["yes"] for a in tab)
        res["validation"][t] = {"n": int(sel.sum()), "table_noafm_call_vs_direct_afm": tab, "afm_yes": afm_yes,
                                "afm_yes_and_bsd_resolvable": n_res_bsd_afm_yes,
                                "noafm_yes_among_those": n_bsdyes_res,
                                "sources_of_noafm_yes_calls": {"+".join(k) or "none": v for k, v in t_srcs.items()}}
        tot["afm_yes_all"] += afm_yes
        tot["bsd_yes_afm_yes"] += tab["yes"]["yes"]; tot["bsd_yes_afm_no"] += tab["yes"]["no"]
        if t != "wire_60um":
            tot["afm_yes_bsd_fields"] += afm_yes
            tot["afm_yes_bsd_fields_bsd_resolvable"] += n_res_bsd_afm_yes
            tot["bsd_yes_among_afm_yes_bsd_resolvable"] += n_bsdyes_res
        # --- composition verdicts resting only on a new-element item
        comp = d.contrast_cause.isin(["composition", "both"]).to_numpy()
        only = []
        for i in np.flatnonzero(comp):
            pos = [x for x in ev[i] if x["q"] == "C" and x["eff"] > 1.0]
            if pos and all(x["item"] == "eds_new_element" for x in pos):
                only.append({"id": d.feature_id[i], "kind": d.kind[i], "verdict": d.contrast_cause[i],
                             "item": pos[0]["text"][:140]})
        kinds = pd.Series([o["kind"] for o in only]).value_counts().to_dict() if only else {}
        res["composition_only_new_element"][t] = {"n": len(only), "of_comp_or_both": int(comp.sum()), "by_kind": kinds,
                                                  "examples": only[:6]}
        # --- LR floored despite huge z
        for i, its in enumerate(ev):
            for x in its:
                if np.isfinite(x["z"]) and abs(x["z"]) > 37 and x["lr"] <= 0.11:
                    res["lr_floor_with_huge_z"].append({"id": d.feature_id[i], "verdict": d.contrast_cause[i], "line": x["text"][:160]})
    res["validation_totals"] = tot
    res["validation_totals"]["claimed"] = "29 of 30 decided; 29 of the 141 AFM-relieved"
    # sidak underflow demonstration
    def sidak(z, n):
        p = norm.sf(z); pf = -math.expm1(n * math.log1p(-min(p, 1 - 1e-16)))
        return float(norm.isf(pf))
    res["sidak_underflow_demo"] = {str(z): sidak(z, 7) for z in (5, 20, 37, 38, 40, 120)}
    # --- ablation fractions by resolvability (summary.json confidence_vs_size bins)
    for f, v in summ["fields"].items():
        out = {}
        for m, rows in v.get("confidence_vs_size", {}).items():
            lo = [r for r in rows if r["n"] and r["bin"] in ("<0.5", "0.5-1")]
            hi = [r for r in rows if r["n"] and r["bin"] not in ("<0.5", "0.5-1")]
            ch = lambda rs: (round(sum(r["n"] * r["verdict_changed_without"] for r in rs)), sum(r["n"] for r in rs))
            out[m] = {"changed/n, resolvable (ratio>=1)": ch(hi), "changed/n, unresolvable": ch(lo)}
        res["ablation_by_resolvable"][f] = out
    (OUT / "audit.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("validation_totals", "ablation_by_resolvable", "sidak_underflow_demo")}, indent=1))
    for t, v in res["validation"].items():
        print(t, v["n"], v["table_noafm_call_vs_direct_afm"]["yes"], "afm_yes", v["afm_yes"], "res_bsd", v["afm_yes_and_bsd_resolvable"],
              v["noafm_yes_among_those"], v["sources_of_noafm_yes_calls"])
    for t, v in res["composition_only_new_element"].items():
        print(t, v["n"], "/", v["of_comp_or_both"], v["by_kind"])
    print("LR floored with |z|>37:", len(res["lr_floor_with_huge_z"]),
          pd.Series([x["verdict"] for x in res["lr_floor_with_huge_z"]]).value_counts().to_dict())
    for x in res["lr_floor_with_huge_z"][:3]:
        print("  ", x)


if __name__ == "__main__":
    main()
