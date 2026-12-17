"""Apply the pre-written selection rule (outputs/overnight/selection_rule.md) to the SELECT ledger rows
and write outputs/overnight/selection.json. Reads only the ledger (SELECT metrics); opens no data.

    .venv/bin/python -I scripts/overnight/select_final.py [--dry]

Families: network-only (kind checkpoint / ensemble / e5 lofo), hybrid (E3), with-gauge (E4), plus
the best classical-only variant as a control and the interval calibration (E2) of the chosen
network map. Within a family: lowest geo_ratio_all; ties within 1 % go to the configuration with fewer
fitted quantities, then lower geo_ratio_nodom.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger  # noqa: E402
import protocol as P  # noqa: E402

# fitted quantities per configuration beyond the common gain + plane (used only to break 1 % ties)
N_FIT = {"checkpoint": 0, "ensemble": 0, "e5": 0}


def n_fit(r):
    k = r.get("kind", "")
    if k in N_FIT:
        return N_FIT[k]
    n = r["name"]
    if "bandgain_nc" in n or "bandstack_nc" in n:
        return 8
    if "bandgain" in n or "bandstack" in n:
        return 4
    if "wiener" in n:
        return 4
    if "xfer_h" in n:
        return 5                                      # Wiener weights (4 bands) + the slope gain
    if "2gain" in n or "xfer" in n:
        return 1
    if ">8_cl<8" in n:
        return 0
    return 2


def family_of(r):
    k = r.get("kind", ""); f = r.get("family", "")
    if r.get("status") != "ok" or "select" not in r:
        return None
    if f == "network" and k in ("checkpoint", "ensemble"):
        return "network"
    if k == "e5":
        return "network_adapted"
    if k.startswith("e3_"):
        return "classical" if f == "classical" else "hybrid"
    if k.startswith("e4_"):
        return "gauge" if r["name"] != "e4_contrast_only" else None
    if f == "classical" and k == "baseline":
        return "classical"
    if k.startswith("e2_"):
        return "calibration"
    return None


def entry(r):
    k = r.get("kind", "")
    if k in ("checkpoint", "ensemble"):
        return {"name": r["name"], "kind": "fixed", "maps": r["name"]}
    if k == "e5":
        mode = r["settings"]["mode"]
        if mode == "lofo":
            return {"name": r["name"], "kind": "fixed", "maps": f"{r['name']}__lofo"}
        return {"name": r["name"], "kind": "e5_within", "ckpt": r["ckpt"], "settings": r["settings"]}
    if k.startswith(("e2_", "e3_", "e4_")):
        net = k.split("_", 1)[1]
        return {"name": r["name"], "kind": k[:2], "net": net, "method": r["name"]}
    if k == "baseline":
        return {"name": r["name"], "kind": r["name"]}
    raise ValueError(k)


def pick(rows):
    rows = sorted(rows, key=lambda r: r["select"]["summary"]["geo_ratio_all"])
    best = rows[0]["select"]["summary"]["geo_ratio_all"]
    near = [r for r in rows if r["select"]["summary"]["geo_ratio_all"] <= best * 1.01]
    near.sort(key=lambda r: (n_fit(r), r["select"]["summary"]["geo_ratio_nodom"]))
    return near[0], rows


def cov_score(r):
    """Mean over fields of |cov68 - 0.68| + |cov95 - 0.95| (datum-free definition), SELECT."""
    v = []
    for k, d in r["select"]["fields"].items():
        if "cov68_df" not in d or not (d["cov68_df"] == d["cov68_df"]) or not (d["cov95_df"] == d["cov95_df"]):
            return float("inf")                       # no finite interval (e.g. conformal 95 % with too few blocks)
        v.append(abs(d["cov68_df"] - 0.68) + abs(d["cov95_df"] - 0.95))
    return sum(v) / len(v)


def _df_pair(rows, a, b):
    """{field: (total plane-free RMSE of a, of b)} on SELECT, nm."""
    ra = [r for r in rows if r["name"] == a][-1]["select"]["fields"]
    rb = [r for r in rows if r["name"] == b][-1]["select"]["fields"]
    return {k.split("/")[1]: (ra[k]["rmse_df"], rb[k]["rmse_df"]) for k in ra}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    if P.SELECTION_FILE.exists() and not a.dry:
        sys.exit("selection.json exists already; it is written once")
    rows = [r for r in ledger.read() if family_of(r)]
    # later rows with the same name supersede earlier ones only if they are re-runs of the same thing
    by = {}
    for r in rows:
        by.setdefault(family_of(r), []).append(r)
    sel = {"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "rule_file": "outputs/overnight/selection_rule.md",
           "ledger_rows_considered": len(rows), "families": {}, "extra": {}, "runners_up": {}, "justification": {}}
    netrows = by.get("network", []) + [r for r in by.get("network_adapted", []) if r["settings"]["mode"] == "lofo"]
    within = [r for r in by.get("network_adapted", []) if r["settings"]["mode"] == "within"]
    for fam, cand in (("network", netrows + within), ("hybrid", by.get("hybrid", [])), ("gauge", by.get("gauge", [])),
                      ("classical", by.get("classical", []))):
        if not cand:
            continue
        r, ranked = pick(cand)
        e = entry(r)
        e["select_geo_ratio_all"] = r["select"]["summary"]["geo_ratio_all"]
        e["select_geo_ratio_nodom"] = r["select"]["summary"]["geo_ratio_nodom"]
        e["select_per_field_rmse_0.5-8"] = {k: d["rmse_0.5-8"] for k, d in r["select"]["fields"].items()}
        (sel["families"] if fam != "classical" else sel["extra"])[fam] = e
        sel["runners_up"][fam] = [(x["name"], round(x["select"]["summary"]["geo_ratio_all"], 4)) for x in ranked[:6]]
        sel["justification"][fam] = (f"lowest SELECT geo-mean 0.5-8 um RMSE ratio to classical among {len(cand)} {fam} trials "
                                     f"({e['select_geo_ratio_all']:.3f}; without dominant features {e['select_geo_ratio_nodom']:.3f}); "
                                     f"tie rule (1 %) applied over {[x['name'] for x in ranked if x['select']['summary']['geo_ratio_all'] <= ranked[0]['select']['summary']['geo_ratio_all'] * 1.01]}")
    # report-only extra (not selected): the band-limited twin of a selected full-band gauge transfer, because the
    # full-band transfer raises the total plane-free RMSE on SELECT (secondary metric); added before REPORT is opened
    g = sel["families"].get("gauge", {}).get("name", "")
    if "xfer_" in g and "_band" not in g:
        twin = g.replace("xfer_h[", "xfer_h_band[").replace("xfer_n[", "xfer_n_band[").replace("e4_xfer_c", "e4_xfer_c_band")
        tw = [r for r in by.get("gauge", []) if r["name"] == twin]
        if tw:
            e = entry(tw[-1])
            e["select_geo_ratio_all"] = tw[-1]["select"]["summary"]["geo_ratio_all"]
            e["select_geo_ratio_nodom"] = tw[-1]["select"]["summary"]["geo_ratio_nodom"]
            e["report_only"] = True
            sel["extra"]["gauge_band"] = e
            sel["justification"]["gauge_band"] = (
                "reported on REPORT next to the selected gauge configuration but NOT selected: the selected full-band transfer "
                "adds the sum contrast at every wavelength and raises the total plane-free RMSE on SELECT "
                f"({', '.join(f'{k}: {v[0]:.1f} vs {v[1]:.1f} nm' for k, v in _df_pair(rows, g, twin).items())}); the twin adds it "
                "only in the 0.5-8 um band where its coefficient was transferred")
    # interval calibration for the chosen network map
    net = sel["families"].get("network", {}).get("maps") or sel["families"].get("network", {}).get("name")
    cal = [r for r in by.get("calibration", []) if r.get("kind") == f"e2_{net}"]
    if cal:
        scored = sorted(cal, key=cov_score)
        best = cov_score(scored[0])
        lofo = [r for r in scored if "lofo" in r["name"] and cov_score(r) <= best + 0.02]
        ch = lofo[0] if lofo else scored[0]
        raw = [r for r in cal if r["name"] == f"e2_raw[{net}]"]
        sel["extra"]["calibrated"] = entry(ch) | {"select_cov_score": cov_score(ch),
                                                    "select_cov": {k: (d["cov68_df"], d["cov95_df"]) for k, d in ch["select"]["fields"].items()}}
        if raw:
            sel["extra"]["uncalibrated"] = entry(raw[0]) | {"select_cov_score": cov_score(raw[0])}
        sel["runners_up"]["calibration"] = [(x["name"], round(cov_score(x), 4)) for x in scored]
        sel["justification"]["calibration"] = (f"E2 configuration with SELECT coverage closest to nominal for {net} "
                                               f"(score {cov_score(ch):.3f}; leave-one-field-out preferred within 0.02)")
    else:
        sel["justification"]["calibration"] = f"no E2 rows for {net}: run experiments.py e2 --net {net} first"
    sel["report_baselines"] = {"smoke": {"name": "smoke", "kind": "fixed", "maps": "smoke"},
                               "ens3": {"name": "ens3", "kind": "fixed", "maps": "ens3"}}
    txt = json.dumps(sel, indent=1, default=float)
    print(txt)
    if not a.dry:
        P.SELECTION_FILE.write_text(txt)
        ledger.append({"name": "SELECTION", "family": "final", "kind": "selection", "status": "ok",
                       "what_changed": "selection.json written from SELECT ledger rows by the pre-written rule",
                       "selection": sel, "selection_sha256": ledger.sha256_file(P.SELECTION_FILE)})


if __name__ == "__main__":
    main()
