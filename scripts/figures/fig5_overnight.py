"""Figure 5: overnight height-from-BSD trials against AFM, selected on one half of each AFM overlap and
reported on the other half.
(a) Every trial scored on SELECT (TL + BR quadrants): geometric mean over the three fields of the
    held-out 0.5-8 um RMSE ratio to classical integration; selected configurations ringed.
(b) SELECT (open marker) vs REPORT (TR + BL quadrants, opened once; filled marker, 95 % spatial-block
    bootstrap interval) for the baselines and the selected configurations; the small marker is REPORT with
    the dominant feature of each field masked.
(c) REPORT 0.5-8 um RMSE per field (nm) with 95 % block-bootstrap intervals.
(d) REPORT coverage of the nominal 68 % and 95 % intervals before and after calibration.

Reads: outputs/overnight/ledger.jsonl, outputs/overnight/selection.json, outputs/overnight/report_scores.json.
No sponsor data is read.
Run:   .venv/bin/python -I scripts/figures/fig5_overnight.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OV = S.ROOT / "outputs" / "overnight"
FIELDS = [("brass/main", "brass"), ("polymer/fine", "fine"), ("polymer/broad", "broad")]

CLASSICAL = S.INK2
HYBRID = "#8a4fd6"        # violet
GAUGE = "#c2185b"         # magenta
FAM_COL = {"classical": CLASSICAL, "vendor": S.VENDOR, "network": S.OURS, "hybrid": HYBRID, "gauge": GAUGE,
           "smoke": "#a9cdf5", "ens3": "#6aa8ec", "gauge_band": "#e889b0"}
FAM_MK = {"classical": "D", "vendor": "s", "network": "o", "hybrid": "^", "gauge": "v",
          "smoke": "o", "ens3": "o", "gauge_band": "v"}


def ledger_rows():
    rows = [json.loads(l) for l in (OV / "ledger.jsonl").read_text().splitlines() if l.strip()]
    return [r for r in rows if r.get("status") == "ok" and "select" in r and "geo_ratio_all" in r["select"].get("summary", {})]


def family(r):
    k, f = r.get("kind", ""), r.get("family", "")
    if r["name"] == "vendor":
        return "vendor"
    if f == "classical" or r["name"] in ("e3_bandgain_c",):
        return "classical"
    if k.startswith("e3_"):
        return "hybrid"
    if k.startswith("e4_"):
        return "gauge" if r["name"] != "e4_contrast_only" else None   # same exclusion as select_final.py
    if k.startswith("e2_"):
        return None                                   # interval calibration: heights unchanged
    if f in ("network", "network_adapted"):
        return "network"
    return None


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", nargs=2, metavar=("SELECTION_JSON", "SCORES_JSON"),
                    help="layout test on a dry-run selection and SELECT scores; writes to the given scores file's folder")
    a = ap.parse_args(argv)
    S.setup()
    if a.test:
        sel = json.loads(Path(a.test[0]).read_text())
        rep = json.loads(Path(a.test[1]).read_text())
    else:
        sel = json.loads((OV / "selection.json").read_text())
        rep = json.loads((OV / "report_scores.json").read_text())
    rows = ledger_rows()
    chosen = {v["name"]: fam for fam, v in sel["families"].items()}
    shown = [("classical", "classical", "classical"), ("vendor", "vendor", "vendor"), ("smoke", "smoke net", "smoke"),
             ("ens3", "3-seed ens.", "ens3")]
    lab = {"network": "network", "hybrid": "hybrid", "gauge": "with gauge"}
    for fam, v in sel["families"].items():
        shown.append((v["name"], lab[fam], fam))
    if "gauge_band" in sel.get("extra", {}):
        shown.append((sel["extra"]["gauge_band"]["name"], "gauge, band", "gauge_band"))

    fig = plt.figure(figsize=(S.WIDTH_IN, 4.3))
    # ---------------------------------------------------------------- (a) SELECT ledger
    ax = fig.add_axes([0.075, 0.585, 0.40, 0.355])
    order = ["classical", "vendor", "network", "hybrid", "gauge"]
    rng = np.random.default_rng(1)
    for i, fam in enumerate(order):
        vals = [(r["select"]["summary"]["geo_ratio_all"], r["name"]) for r in rows if family(r) == fam]
        if not vals:
            continue
        y = np.array([v for v, _ in vals])
        x = i + rng.uniform(-0.22, 0.22, y.size)
        ax.scatter(x, y, s=11, marker=FAM_MK[fam], color=FAM_COL[fam], alpha=0.55, lw=0, zorder=3)
        for xi, (v, n) in zip(x, vals):
            if n in chosen:
                ax.scatter([xi], [v], s=55, facecolors="none", edgecolors=S.INK, lw=0.9, zorder=4)
        ax.text(i, 0.63, f"n={len(vals)}", ha="center", va="bottom", fontsize=7, color=S.INK2)
    ax.axhline(1.0, color=S.INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["classical", "vendor", "network", "hybrid", "gauge"])
    ax.set_ylabel("RMSE ratio to classical")
    ax.set_ylim(0.6, 1.45)
    ax.set_title("SELECT trials")
    S.panel_label(ax, "a", x=-0.13)

    # ---------------------------------------------------------------- (b) SELECT vs REPORT
    ax = fig.add_axes([0.585, 0.585, 0.40, 0.355])
    sel_geo = {r["name"]: r["select"]["summary"]["geo_ratio_all"] for r in rows}
    for j, (m, label, fam) in enumerate(shown):
        if m not in rep["summary"]:
            continue
        g = rep["summary"][m]["geo_ratio_all"]
        gn = rep["summary"][m]["geo_ratio_nodom"]
        ci = rep["bootstrap"]["all"].get(m, {}).get("geo_ratio_ci95", [np.nan, np.nan])
        col, mk = FAM_COL[fam], FAM_MK[fam]
        ax.errorbar([j], [g], yerr=[[g - ci[0]], [ci[1] - g]], fmt=mk, ms=4.2, color=col, mec=col,
                    elinewidth=0.9, capsize=0, zorder=4)
        ax.plot([j + 0.24], [gn], mk, ms=2.6, color=col, zorder=4)               # REPORT without dominant features
        ax.plot([j, j + 0.24], [g, gn], color=col, lw=0.5, ls=(0, (1.5, 1)), zorder=3)
        if m in sel_geo:
            ax.plot([j - 0.24], [sel_geo[m]], mk, ms=4.2, mfc="white", mec=col, mew=1.0, zorder=4)
            ax.plot([j - 0.24, j], [sel_geo[m], g], color=col, lw=0.6, zorder=3)
    ax.axhline(1.0, color=S.INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
    # key
    kx, ky = -0.1, 0.78
    ax.plot([kx], [ky], "o", ms=4.2, mfc="white", mec=S.INK2, mew=1.0)
    ax.text(kx + 0.2, ky, "SELECT", va="center", fontsize=7, color=S.INK)
    ax.plot([kx], [ky - 0.045], "o", ms=4.2, color=S.INK2)
    ax.text(kx + 0.2, ky - 0.045, "REPORT", va="center", fontsize=7, color=S.INK)
    ax.plot([kx], [ky - 0.09], "o", ms=2.6, color=S.INK2)
    ax.text(kx + 0.2, ky - 0.09, "REPORT, no dom. feature", va="center", fontsize=7, color=S.INK)
    ax.set_xticks(range(len(shown)))
    ax.set_xticklabels([s[1] for s in shown], rotation=30, ha="right")
    ax.set_ylabel("RMSE ratio to classical")
    ax.set_title("SELECT vs REPORT")
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, 0.6), hi)
    S.panel_label(ax, "b", x=-0.13)

    # ---------------------------------------------------------------- (c) REPORT per field
    ax = fig.add_axes([0.075, 0.10, 0.40, 0.33])
    w = 0.8 / len(shown)
    for j, (m, label, fam) in enumerate(shown):
        for i, (k, fl) in enumerate(FIELDS):
            d = rep["fields"][k]["all"].get(m)
            if d is None:
                continue
            v = d["rmse_0.5-8"]
            ci = rep["bootstrap"]["all"].get(m, {}).get("fields", {}).get(k, {}).get("rmse_ci95", [np.nan, np.nan])
            x = i - 0.4 + w * (j + 0.5)
            ax.errorbar([x], [v], yerr=[[v - ci[0]], [ci[1] - v]], fmt=FAM_MK[fam], ms=3.6, color=FAM_COL[fam],
                        mec=FAM_COL[fam], mfc=FAM_COL[fam], elinewidth=0.8, capsize=0, zorder=4)
    ax.set_xticks(range(len(FIELDS)))
    ax.set_xticklabels([f for _, f in FIELDS])
    ax.set_ylabel("0.5–8 µm RMSE (nm)")
    ax.set_ylim(bottom=0)
    ax.set_title("REPORT, per field")
    S.panel_label(ax, "c", x=-0.13)

    # ---------------------------------------------------------------- (d) coverage
    ax = fig.add_axes([0.585, 0.10, 0.40, 0.33])
    cal = sel["extra"].get("calibrated", {}).get("name")
    raw = sel["extra"].get("uncalibrated", {}).get("name")
    for i, (k, fl) in enumerate(FIELDS):
        for m, dx, filled in ((raw, -0.1, False), (cal, 0.1, True)):
            if m is None or m not in rep["fields"][k]["all"]:
                continue
            d = rep["fields"][k]["all"][m]
            for lvl, mk in (("68", "o"), ("95", "s")):
                v = d.get(f"cov{lvl}_df", np.nan)
                ax.plot([i + dx], [v], mk, ms=4.2, color=S.OURS, mfc=S.OURS if filled else "white", mec=S.OURS, mew=1.0, zorder=4)
    for nom, txt in ((0.68, "68 %"), (0.95, "95 %")):
        ax.axhline(nom, color=S.INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.text(-0.45, nom + 0.012, txt, va="bottom", ha="left", fontsize=7, color=S.INK2, path_effects=S.HALO)
    # key: open = raw sd, filled = LOFO-scaled sd
    ax.plot([0.55], [0.44], "o", ms=4.2, mfc="white", mec=S.OURS, mew=1.0)
    ax.text(0.65, 0.44, "raw sd", va="center", fontsize=7, color=S.INK)
    ax.plot([0.55], [0.37], "o", ms=4.2, mfc=S.OURS, mec=S.OURS, mew=1.0)
    ax.text(0.65, 0.37, "calibrated", va="center", fontsize=7, color=S.INK)
    ax.set_xticks(range(len(FIELDS)))
    ax.set_xticklabels([f for _, f in FIELDS])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0.2, 1.02)
    ax.set_ylabel("coverage")
    ax.set_title("REPORT intervals")
    S.panel_label(ax, "d", x=-0.13)

    if a.test:
        out = Path(a.test[1]).with_suffix(".test.png")
        fig.savefig(out, dpi=300)
        print("wrote", out)
        return
    S.save(fig, "fig5_overnight")


if __name__ == "__main__":
    main()
