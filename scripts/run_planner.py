"""Task 3: natural-language request -> ranked features -> budgeted measurement plan (+ retrospective test).

    .venv/bin/python -I scripts/run_planner.py "<request text>" [--sample brass] [--field main] [--budget-min 20]
    .venv/bin/python -I scripts/run_planner.py --batch            # the request set in BATCH (all samples)
    .venv/bin/python -I scripts/run_planner.py --retrospective    # hide AFM, plan, reveal, score

Outputs under outputs/planner/: <slug>/plan.md, plan.png, plan.json, ranked.csv per request;
retrospective.json / retrospective.md / retrospective.png for the validation.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fimi.query import parse  # noqa: E402
from fimi import planner as P  # noqa: E402

OUT = ROOT / "outputs" / "planner"

# >= 6 varied requests across the three samples (the sponsor example verbatim first)
BATCH = [
    ("Find Cu-rich regions with notable surface relief and recommend where to measure roughness", None, None, None),
    ("Where are the Zn-rich (beta) areas in brass? Confirm their composition with EDS, 10 minutes max", None, None, None),
    ("Plan AFM line profiles to measure the step height of the raised region in the broad polymer field", None, None, None),
    ("On the polymer fine field, find the roughest areas outside the existing AFM scan and plan 2 um roughness scans, 15 min",
     None, None, None),
    ("Map the stiffness of soft domains on the polymer fine field with FIRE, 20 minutes", None, None, None),
    ("In the wire, find copper-rich areas with high relief and recommend AFM sites, 30 minutes", None, None, None),
    ("Nb-rich filaments in the superconducting wire: take high-magnification SE images of the 4 most certain ones",
     None, None, None),
    ("Find the smoothest beta areas for a 5 um reference roughness scan", None, None, None),
]


def _write_atomic(path: Path, text: str) -> None:
    import os
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def slugify(t: str, n: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")
    return s[:n].rstrip("_")


def run_request(text: str, sample=None, field=None, budget_min=None, source="auto", tile_um=3.0, name=None) -> dict:
    t0 = time.time()
    spec = parse(text)
    d = OUT / (name or slugify(text))
    d.mkdir(parents=True, exist_ok=True)
    if spec.clarification_needed:
        msg = (f"# Clarification needed\n\nRequest: \"{text}\"\n\nReason: {spec.clarification_reason}\n\n"
               f"{spec.clarification_question}\n")
        (d / "plan.md").write_text(msg)
        (d / "plan.json").write_text(json.dumps({"request": text, "spec": spec.to_dict()}, indent=1))
        print(msg)
        return {"request": text, "clarification": spec.clarification_reason, "dir": str(d.relative_to(ROOT))}
    found = P.find(spec, sample=sample, field=field, source=source, tile_um=tile_um)
    plan = P.recommend(spec, found, budget_min=budget_min, request=text)
    fig = P.plot_plan(plan, found, d / "plan.png")
    md = P.report_markdown(plan, found, figure="plan.png")
    (d / "plan.md").write_text(md)
    (d / "plan.json").write_text(json.dumps(plan.to_dict(), indent=1, default=float))
    keep = [c for c in found.table.columns if not c.startswith("_")]
    found.table[keep].to_csv(d / "ranked.csv", index=False)
    print(f"[{time.time() - t0:.0f} s] {text}\n  -> {spec.summary()}\n  -> {found.sample}/{found.field}, "
          f"{found.info.get('source')}: {len(plan.actions)} actions, {plan.total_time_s / 60:.1f} / "
          f"{plan.budget_s / 60:.0f} min, {plan.objective_bits:.2f} bits; {d.relative_to(ROOT)}")
    return {"request": text, "sample": found.sample, "field": found.field, "table": found.info.get("source"),
            "n_actions": len(plan.actions), "time_min": plan.total_time_s / 60, "budget_min": plan.budget_s / 60,
            "bits": plan.objective_bits, "dir": str(d.relative_to(ROOT)),
            "actions": [(a.label(), round(a.center_um[0], 2), round(a.center_um[1], 2), round(a.time_s / 60, 2),
                         a.features) for a in plan.actions]}


# ----------------------------------------------------------------------------- retrospective

RETRO_FIELDS = [("brass", "main"), ("polymer", "fine"), ("polymer", "broad")]


def run_retrospective(tile_um: float = 3.0, window_um: float = 1.0, n_random: int = 2000, seed: int = 0,
                      exclude_dominant: bool = False) -> dict:
    res = {}
    for s, f in RETRO_FIELDS:
        t0 = time.time()
        r = P.retrospective(s, f, tile_um=tile_um, window_um=window_um, n_random=n_random, seed=seed,
                            exclude_dominant=exclude_dominant)
        res[f"{s}/{f}"] = r
        print(f"[{time.time() - t0:.0f} s] retrospective {s}/{f}" + (" (without dominant feature)" if exclude_dominant else ""))
        for q, v in r["queries"].items():
            pl = v["pooled"]
            print(f"   {q:15s} n={pl.get('n_sites_mean', 0):.0f} base={pl.get('base_rate_mean', 0):.2f} "
                  f"P@3 {pl.get('precision@3_planner', float('nan')):.2f} (rand {pl.get('precision@3_random', float('nan')):.2f}) "
                  f"rho {pl.get('spearman_bsd', float('nan')):+.2f} (SE {pl.get('spearman_se', float('nan')):+.2f}) "
                  f"t3 {pl.get('time_planner_min', float('nan')):.1f} vs rand {pl.get('time_random_median_min', float('nan')):.1f} "
                  f"grid {pl.get('time_grid_mean_min', float('nan')):.1f} whole {pl.get('time_whole_field_min', float('nan')):.1f}")
    return res


def retro_dominant_markdown(res: dict, res_wo: dict) -> str:
    """Headline numbers with and without each field's dominant feature (tiles touching it dropped after ranking)."""
    L = ["", "# Without the dominant feature", "",
         "The same hidden rankings, scored again after dropping (after ranking) every tile that touches the field's "
         "dominant feature (fimi.calibrate.dominant_feature_mask: brass pit + 1 um; polymer-broad raised region + 1 um; "
         "polymer-fine particles > 60 nm + 0.5 um). The mask is AFM-derived and is never a ranking input. "
         "Per-offset values: retrospective_without_dominant_feature.json.", "",
         "| field | query | scored (all / without) | base rate (all / without) | P@3 planner (all / without) | "
         "P@3 random (without) | rho BSD vs AFM (all / without; range of 95% CIs without) | rho SE texture (without) | "
         "min to M=3 planner / random (without) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for fk, r in res.items():
        for q, v in r["queries"].items():
            p = v["pooled"]
            w = res_wo.get(fk, {}).get("queries", {}).get(q, {}).get("pooled", {})
            f = lambda d, k, fmt="{:.2f}": (fmt.format(d[k]) if k in d and d[k] == d[k] else "n/a")
            rng = w.get("spearman_bsd_range")
            L.append(f"| {fk} | {q} | {f(p, 'n_sites_mean', '{:.0f}')} / {f(w, 'n_sites_mean', '{:.0f}')} | "
                     f"{f(p, 'base_rate_mean')} / {f(w, 'base_rate_mean')} | {f(p, 'precision@3_planner')} / "
                     f"{f(w, 'precision@3_planner')} | {f(w, 'precision@3_random')} | {f(p, 'spearman_bsd', '{:+.2f}')} / "
                     f"{f(w, 'spearman_bsd', '{:+.2f}')} ({'' if not rng else f'{rng[0]:+.2f}..{rng[1]:+.2f}'}) | "
                     f"{f(w, 'spearman_se', '{:+.2f}')} | {f(w, 'time_planner_min', '{:.1f}')} / "
                     f"{f(w, 'time_random_median_min', '{:.1f}')} |")
    return "\n".join(L) + "\n"


def retro_markdown(res: dict) -> str:
    L = ["# Retrospective validation (generated by scripts/run_planner.py --retrospective)", "",
         "AFM hidden; tiles chosen by geometry only (>= 90 % inside the AFM scan rectangle, >= 80 % valid BSD), ranked "
         "from SE/BSD/EDS only (BSD at the Lambertian prior gain, leak correction off by an AFM-free rule, gain sigma from "
         "the other fields' calibrations; every AFM-derived column, including AFM validity, hidden); AFM revealed to score "
         "the ranked tiles that have AFM truth (>= 50 % valid AFM; the others are dropped after ranking and counted). "
         "Spearman intervals: spatial block bootstrap (2 x 2 tiles). "
         "Each number is the mean over 4 tile-grid offsets (per-offset values in retrospective.json). "
         "'qualifying' = the same request evaluated on the AFM values. Random: 2000 random orders. "
         "Time to find M = AFM time (instrument model, one box per site incl. overhead) until M qualifying sites are measured.",
         ""]
    for fk, r in res.items():
        L += [f"## {fk} (tiles {r['tile_um']} um, Sq windows {r['window_um']} um, AFM site = "
              f"{r['afm_site_box_um']:.2f} um box, {r['afm_site_time_s'] / 60:.2f} min)", "",
              "| query | sites ranked / scored | base rate | P@3 planner | P@3 random | P@3 grid | P@5 planner | P@5 random | "
              "rho BSD vs AFM (range of 95% CIs) | rho SE texture | sigma coverage (68% nominal) | median BSD/AFM | "
              "min to M=3: planner | random median | grid | whole field | oracle |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for q, v in r["queries"].items():
            p = v["pooled"]
            g = lambda k, fmt="{:.2f}": (fmt.format(p[k]) if k in p and p[k] == p[k] else "n/a")
            rng = p.get("spearman_bsd_range")
            L.append(f"| {q} | {g('n_ranked_mean', '{:.0f}')} / {g('n_sites_mean', '{:.0f}')} | {g('base_rate_mean')} | {g('precision@3_planner')} | "
                     f"{g('precision@3_random')} | {g('precision@3_grid')} | {g('precision@5_planner')} | "
                     f"{g('precision@5_random')} | {g('spearman_bsd', '{:+.2f}')} "
                     f"({'' if not rng else f'{rng[0]:+.2f}..{rng[1]:+.2f}'}) | {g('spearman_se', '{:+.2f}')} | "
                     f"{g('sigma_coverage_68')} | {g('median_ratio_bsd_over_afm')} | {g('time_planner_min', '{:.1f}')} | "
                     f"{g('time_random_median_min', '{:.1f}')} | {g('time_grid_mean_min', '{:.1f}')} | "
                     f"{g('time_whole_field_min', '{:.1f}')} | {g('time_oracle_min', '{:.1f}')} |")
        L += ["", "Same band vs full band: the table above scores against AFM smoothed like the BSD (0.1 um Gaussian, "
              "wavelengths >~ 0.5 um: BSD heights have no skill below 0.5 um and are unreliable above 8 um). Against the "
              "unsmoothed (full-band) AFM:", "",
              "| query | rho BSD vs full-band AFM | rho SE texture vs full-band AFM | median BSD/AFM full band | "
              "P@3 planner (full-band truth) | P@3 random (full-band truth) |", "|---|---|---|---|---|---|"]
        for q, v in r["queries"].items():
            p = v["pooled"]
            g = lambda k, fmt="{:.2f}": (fmt.format(p[k]) if k in p and p[k] == p[k] else "n/a")
            L.append(f"| {q} | {g('spearman_bsd_full_band', '{:+.2f}')} | {g('spearman_se_full_band', '{:+.2f}')} | "
                     f"{g('median_ratio_full_band')} | {g('precision@3_planner_full_band')} | {g('precision@3_random_full_band')} |")
        L += [""]
        for q, v in r["queries"].items():
            L.append(f"- **{q}**: \"{v['text']}\" -> {v['spec']}")
            for o in v["per_offset"]:
                pr = o["precision@3"]
                L.append(f"  - offset {o['offset_um']}: ranked {o.get('n_ranked', o['n_sites'])}, scored n={o['n_sites']} "
                         f"(unscorable in planner top 3: {o.get('unscorable_in_planner_top_k', {}).get(3, 0)}), qualifying {o['n_qualifying']}, P@3 {pr['planner']:.2f} "
                         f"vs random {pr['random_mean']:.2f} [{pr['random_95'][0]:.2f}, {pr['random_95'][1]:.2f}], "
                         f"P(random >= planner) = {pr['p_random_ge_planner']:.2f}"
                         + (f"; rho {o['spearman_bsd_vs_afm']['rho']:+.2f} [{o['spearman_bsd_vs_afm']['ci95'][0]:+.2f}, "
                            f"{o['spearman_bsd_vs_afm']['ci95'][1]:+.2f}]" if 'spearman_bsd_vs_afm' in o else ""))
        L.append("")
    return "\n".join(L) + "\n"


def retro_figure(res: dict, path: Path, tile_um=3.0, window_um=1.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    fields = list(res)
    fig, axes = plt.subplots(3, len(fields), figsize=(4.4 * len(fields), 11.5))
    for j, fk in enumerate(fields):
        s, f = fk.split("/")
        sites = P.grid_sites(s, f, tile_um=tile_um, window_um=window_um)
        ev = P.retro_eval_sites(sites)                        # geometry-only selection (no AFM validity)
        ev = ev[ev["afm_frac"] >= P.RETRO_SCORABLE_AFM_MIN]    # reveal: tiles with AFM truth
        for i, (q, lab) in enumerate((("sq", f"Sq ({window_um:g} um windows)"), ("relief", "relief p98-p2"))):
            ax = axes[i, j]
            x, y = ev[f"bsd_{q}_nm"].to_numpy(float), ev[f"afm_{q}_nm"].to_numpy(float)
            xe = ev[f"bsd_{q}_sigma_nm"].to_numpy(float)
            ax.errorbar(x, y, xerr=xe, fmt="o", ms=3.5, lw=0.6, alpha=0.75, color="#1f77b4", label="BSD (prior gain)")
            se = ev["se_texture"].to_numpy(float)
            lim = [0, np.nanmax(np.r_[x, y]) * 1.08]
            ax.plot(lim, lim, "k:", lw=0.8)
            rho = spearmanr(x, y, nan_policy="omit")[0]
            rs = spearmanr(se, y, nan_policy="omit")[0]
            ax.set_title(f"{fk}: {lab}\nSpearman BSD {rho:+.2f}, SE texture {rs:+.2f} (n={len(ev)})", fontsize=9)
            ax.set_xlabel(f"BSD-predicted {q} (nm), AFM hidden")
            ax.set_ylabel(f"AFM {q} (nm), same band as BSD (>~0.5 um)")
            ax.set_xlim(lim)
            ax.set_ylim(lim)
        ax = axes[2, j]
        qs = list(res[fk]["queries"])
        keys = [("time_planner_min", "planner"), ("time_random_median_min", "random (median)"),
                ("time_grid_mean_min", "grid"), ("time_whole_field_min", "whole field"), ("time_oracle_min", "oracle")]
        w = 0.16
        for k, (key, lab) in enumerate(keys):
            vals = [res[fk]["queries"][q]["pooled"].get(key, np.nan) for q in qs]
            ax.bar(np.arange(len(qs)) + (k - 2) * w, vals, w, label=lab)
        ax.set_xticks(np.arange(len(qs)))
        ax.set_xticklabels(qs, rotation=20, fontsize=8)
        ax.set_ylabel("AFM minutes to find 3 qualifying sites")
        ax.set_title(f"{fk}: time to answer (mean of 4 grid offsets)", fontsize=9)
        if j == 0:
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("request", nargs="?", help="natural-language request")
    ap.add_argument("--sample", choices=["brass", "polymer", "wire"])
    ap.add_argument("--field", choices=["main", "fine", "broad", "60um"])
    ap.add_argument("--budget-min", type=float)
    ap.add_argument("--source", default="auto", choices=["auto", "features", "grid"])
    ap.add_argument("--tile-um", type=float, default=3.0)
    ap.add_argument("--name", help="output sub-directory name")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--retrospective", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.request:
        run_request(a.request, a.sample, a.field, a.budget_min, a.source, a.tile_um, a.name)
    if a.batch:
        rows = [run_request(t, s, f, b, a.source, a.tile_um) for t, s, f, b in BATCH]
        _write_atomic(OUT / "batch_summary.json", json.dumps(rows, indent=1, default=float))
    if a.retrospective:
        res = run_retrospective(tile_um=a.tile_um)
        stem = "retrospective" if a.tile_um == 3.0 else f"retrospective_t{a.tile_um:g}"
        _write_atomic(OUT / f"{stem}.json", json.dumps(res, indent=1, default=float))
        res_wo = run_retrospective(tile_um=a.tile_um, exclude_dominant=True)
        _write_atomic(OUT / f"{stem}_without_dominant_feature.json", json.dumps(res_wo, indent=1, default=float))
        _write_atomic(OUT / f"{stem}.md", retro_markdown(res) + retro_dominant_markdown(res, res_wo))
        retro_figure(res, OUT / f"{stem}.png", tile_um=a.tile_um)
    if not (a.request or a.batch or a.retrospective):
        ap.print_help()


if __name__ == "__main__":
    main()
