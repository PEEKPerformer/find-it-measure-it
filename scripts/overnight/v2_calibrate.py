"""Calibration of the simulator v2 terms from scalar summary statistics of the real BSD fields.

Three steps; only the first reads sponsor data, and it writes scalars only:

    # Mac (reads data/; scalars out):            outputs/overnight/v2_real_targets.json
    .venv/bin/python -I scripts/overnight/v2_calibrate.py targets
    # anywhere, synthetic only (cluster CPU job): outputs/overnight/v2_grid.json
    python scripts/overnight/v2_calibrate.py grid --config configs/sim_v2.json --procs 30
    # anywhere: per-preset values closest to the real targets
    python scripts/overnight/v2_calibrate.py pick

Statistics (identical code for real and simulated fields; the realism check of scripts/make_synth.py
computes the full spectra, this keeps the scalars that each v2 term moves):

    corr_sum_slopemag   corr(common mode, |linear slope|), 2 px smoothing      relief_darkening
    common_p02, _p10    2nd / 10th percentile of the common mode                relief_darkening
    quad_lowk           mean log10 PSD of the quadrupole mode, 0.05-0.5 cyc/um  gain_field
    quad_midk           mean log10 PSD of the quadrupole mode, 0.5-2 cyc/um     comp_quadrupole
    curl_gt8, curl_4_8  curl fraction of the linear slopes, > 8 um and 4-8 um   charging
    row_jitter          rms of the row means of the two dipole modes (high-passed along y) divided
                        by what white pixel noise gives                          line_artifacts
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "outputs" / "overnight"
PRESETS = {"brass_main": ("brass", "main"), "polymer_fine": ("polymer", "fine"), "polymer_broad": ("polymer", "broad")}


def scalar_stats(q, x, pixel_um, crop_rows=10) -> dict:
    from scipy import ndimage as ndi
    from fimi import bsd
    from make_synth import KBINS, field_stats
    st = field_stats(q, x, pixel_um, crop_rows)
    kc = np.sqrt(KBINS[1:] * KBINS[:-1])
    pq = np.log10(np.asarray(st["psd_quad"], float))
    lo = (kc >= 0.05) & (kc < 0.5) & np.isfinite(pq); mid = (kc >= 0.5) & (kc < 2.0) & np.isfinite(pq)
    out = {"corr_sum_slopemag": st["corr_sum_slopemag"], "common_p02": st["hist_common_q"][1], "common_p10": st["hist_common_q"][2],
           "quad_lowk": float(np.mean(pq[lo])) if lo.any() else float("nan"), "quad_midk": float(np.mean(pq[mid])),
           "curl_gt8": st["curl_by_band"][0], "curl_4_8": st["curl_by_band"][1], "slope_rms_lin": st["slope_rms_lin"]}
    qm = bsd.quadrant_model(q[:, crop_rows:].astype(float))
    rj = []
    for k in ("dipole_a", "dipole_b"):
        m = np.where(qm.bad, np.nan, qm.modes[k])
        rows = np.nanmean(m, 1)
        hp = rows - ndi.median_filter(rows, 15, mode="nearest")
        expected = qm.noise["mode"][k] / np.sqrt(np.sum(np.isfinite(m), 1).mean())
        rj.append(float(np.std(hp[5:-5]) / expected))
    out["row_jitter"] = float(np.mean(rj))
    return out


def cmd_targets(a):
    """Real fields -> scalar targets (Mac only; run with python -I under the Mac lock)."""
    from fimi.nn.realdata import real_field_inputs
    res = {}
    for preset, (s, f) in PRESETS.items():
        d = real_field_inputs(s, f)
        res[preset] = scalar_stats(d["fd"].quadrants, d["x"], d["pixel_um"])
        print(preset, json.dumps(res[preset]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "v2_real_targets.json").write_text(json.dumps({"note": "scalar summary statistics of the real BSD fields "
                                                          "(scripts/overnight/v2_calibrate.py targets); no images", "targets": res}, indent=1))


# grid: one term at a time on the presets, every other v2 term off
GRID = {
    "relief": [{"relief_darkening.strength": a, "relief_darkening.range_um": r} for a in (0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0) for r in (0.1, 0.3)],
    "gain": [{"gain_field.amplitude": A, "gain_field.scale_um": s, "gain_field.ramp_fraction": 0.5}
             for A in (0.0, 0.0015, 0.003, 0.006, 0.012, 0.024) for s in (5.0, 20.0)],
    "compquad": [{"comp_quadrupole.magnitude": w} for w in (0.0, 0.03, 0.06, 0.12, 0.25)],
    "charging": [{"charging.amplitude": A, "charging.scale_um": s} for A in (0.0, 0.003, 0.006, 0.012, 0.025, 0.05) for s in (4.0, 15.0)],
    "line": [{"line_artifacts.row_offset_sigma": s, "line_artifacts.glitch_row_fraction": 0.0} for s in (0.0, 0.1, 0.2, 0.4, 0.8)],
}
OFF = {"relief_darkening.strength": 0.0, "gain_field.amplitude": 0.0, "comp_quadrupole.magnitude": 0.0,
       "charging.amplitude": 0.0, "line_artifacts.row_offset_sigma": 0.0, "line_artifacts.glitch_row_fraction": 0.0}


def _one(job):
    from fimi import sim
    from fimi.nn.features import sim_inputs
    cfg_path, preset, term, setting, seed, size = job
    cfg = sim.load_config(cfg_path)
    ov = dict(cfg["measured"][preset].get("v2_overrides", {})); ov.update(OFF); ov.update(setting)
    cfg["measured"][preset]["v2_overrides"] = ov
    o = sim.simulate(np.random.default_rng([7, seed, len(preset)]), size, cfg=cfg, preset=preset)
    st = scalar_stats(o["quadrants"], sim_inputs(o), o["meta"]["pixel_um"])
    return {"preset": preset, "term": term, "setting": setting, "seed": seed, "stats": st}


def cmd_grid(a):
    from multiprocessing import Pool
    jobs = [(a.config, p, t, s, seed, a.size) for p in PRESETS for t, ss in GRID.items() for s in ss for seed in range(a.seeds)]
    t0 = time.time()
    with Pool(a.procs) as pool:
        res = pool.map(_one, jobs, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "v2_grid.json").write_text(json.dumps({"config": a.config, "size": a.size, "seeds": a.seeds, "results": res}, indent=0))
    print(f"{len(jobs)} simulations in {time.time() - t0:.0f} s")


def _one_check(job):
    from fimi import sim
    from fimi.nn.features import sim_inputs
    cfg_path, preset, seed, size = job
    o = sim.simulate(np.random.default_rng([7, seed, len(preset)]), size, cfg=sim.load_config(cfg_path), preset=preset)
    return {"config": cfg_path, "preset": preset, "seed": seed,
            "stats": scalar_stats(o["quadrants"], sim_inputs(o), o["meta"]["pixel_um"])}


def cmd_check(a):
    """All v2 terms together at the presets' own settings, beside v1 (same scene seeds)."""
    from multiprocessing import Pool
    jobs = [(c, p, seed, a.size) for c in a.configs for p in PRESETS for seed in range(a.seeds)]
    t0 = time.time()
    with Pool(a.procs) as pool:
        res = pool.map(_one_check, jobs, chunksize=1)
    (OUT / "v2_check.json").write_text(json.dumps({"size": a.size, "seeds": a.seeds, "results": res}, indent=0))
    print(f"{len(jobs)} simulations in {time.time() - t0:.0f} s")


TERM_STATS = {"relief": ["corr_sum_slopemag", "common_p02"], "gain": ["quad_lowk"], "compquad": ["quad_midk"],
              "charging": ["curl_gt8", "curl_4_8"], "line": ["row_jitter"]}


def cmd_pick(a):
    T = json.loads((OUT / "v2_real_targets.json").read_text())["targets"]
    G = json.loads((OUT / "v2_grid.json").read_text())["results"]
    out = {}
    for preset in PRESETS:
        out[preset] = {}
        for term, names in TERM_STATS.items():
            rows = [r for r in G if r["preset"] == preset and r["term"] == term]
            keys = sorted({json.dumps(r["setting"], sort_keys=True) for r in rows})
            table = []
            for k in keys:
                rr = [r for r in rows if json.dumps(r["setting"], sort_keys=True) == k]
                mean = {n: float(np.nanmean([r["stats"][n] for r in rr])) for n in names}
                # distance in units of the seed-to-seed spread (floor 0.02) so stats are comparable
                spread = {n: max(float(np.nanstd([r["stats"][n] for r in rr])), 0.02) for n in names}
                dist = float(np.sqrt(np.mean([((mean[n] - T[preset][n]) / spread[n]) ** 2 for n in names])))
                table.append((dist, json.loads(k), mean))
            table.sort(key=lambda t: t[0])
            out[preset][term] = {"best": table[0][1], "best_stats": table[0][2], "target": {n: T[preset][n] for n in names},
                                 "zero_setting_stats": next(t[2] for t in table if all(v == 0.0 for kk, v in t[1].items()
                                                                                         if kk.endswith(("strength", "amplitude", "magnitude", "row_offset_sigma")))),
                                 "table": [{"dist": d, "setting": s, "stats": m} for d, s, m in table]}
            print(f"{preset:14s} {term:9s} best {table[0][1]}  sim {table[0][2]}  real { {n: round(T[preset][n], 4) for n in names} }")
    (OUT / "v2_pick.json").write_text(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("targets")
    g = sp.add_parser("grid"); g.add_argument("--config", default=str(ROOT / "configs" / "sim_v2.json"))
    g.add_argument("--procs", type=int, default=8); g.add_argument("--size", type=int, default=1000); g.add_argument("--seeds", type=int, default=2)
    sp.add_parser("pick")
    c = sp.add_parser("check"); c.add_argument("--configs", nargs="+", default=["configs/sim_default.json", "configs/sim_v2.json"])
    c.add_argument("--procs", type=int, default=4); c.add_argument("--size", type=int, default=1000); c.add_argument("--seeds", type=int, default=6)
    a = ap.parse_args(argv)
    {"targets": cmd_targets, "grid": cmd_grid, "pick": cmd_pick, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
