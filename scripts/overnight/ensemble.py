"""Deep-ensemble baseline from already-scored members (maps saved by eval_ckpt.py under
outputs/overnight/preds/<member>/): slope fields averaged, integrated once with the same weighted
Poisson operator; height sd = aleatoric (slope draws from the mean of the members' predicted
variances, inflated by the mean of the members' synthetic inflation factors) combined in quadrature
with the epistemic term (sd over the members' own integrated heights, each plane-removed).

    .venv/bin/python -I scripts/overnight/ensemble.py --members full_s0,full_s1,full_s2 --name ens3 [--note ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger  # noqa: E402


def build(members, name, n_samples=16, log=print):
    import nnutil as N
    import protocol as P
    from fimi import bsd
    from fimi.nn.infer import integrate
    rows = [r for r in ledger.read() if r.get("name") in members and r.get("status") == "ok"]
    infl = [r.get("ckpt_meta", {}).get("inflate", 1.0) for r in rows] or [1.0]
    inflate = float(np.mean(infl))
    maps = {}
    for s, f in P.FIELDS:
        k = P.fkey(s, f)
        ms = [N.load_preds(m, k, ("slope_x", "slope_y", "sigma_x", "sigma_y", "height")) for m in members]
        px = N.field_inputs(s, f)["pixel_um"]
        valid = N.field_inputs(s, f)["x"][5] > 0
        sx = np.mean([m["slope_x"] for m in ms], 0); sy = np.mean([m["slope_y"] for m in ms], 0)
        vx = np.mean([m["sigma_x"] ** 2 for m in ms], 0); vy = np.mean([m["sigma_y"] ** 2 for m in ms], 0)
        pred = {"slope_x": sx, "slope_y": sy, "sigma_x": np.sqrt(vx), "sigma_y": np.sqrt(vy)}
        r = integrate(pred, px, valid, n_samples=n_samples, inflate=inflate, rng=np.random.default_rng(0))
        h = np.where(valid, r["height"], np.nan)
        hs = np.stack([bsd.remove_plane(np.where(valid, m["height"], np.nan), valid) for m in ms])
        epi = np.nanstd(hs, 0, ddof=1) if len(ms) > 1 else np.zeros_like(h)
        alea = r["height_sd"]
        sd = np.sqrt(alea ** 2 + epi ** 2)
        arrays = {"slope_x": sx, "slope_y": sy, "sigma_x": pred["sigma_x"], "sigma_y": pred["sigma_y"], "height": h,
                  "height_sd": np.where(valid, sd, np.nan), "height_sd_alea": np.where(valid, alea, np.nan),
                  "height_sd_epi": np.where(valid, epi, np.nan)}
        N.save_preds(name, k, arrays)
        maps[k] = arrays
        log(f"[ensemble] {k}: median sd alea {np.nanmedian(alea) * 1e3:.2f} nm, epi {np.nanmedian(epi) * 1e3:.2f} nm")
    return maps, inflate


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--members", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--family", default="network")
    a = ap.parse_args(argv)
    import protocol as P
    members = a.members.split(",")
    t0 = time.time()
    row = {"name": a.name, "family": a.family, "kind": "ensemble", "members": members,
           "what_changed": a.note or f"ensemble of {members}: mean slopes, one integration; sd = aleatoric (+) epistemic"}
    try:
        with ledger.mac_lock():
            maps, inflate = build(members, a.name)
            preds, sdd = {}, {}
            for s, f in P.FIELDS:
                k = P.fkey(s, f)
                d = P.baseline_preds(s, f)
                d[a.name] = maps[k]["height"]
                d[a.name + "__alea_only"] = maps[k]["height"]
                preds[k] = d
                sdd[k] = {a.name: maps[k]["height_sd"], a.name + "__alea_only": maps[k]["height_sd_alea"]}
            ev = P.evaluate(preds, "select", sds=sdd)
        row["select"] = P.ledger_select(ev, a.name)
        row["coverage_alea_only"] = {k: {q: v[q] for q in v if q.startswith("cov")}
                                     for k, v in P.ledger_select(ev, a.name + "__alea_only")["fields"].items()}
        row["inflate_mean"] = inflate
        row["status"] = "ok"
        (P.OUT / "evals" / f"{a.name}.json").write_text(json.dumps(ev, indent=1, default=float))
        sm = row["select"]["summary"]
        print(f"[ensemble] {a.name}: geo {sm['geo_ratio_all']:.3f} / nodom {sm['geo_ratio_nodom']:.3f}; " +
              ", ".join(f"{k} {v['rmse_0.5-8']:.2f} nm cov68 {v.get('cov68_df', float('nan')):.2f}" for k, v in row["select"]["fields"].items()))
    except Exception as e:  # noqa: BLE001
        import traceback
        row["status"] = "failed"; row["error"] = f"{type(e).__name__}: {e}"; row["traceback"] = traceback.format_exc()[-2000:]
        print(row["traceback"], file=sys.stderr)
    row["wall_s"] = time.time() - t0
    ledger.append(row)


if __name__ == "__main__":
    main()
