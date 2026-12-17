"""E6 diagnostic for "Measure It": heights of individual AFM-segmented objects.

For each fold of a region (fit quadrant -> scored quadrant), each method's height map gets the fold's
nuisance fit (gain + plane on the fit quadrant, as in the protocol; plane only for builders that fit
their own gain), and the objects that lie in the scored quadrant are measured:

  polymer fine   every AFM-segmented object (outputs/afm/seg_polymer_fine_labels.npy) with >= 10 px and
                 > 50 % of its pixels in the scored quadrant: height = 95th percentile of
                 (map - 3 um rolling background) inside the object
  brass main     the pit (seg_brass_labels.npy[0]), its part inside the scored quadrant if that part
                 holds > 20 % of the pit: depth = median of a 1-2 um ring outside - 5th percentile inside
  polymer broad  the raised region (seg_polymer_broad_raised_region.npy), same rule: step = median
                 inside - median of a 1-2 um ring outside (REPORT only; SELECT holds none of it)

Compared with the same quantity on the AFM: slope through the origin, r, RMSE and median ratio over
objects. A diagnostic: nothing here is a selection candidate.

    .venv/bin/python -I scripts/overnight/e6_features.py [--net ens6_tile1024]     # SELECT
FINAL calls measure("report", ...) inside its single REPORT opening.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger  # noqa: E402

FIELDS_BY_REGION = {"select": (("polymer", "fine"), ("brass", "main")),
                    "report": (("polymer", "fine"), ("brass", "main"), ("polymer", "broad"))}


def _labels(s, f, afm):
    from fimi import calibrate as C
    if (s, f) == ("polymer", "fine"):
        labs = np.load(C.AFM_OUT / "seg_polymer_fine_labels.npy")[0]
        a = C.afm_array_to_grid(labs.astype(float), s, f, order=0)
        lab = np.rint(np.nan_to_num(a, nan=0.0)).astype(int)
    elif (s, f) == ("brass", "main"):
        seg = np.load(C.AFM_OUT / "seg_brass_labels.npy")
        lab = (np.nan_to_num(C.afm_array_to_grid(seg[0].astype(float), s, f)) > 0.5).astype(int)
    else:
        m = np.load(C.AFM_OUT / "seg_polymer_broad_raised_region.npy").astype(float)
        lab = (np.nan_to_num(C.afm_array_to_grid(m, s, f)) > 0.5).astype(int)
    lab[~np.isfinite(afm)] = 0
    return lab


def measure(region: str, fixed_by_field: dict, builders: dict, log=print) -> dict:
    """fixed_by_field {fkey: {method: map}} (classical and vendor are added here); builders
    {method: fn(ctx)} as in perfold.evaluate. Caller holds the Mac lock (and, for REPORT, the seal is
    enforced by protocol.quadrant)."""
    import perfold as PF
    import protocol as P
    from fimi import calibrate as C
    from fimi.afm import local_background
    res = {}
    for s, f in FIELDS_BY_REGION[region]:
        k = P.fkey(s, f)
        px = C.pixel_um(s, f)
        afm, asig, valid = C.afm_on_grid(s, f)
        base = P.baseline_preds(s, f)
        fixed = {"classical": base["classical"]}
        if base.get("vendor") is not None:
            fixed["vendor"] = base["vendor"]
        fixed.update(fixed_by_field.get(k, {}))
        names = list(fixed) + list(builders)
        lab = _labels(s, f, afm)
        rows = {m: [] for m in names + ["afm"]}
        obj_info = []
        for fit_q, score_q in P.region_folds(region):
            fq = P.quadrant(s, f, fit_q); sq = P.quadrant(s, f, score_q)
            fitm = fq & valid
            ctx = PF.Ctx(s, f, fit_q, score_q, fitm, None, np.where(fitm, afm, np.nan), np.where(fitm, asig, np.nan), px, "all")
            maps = {}
            for m in names:
                if m in fixed:
                    pred, fit = fixed[m], "gain+plane"
                else:
                    r = builders[m](ctx)
                    if isinstance(r, dict):
                        pred, fit = r["pred"], r.get("fit", "gain+plane")
                    elif isinstance(r, tuple):
                        pred, fit = r[0], "gain+plane"
                    else:
                        pred, fit = r, "gain+plane"
                _, full, _, _ = ctx.nuisance(pred, fit)
                maps[m] = np.where(np.isfinite(pred), full, np.nan) * 1e3                     # nm
            maps["afm"] = afm * 1e3
            box = C._bbox(sq & np.isfinite(afm), int(1.5 / px))          # stays inside the 2 um guard gap
            L = lab[box]; Q = sq[box]
            qmin = 0.5 if (s, f) == ("polymer", "fine") else 0.2
            ids = [i for i in np.unique(L[L > 0]) if (L == i).sum() >= 10 and (Q[L == i]).mean() > qmin]
            if not ids:
                continue
            if (s, f) == ("polymer", "fine"):
                rel = {m: z[box] - local_background(z[box], px, 3.0) for m, z in maps.items()}
            for i in ids:
                mk = (L == i) & Q
                if (s, f) == ("polymer", "fine"):
                    vals = {m: float(np.nanpercentile(rel[m][mk], 95)) for m in maps}
                else:
                    ring = (ndi.binary_dilation(L == i, iterations=int(round(2.0 / px)))
                            & ~ndi.binary_dilation(L == i, iterations=int(round(1.0 / px))) & Q)
                    if (s, f) == ("brass", "main"):
                        vals = {m: float(np.nanmedian(maps[m][box][ring]) - np.nanpercentile(maps[m][box][mk], 5)) for m in maps}
                    else:
                        vals = {m: float(np.nanmedian(maps[m][box][mk]) - np.nanmedian(maps[m][box][ring])) for m in maps}
                if not all(np.isfinite(v) for v in vals.values()):
                    continue
                for m in maps:
                    rows[m].append(vals[m])
                obj_info.append({"fold": f"{fit_q}->{score_q}", "label": int(i), "n_px": int(mk.sum()), "afm_nm": vals["afm"]})
        A = np.array(rows["afm"])
        out = {"n_objects": int(A.size), "afm_nm": {"median": float(np.median(A)) if A.size else None,
                                                     "max": float(A.max()) if A.size else None}, "methods": {}}
        for m in names:
            if not A.size:
                continue
            Y = np.array(rows[m])
            d = {"slope_through_origin": float(Y @ A / (A @ A)),
                 "r": float(np.corrcoef(A, Y)[0, 1]) if A.size > 2 else float("nan"),
                 "rmse_nm": float(np.sqrt(np.mean((Y - A) ** 2))), "median_ratio": float(np.median(Y / A))}
            if (s, f) == ("polymer", "fine"):
                for tag, sel in (("le60nm", A <= 60), ("gt60nm", A > 60)):
                    d[tag] = ({"n": int(sel.sum()), "median_ratio": float(np.median(Y[sel] / A[sel])),
                               "rmse_nm": float(np.sqrt(np.mean((Y[sel] - A[sel]) ** 2)))} if sel.any() else None)
            out["methods"][m] = d
            log(f"[feat] {region} {k} {m:34s} n {A.size:3d} slope {d['slope_through_origin']:.2f} r {d['r']:.2f} "
                f"rmse {d['rmse_nm']:.1f} nm median ratio {d['median_ratio']:.2f}"
                + (f" | <=60 nm {d['le60nm']['median_ratio']:.2f} (n {d['le60nm']['n']}), >60 nm "
                   f"{d['gt60nm']['median_ratio'] if d.get('gt60nm') else float('nan'):.2f}" if d.get("le60nm") else ""))
        out["objects"] = obj_info
        out["values"] = rows
        res[k] = out
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="ens6_tile1024")
    a = ap.parse_args(argv)
    t0 = time.time()
    with ledger.mac_lock():
        import experiments as E
        import nnutil as N
        import protocol as P
        net = a.net
        e3b, _ = E.e3_builders(net)
        e4b, _ = E.e4_builders(net, with_hybrid=True)
        fixed = {P.fkey(s, f): {net: N.load_preds(net, P.fkey(s, f))["height"]} for s, f in P.FIELDS}
        builders = {f"e3_wiener[{net}]": e3b[f"e3_wiener[{net}]"], f"e4_xfer_h[{net}]": e4b[f"e4_xfer_h[{net}]"],
                    f"e4_xfer_h_band[{net}]": e4b[f"e4_xfer_h_band[{net}]"]}
        res = measure("select", fixed, builders)
    (P.OUT / "evals" / "e6_features.json").write_text(json.dumps(res, indent=1, default=float))
    ledger.append({"name": "e6_object_heights", "family": "diagnostic", "kind": "e6_features", "status": "ok",
                   "what_changed": "E6 diagnostic (no method scored): per-object heights (fine particles) and the pit depth "
                                   "(brass) on SELECT, each map with its fold's nuisance fit, vs AFM (supersedes the earlier "
                                   "row of the same name, which missed the brass pit)",
                   "result": {k: {kk: vv for kk, vv in v.items() if kk not in ("objects", "values")} for k, v in res.items()},
                   "wall_s": time.time() - t0})


if __name__ == "__main__":
    main()
