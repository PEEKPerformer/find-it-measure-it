"""E6: does the reconstruction map local roughness? Per 3 um tile, RMS height in a band, predicted vs AFM.

    .venv/bin/python -I scripts/overnight/e6_roughness.py --maps classical,vendor,ens3,full_s1_tile1024 [--region select]

For each field and each SELECT fold (fit quadrant -> scored quadrant): the map's gain + plane are fitted
on the fit quadrant (the same nuisance model as the primary metric); both the fitted map and the AFM are
band-passed over the scored quadrant only (normalized convolution, protocol band filters); per 3 um tile
that is at least 75 % inside the scored quadrant, the RMS of the band is taken. Metrics per band
(0.5-2, 2-8, 0.5-8 um): Pearson r of log10 tile RMS (predicted vs AFM), the median ratio predicted/AFM,
and the fraction of tiles within a factor 1.5. With and without the dominant feature (tiles touching it
dropped). No AFM from the scored quadrant enters any fitted quantity.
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
import nnutil as N  # noqa: E402
import protocol as P  # noqa: E402
from fimi import calibrate as C  # noqa: E402

TILE_UM = 3.0
BANDS = ((0.5, 2.0), (2.0, 8.0), (0.5, 8.0))


def map_of(name, s, f):
    if name in ("classical", "vendor"):
        return P.baseline_preds(s, f)[name]
    return N.load_preds(name, P.fkey(s, f), ("height",))["height"]


def band(a, support, px, lo, hi):
    a0 = np.where(support, a, 0.0)
    l1 = C.lowpass(a0, support, C.SIGMA_PER_WAVELENGTH * lo / px)
    l2 = C.lowpass(a0, support, C.SIGMA_PER_WAVELENGTH * hi / px)
    return np.where(support, l1 - l2, np.nan)


def tile_rms(e, support, px, exclude=None, min_fill=0.75):
    t = max(int(round(TILE_UM / px)), 2)
    ny, nx = e.shape
    out = []
    for y in range(0, ny - t + 1, t):
        for x in range(0, nx - t + 1, t):
            m = support[y:y + t, x:x + t]
            if m.mean() < min_fill:
                continue
            if exclude is not None and exclude[y:y + t, x:x + t].any():
                continue
            v = e[y:y + t, x:x + t][m]
            v = v[np.isfinite(v)]
            if v.size < min_fill * t * t:
                continue
            out.append(((y, x), float(np.sqrt(np.mean((v - v.mean()) ** 2)))))
    return out


def evaluate(maps, region="select"):
    if region != "select":
        raise PermissionError("E6 is SELECT-only")
    res = {}
    for s, f in P.FIELDS:
        k = P.fkey(s, f)
        afm, asig, valid = C.afm_on_grid(s, f)
        px = C.pixel_um(s, f)
        dom = C.dominant_feature_mask(s, f)
        res[k] = {}
        preds = {m: map_of(m, s, f) for m in maps}
        for variant, exc in (("all", None), ("nodom", dom)):
            acc = {m: {b: ([], []) for b in BANDS} for m in maps}
            for a, b in P.SELECT_FOLDS:
                fm = P.quadrant(s, f, a) & valid
                sm = P.quadrant(s, f, b) & valid
                if exc is not None:
                    fm &= ~exc
                ny, nx = afm.shape
                yy, xx = np.mgrid[0:ny, 0:nx]
                rr, cc = np.nonzero(fm | sm)
                xc = (xx - cc.mean()) * px; yc = (yy - rr.mean()) * px
                for m, pv in preds.items():
                    ok = np.isfinite(pv)
                    f2 = fm & ok; s2 = sm & ok
                    p = C._nuisance_fit(np.where(f2, afm, 0.0), np.nan_to_num(pv)[None], f2, xc, yc, "gain+plane")
                    gp = p["gains"][0] * np.nan_to_num(pv)
                    for lo, hi in BANDS:
                        Ab = band(afm, s2, px, lo, hi)
                        Pb = band(gp, s2, px, lo, hi)
                        ta = dict(tile_rms(Ab * 1e3, s2, px, exc))
                        tp = dict(tile_rms(Pb * 1e3, s2, px, exc))
                        keys = sorted(set(ta) & set(tp))
                        acc[m][(lo, hi)][0].extend(ta[q] for q in keys)
                        acc[m][(lo, hi)][1].extend(tp[q] for q in keys)
            res[k][variant] = {}
            for m in maps:
                d = {}
                for (lo, hi), (ta, tp) in acc[m].items():
                    ta = np.array(ta); tp = np.array(tp)
                    good = (ta > 0) & (tp > 0)
                    la, lp = np.log10(ta[good]), np.log10(tp[good])
                    ratio = tp[good] / ta[good]
                    d[f"{lo:g}-{hi:g}"] = {"n_tiles": int(good.sum()), "r_log": float(np.corrcoef(la, lp)[0, 1]) if good.sum() > 2 else float("nan"),
                                           "median_ratio": float(np.median(ratio)), "frac_within_1.5x": float(np.mean((ratio < 1.5) & (ratio > 1 / 1.5))),
                                           "afm_tile_rms_median_nm": float(np.median(ta[good]))}
                res[k][variant][m] = d
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default="classical,vendor,ens3")
    a = ap.parse_args(argv)
    maps = a.maps.split(",")
    t0 = time.time()
    with ledger.mac_lock():
        res = evaluate(maps)
    (P.OUT / "evals").mkdir(exist_ok=True)
    (P.OUT / "evals" / "e6_roughness.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        for variant in ("all", "nodom"):
            for m, d in v[variant].items():
                print(f"[e6] {k:14s} {variant:5s} {m:24s} " + "  ".join(
                    f"{b}: r_log {x['r_log']:+.2f} med {x['median_ratio']:.2f} in1.5x {x['frac_within_1.5x']:.2f} (n {x['n_tiles']})"
                    for b, x in d.items()), flush=True)
    ledger.append({"name": "e6_tile_roughness", "family": "diagnostic", "kind": "e6_roughness", "status": "ok",
                   "what_changed": f"E6: per-3-um-tile band RMS, predicted vs AFM (SELECT folds; gain+plane from the fit quadrant); maps {maps}",
                   "result": res, "wall_s": time.time() - t0})


if __name__ == "__main__":
    main()
