"""Overnight evaluation protocol for BSD height against AFM. It was fixed before any experiment
was run and is not changed afterward.

Reads sponsor data. Run as  .venv/bin/python -I scripts/overnight/protocol.py [--validate]

Why there is a protocol
-----------------------
Only three fields have AFM (brass/main, polymer/fine, polymer/broad). Trying many variants and
keeping whichever scores best on those fields would select on the test set. The registered AFM
overlap of each field is therefore split, once and from geometry alone, into a SELECT region
(used for every choice made tonight) and a REPORT region (opened exactly once, at the end, after
outputs/overnight/selection.json has been written).

Regions
-------
* The AFM scan rectangle is pushed through the measured registration onto the BSD grid
  (`fimi.calibrate.afm_footprint_on_grid`). That uses no AFM height, validity or other measured value.
* The footprint is cut at its median row and median column into a 2 x 2 grid of quadrants in the
  BSD pixel grid: TL, TR, BL, BR (row 0 at the top).
* A guard band of GUARD_UM = 1 um on EACH side of both cuts is removed, so adjacent quadrants are
  at least 2 um apart.
* SELECT = TL + BR (the diagonal pair); REPORT = TR + BL (the other pair).
* Scored pixels are additionally AFM-valid (`afm_on_grid` valid) and finite in every prediction
  scored together (as in `score_heights`).

Scoring inside a region (out-of-sample for the gain + plane fit)
----------------------------------------------------------------
`fimi.calibrate.score_heights(mask=...)` cannot be used as is: its folds split the mask at the
median column / row, which for a diagonal pair of quadrants of unequal valid-pixel counts can cut
through one quadrant, and its band filters run over the whole mask. `score_region` here re-implements
the same nuisance model and metrics with explicit folds:
* SELECT folds: fit on TL -> score on BR, fit on BR -> score on TL (REPORT: TR -> BL, BL -> TR).
* The nuisance model is the harness's: AFM ~ gain * pred + offset + tilt_x x + tilt_y y
  (`calibrate._nuisance_fit`, broadband, fitted on the fit quadrant only).
* Band-passed maps of the scored quadrant are computed by normalized convolution over the SCORED
  QUADRANT ONLY (band_support="score"), so no AFM pixel outside the scored quadrant enters a score,
  and no REPORT pixel ever enters a SELECT number.
* Validation (`--validate`): with band_support="mask" and the harness's own four folds on the whole
  overlap, `score_region` reproduces `score_heights(..., n_registration_draws=0)` to rounding on the
  classical reconstruction, and the documented whole-overlap classical numbers
  (docs/findings/task2_geometry.md section 1). That check computes whole-overlap numbers for the
  classical reconstruction only, which were already published; it computes nothing on REPORT alone.

Metrics (fixed here, before any result was seen)
------------------------------------------------
PRIMARY
  * held-out RMSE (nm) in the 0.5-8 um band after the gain + plane fit, per field, mean over the
    two folds of the region: `rmse_0.5-8`.
  * the geometric mean over the three fields of (RMSE / classical RMSE), classical scored on the
    same pixels in the same call: `geo_ratio`.
SECONDARY
  * held-out r in the 0.5-2 and 2-8 um bands;
  * total plane-free ("datum-free") RMSE: same gain, a best plane removed from AFM and prediction on
    the scored quadrant;
  * fitted gain (fold mean) and its spread (|g_1 - g_2| / 2 / |mean|);
  * empirical coverage of the nominal 68 % and 95 % intervals, where the method gives a height sd:
    z = residual / sqrt((gain * sd)^2 + sigma_AFM^2) on the scored quadrant, residual = plane-free
    (datum-free) residual; also the old definition (strict residual minus its mean, as in
    scripts/eval_recon_real.py) for continuity.
Every metric is reported with and without the field's dominant feature
(`fimi.calibrate.dominant_feature_mask`: brass pit, polymer-fine tall particles, polymer-broad
raised region). "Without" removes the feature from both fit and scored pixels, as in task2.

Bootstrap (FINAL only): spatial blocks of BOOT_BLOCK_UM = 3 um inside each scored quadrant,
2000 resamples, paired across methods (same blocks) for ratios.

REPORT guard
------------
`region_mask(..., "report")` and the TR / BL quadrants raise unless the environment variable
FIMI_OVERNIGHT_OPEN_REPORT=1 is set AND outputs/overnight/selection.json exists. Every opening is
appended to outputs/overnight/report_openings.jsonl.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import sys
import traceback
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fimi import calibrate as C  # noqa: E402

OUT = ROOT / "outputs" / "overnight"
FIELDS = (("brass", "main"), ("polymer", "fine"), ("polymer", "broad"))
GUARD_UM = 1.0
BAND_EDGES = (0.1, 0.5, 2.0, 8.0)
PRIMARY_BAND = "0.5-8"
SECONDARY_R_BANDS = ("0.5-2", "2-8")
SELECT_QUADRANTS = ("TL", "BR")
REPORT_QUADRANTS = ("TR", "BL")
SELECT_FOLDS = (("TL", "BR"), ("BR", "TL"))
REPORT_FOLDS = (("TR", "BL"), ("BL", "TR"))
BOOT_BLOCK_UM = 3.0
COVERAGE_LEVELS = (0.68, 0.95)
Z_68, Z_95 = 0.994458, 1.959964          # two-sided normal quantiles for 68 % and 95 %
SELECTION_FILE = OUT / "selection.json"
OPENINGS_FILE = OUT / "report_openings.jsonl"


def fkey(sample, field):
    return f"{sample}/{field}"


# ----------------------------------------------------------------------------- regions

def report_unlocked() -> bool:
    return os.environ.get("FIMI_OVERNIGHT_OPEN_REPORT") == "1" and SELECTION_FILE.exists()


def _log_opening(what: str):
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"time": _dt.datetime.now().isoformat(timespec="seconds"), "what": what, "argv": sys.argv,
           "pid": os.getpid()}
    with open(OPENINGS_FILE, "a") as f:
        f.write(json.dumps(rec) + "\n")


@lru_cache(maxsize=3)
def _quadrants(sample: str, field: str):
    fp = C.afm_footprint_on_grid(sample, field)            # geometry only (no AFM values)
    px = C.pixel_um(sample, field)
    rr, cc = np.nonzero(fp)
    r0, c0 = float(np.median(rr)), float(np.median(cc))
    g = GUARD_UM / px
    ny, nx = fp.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    top, bot = yy < r0 - g, yy > r0 + g
    left, right = xx < c0 - g, xx > c0 + g
    q = {"TL": fp & top & left, "TR": fp & top & right, "BL": fp & bot & left, "BR": fp & bot & right}
    info = {"footprint_px": int(fp.sum()), "cut_row": r0, "cut_col": c0, "guard_px": g, "pixel_um": px,
            "quadrant_px": {k: int(v.sum()) for k, v in q.items()},
            "quadrant_size_um": {k: [float((np.ptp(np.nonzero(v)[0]) + 1) * px), float((np.ptp(np.nonzero(v)[1]) + 1) * px)]
                                 for k, v in q.items()}}
    return q, info


def quadrant(sample: str, field: str, name: str) -> np.ndarray:
    if name in REPORT_QUADRANTS:
        if not report_unlocked():
            raise PermissionError("REPORT quadrants are sealed until FINAL (selection.json + FIMI_OVERNIGHT_OPEN_REPORT=1)")
        _log_opening(f"quadrant {name} {sample}/{field}")
    return _quadrants(sample, field)[0][name].copy()


def region_mask(sample: str, field: str, region: str) -> np.ndarray:
    names = {"select": SELECT_QUADRANTS, "report": REPORT_QUADRANTS}[region]
    m = np.zeros_like(_quadrants(sample, field)[0]["TL"])
    for n in names:
        m |= quadrant(sample, field, n)
    return m


def region_folds(region: str):
    return {"select": SELECT_FOLDS, "report": REPORT_FOLDS}[region]


def region_info(sample: str, field: str) -> dict:
    """Geometry of the split and where the dominant feature falls (fractions of its pixels inside the
    footprint). Uses the dominant-feature mask (AFM-derived) only to record its location."""
    q, info = _quadrants(sample, field)
    dom = C.dominant_feature_mask(sample, field)
    fp = C.afm_footprint_on_grid(sample, field)
    d = dom & fp
    n = max(int(d.sum()), 1)
    frac = {k: float((d & v).sum() / n) for k, v in q.items()}
    frac["guard"] = float(1 - sum(frac.values()))
    out = dict(info)
    out["dominant_feature"] = C.DOMINANT_FEATURE[(sample, field)][0]
    out["dominant_feature_px_in_footprint"] = int(d.sum())
    out["dominant_feature_fraction_by_quadrant"] = frac
    out["dominant_feature_fraction_select"] = frac["TL"] + frac["BR"]
    out["dominant_feature_fraction_report"] = frac["TR"] + frac["BL"]
    out["dominant_feature_fraction_of_quadrant"] = {k: float((d & v).sum() / max(v.sum(), 1)) for k, v in q.items()}
    return out


# ----------------------------------------------------------------------------- scoring

def band_names():
    return C.band_names(BAND_EDGES) + [PRIMARY_BAND]


def _bands(a, support, px, dens):
    """All bands of `a` over `support` (normalized convolution, calibrate.lowpass): the four harness
    bands plus the primary 0.5-8 band = L(0.5) - L(8)."""
    lows = {e: C.lowpass(a, support, C.SIGMA_PER_WAVELENGTH * e / px, dens[e]) for e in BAND_EDGES}
    e = BAND_EDGES
    out = {f"{e[i]:g}-{e[i + 1]:g}": lows[e[i]] - lows[e[i + 1]] for i in range(len(e) - 1)}
    out[f">{e[-1]:g}"] = lows[e[-1]]
    out[PRIMARY_BAND] = lows[0.5] - lows[8.0]
    return out


def _dens(support, px):
    return {e: C._gauss(support.astype(float), C.SIGMA_PER_WAVELENGTH * e / px) for e in BAND_EDGES}


def score_region(preds: dict, sample: str, field: str, folds, *, sds: dict | None = None, exclude: np.ndarray | None = None,
                 band_support: str = "score", fit: str = "gain+plane", masks: dict | None = None,
                 keep_residuals: bool = False) -> dict:
    """Score height-like maps with explicit spatial folds.

    preds   {name: 2-D map or list of maps (one gain each)} on the BSD grid, any units
    folds   iterable of (fit_mask, score_mask, fit_name, score_name) boolean maps, or of quadrant-name
            pairs such as SELECT_FOLDS (then `masks` or the region quadrants are used)
    sds     {name: 2-D height sd map in the prediction's own units} for coverage (optional)
    exclude boolean map removed from fit and scored pixels (e.g. the dominant feature)
    band_support "score": bands over the scored quadrant only (protocol); "mask": over the union of
            all pixels (reproduces calibrate.score_heights)
    """
    afm, asig, valid = C.afm_on_grid(sample, field)
    px = C.pixel_um(sample, field)
    P = {k: (np.stack([np.asarray(x, float) for x in v]) if isinstance(v, (list, tuple)) else np.asarray(v, float))
         for k, v in preds.items()}
    m0 = valid.copy()
    for v in P.values():
        m0 &= np.isfinite(v).all(0) if v.ndim == 3 else np.isfinite(v)
    if exclude is not None:
        m0 &= ~exclude
    fl = []
    for f in folds:
        if isinstance(f[0], str):
            a, b = f
            fm = (masks or {}).get(a); sm = (masks or {}).get(b)
            fm = quadrant(sample, field, a) if fm is None else fm
            sm = quadrant(sample, field, b) if sm is None else sm
            fl.append((fm & m0, sm & m0, a, b))
        else:
            fl.append((f[0] & m0, f[1] & m0, f[2], f[3]))
    union = np.zeros_like(m0)
    for fm, sm, _, _ in fl:
        union |= fm | sm
    sl = C._bbox(union, 8)
    A = afm[sl]; S = np.nan_to_num(asig[sl]); U = union[sl]
    Pc = {k: (v[(slice(None),) + sl] if v.ndim == 3 else v[sl]) for k, v in P.items()}
    SDc = {k: np.asarray(v, float)[sl] for k, v in (sds or {}).items() if k in P}
    ny, nx = U.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr, cc = np.nonzero(U)
    xc = (xx - cc.mean()) * px; yc = (yy - rr.mean()) * px
    names = band_names()
    cache = {}

    def bands_of(arr, support_key, support):
        if support_key not in cache:
            cache[support_key] = {"dens": _dens(support, px)}
        return _bands(np.where(support, arr, 0.0), support, px, cache[support_key]["dens"])

    if band_support == "mask":
        bA_all = bands_of(A, "union", U); bX_all = bands_of(xc, "union", U); bY_all = bands_of(yc, "union", U)
        bP_all = {k: [bands_of(p, "union", U) for p in (v[None] if v.ndim == 2 else v)] for k, v in Pc.items()}
    res = {k: [] for k in Pc}
    resid = {k: [] for k in Pc}
    for fi, (fsel, ssel, fn, sn) in enumerate(fl):
        fsel = fsel[sl]; ssel = ssel[sl]
        if fsel.sum() < 100 or ssel.sum() < 100:
            raise RuntimeError(f"fold {fn}->{sn} of {sample}/{field} has too few pixels ({fsel.sum()}, {ssel.sum()})")
        if band_support == "score":
            key = f"score{fi}"
            bA = bands_of(A, key, ssel); bX = bands_of(xc, key, ssel); bY = bands_of(yc, key, ssel)
        else:
            bA, bX, bY = bA_all, bX_all, bY_all
        for k, pv in Pc.items():
            P3 = pv[None] if pv.ndim == 2 else pv
            p = C._nuisance_fit(A, P3, fsel, xc, yc, fit)
            gs, a0, tx, ty = p["gains"], p["offset"], p["tilt_x_per_um"], p["tilt_y_per_um"]
            plane = a0 + tx * xc + ty * yc
            gp = np.tensordot(np.asarray(gs), P3, 1)
            e = (A - gp - plane)[ssel]
            a_df = C._plane_resid(A, ssel, xc, yc); p_df = C._plane_resid(gp, ssel, xc, yc)
            d = {"fit": fn, "score": sn, "gain": p["gain"], "gains": gs, "n_fit": int(fsel.sum()), "n_score": int(ssel.sum()),
                 "r": C._corr((A - plane)[ssel], gp[ssel]), "rmse_nm": C._rms(e) * 1e3,
                 "r_datum_free": C._corr(a_df, p_df), "rmse_nm_datum_free": C._rms(a_df - p_df) * 1e3, "band": {}}
            bPs = [bands_of(q, f"score{fi}", ssel) for q in P3] if band_support == "score" else bP_all[k]
            for b in names:
                pb = tx * bX[b] + ty * bY[b] + (a0 if b.startswith(">") else 0.0)
                gpb = sum(g * bp[b] for g, bp in zip(gs, bPs))
                ok = ssel & np.isfinite(bA[b]) & np.isfinite(gpb)
                Ab = (bA[b] - pb)[ok]; Pb = gpb[ok]
                d["band"][b] = {"r": C._corr(Ab, Pb), "rmse_nm": C._rms(Ab - Pb) * 1e3, "afm_rms_nm": C._rms(Ab - Ab.mean()) * 1e3}
            if k in SDc:
                sd = np.abs(p["gain"]) * SDc[k]
                s = np.sqrt(sd ** 2 + S ** 2)[ssel]
                ok = np.isfinite(s) & (s > 0)
                z_df = np.abs((a_df - p_df)[ok]) / s[ok]
                ee = e[ok] - e[ok].mean()
                z_old = np.abs(ee) / s[ok]
                d["coverage"] = {"cov68_df": float(np.mean(z_df < Z_68)), "cov95_df": float(np.mean(z_df < Z_95)),
                                 "cov68_strict": float(np.mean(z_old < Z_68)), "cov95_strict": float(np.mean(z_old < Z_95)),
                                 "rms_z_df": float(np.sqrt(np.mean(z_df ** 2))), "median_sd_nm": float(np.median(s[ok]) * 1e3)}
            if keep_residuals:
                full_e = np.full(U.shape, np.nan)
                ok = ssel & np.isfinite(bA[PRIMARY_BAND])
                gpb = sum(g * bp[PRIMARY_BAND] for g, bp in zip(gs, bPs))
                pb = tx * bX[PRIMARY_BAND] + ty * bY[PRIMARY_BAND]
                full_e[ok] = (bA[PRIMARY_BAND] - pb - gpb)[ok]
                dfe = np.full(U.shape, np.nan); dfe[ssel] = a_df - p_df
                resid[k].append({"band_resid": full_e, "df_resid": dfe, "ssel": ssel, "slice": sl})
            res[k].append(d)
    out = {"sample": sample, "field": field, "band_support": band_support, "fit": fit, "n_union_px": int(union.sum()),
           "pixel_um": px, "methods": {}}
    for k, folds_k in res.items():
        out["methods"][k] = {"folds": folds_k, "mean": _mean_folds(folds_k)}
    if keep_residuals:
        out["_residuals"] = resid
    return out


def _mean_folds(fl):
    keys = ("r", "rmse_nm", "r_datum_free", "rmse_nm_datum_free", "gain")
    m = {k: float(np.nanmean([f[k] for f in fl])) for k in keys}
    g = np.array([f["gain"] for f in fl])
    m["gain_spread_rel"] = float(np.ptp(g) / 2 / abs(g.mean())) if g.size > 1 and g.mean() != 0 else float("nan")
    m["gains_by_fold"] = g.tolist()
    m["band"] = {b: {q: float(np.nanmean([f["band"][b][q] for f in fl])) for q in ("r", "rmse_nm", "afm_rms_nm")}
                 for b in fl[0]["band"]}
    if all("coverage" in f for f in fl):
        m["coverage"] = {q: float(np.nanmean([f["coverage"][q] for f in fl])) for q in fl[0]["coverage"]}
    return m


def compact(mean: dict) -> dict:
    """The protocol's metric set from a fold mean (what goes into the ledger)."""
    d = {"rmse_0.5-8": mean["band"][PRIMARY_BAND]["rmse_nm"], "r_0.5-8": mean["band"][PRIMARY_BAND]["r"],
         "r_0.5-2": mean["band"]["0.5-2"]["r"], "r_2-8": mean["band"]["2-8"]["r"],
         "rmse_0.5-2": mean["band"]["0.5-2"]["rmse_nm"], "rmse_2-8": mean["band"]["2-8"]["rmse_nm"],
         "r_>8": mean["band"][">8"]["r"], "rmse_df": mean["rmse_nm_datum_free"], "r_df": mean["r_datum_free"],
         "rmse_strict": mean["rmse_nm"], "gain": mean["gain"], "gain_spread_rel": mean["gain_spread_rel"],
         "gains_by_fold": mean["gains_by_fold"], "afm_rms_0.5-8": mean["band"][PRIMARY_BAND]["afm_rms_nm"]}
    if "coverage" in mean:
        d.update({k: v for k, v in mean["coverage"].items()})
    return d


def evaluate(preds: dict, region: str = "select", *, sds: dict | None = None, reference: str = "classical",
             fields=FIELDS, extra_preds_fn=None) -> dict:
    """Score `preds` = {field_key: {method: map}} on a region of every field, with and without the
    dominant feature. The reference method (classical) must be among each field's preds.
    Returns {"fields": {fkey: {"all": {method: compact}, "nodom": {...}}}, "summary": {method: {...}}}."""
    if region == "report":
        if not report_unlocked():
            raise PermissionError("REPORT is sealed until FINAL")
        _log_opening(f"evaluate report {sorted(next(iter(preds.values())).keys())}")
    out = {"region": region, "fields": {}, "summary": {}}
    for s, f in fields:
        k = fkey(s, f)
        if k not in preds:
            continue
        dom = C.dominant_feature_mask(s, f)
        fd = {}
        for variant, exc in (("all", None), ("nodom", dom)):
            sc = score_region(preds[k], s, f, region_folds(region), sds=(sds or {}).get(k), exclude=exc)
            fd[variant] = {m: compact(v["mean"]) for m, v in sc["methods"].items()}
            fd[variant]["_n_union_px"] = sc["n_union_px"]
        out["fields"][k] = fd
    methods = [m for m in next(iter(out["fields"].values()))["all"] if not m.startswith("_")]
    for m in methods:
        sm = {}
        for variant in ("all", "nodom"):
            ratios = []
            for k, fd in out["fields"].items():
                if m in fd[variant] and reference in fd[variant]:
                    ratios.append(fd[variant][m]["rmse_0.5-8"] / fd[variant][reference]["rmse_0.5-8"])
            sm[f"geo_ratio_{variant}"] = float(np.exp(np.mean(np.log(ratios)))) if len(ratios) == len(out["fields"]) else float("nan")
            sm[f"ratios_{variant}"] = ratios
        out["summary"][m] = sm
    return out


# ----------------------------------------------------------------------------- bootstrap (FINAL)

def block_ids(shape, px, block_um=BOOT_BLOCK_UM):
    bs = max(int(round(block_um / px)), 4)
    ny, nx = shape
    return (np.arange(ny)[:, None] // bs) * (nx // bs + 1) + (np.arange(nx)[None, :] // bs)


def block_sums(e2: np.ndarray, sel: np.ndarray, blk: np.ndarray):
    b = blk[sel]
    nb = blk.max() + 1
    return np.bincount(b, e2[sel], nb), np.bincount(b, np.ones(sel.sum()), nb)


# ----------------------------------------------------------------------------- data helpers

@lru_cache(maxsize=3)
def classical(sample: str, field: str):
    """Classical reference: fimi.bsd.reconstruct defaults (weighted Poisson, data-fitted geometry,
    no leak correction, as LEAK_CORRECTION_RULE): the 'BSD Poisson (default)' row of task2."""
    from fimi.bsd import reconstruct
    return reconstruct(sample, field)


def baseline_preds(sample: str, field: str) -> dict:
    r = classical(sample, field)
    d = {"classical": r.height}
    if r.vendor_height is not None:
        d["vendor"] = np.asarray(r.vendor_height, float)
    return d


# ----------------------------------------------------------------------------- CLI

def _validate():
    """Reproduce calibrate.score_heights (no registration draws) and the documented whole-overlap
    classical numbers with score_region (harness folds, band_support='mask'). Classical only."""
    doc = {"brass/main": {"0.5-2": (0.69, 2.0), "2-8": (0.91, 3.3), "df": (0.77, 7.0), "strict": (0.57, 15.9)},
           "polymer/fine": {"0.5-2": (0.81, 3.4), "2-8": (0.87, 2.7), "df": (0.73, 6.6), "strict": (0.63, 12.4)},
           "polymer/broad": {"0.5-2": (0.67, 3.7), "2-8": (0.79, 9.3), "df": (0.79, 23.8), "strict": (0.92, 43.6)}}
    rep = {}
    for s, f in FIELDS:
        k = fkey(s, f)
        h = classical(s, f).height
        ref = C.score_heights({"classical": h}, s, f, n_registration_draws=0)["methods"]["classical"]["holdout"]
        afm, _, valid = C.afm_on_grid(s, f)
        m0 = valid & np.isfinite(h)
        folds = [(a, b, fn, sn) for fn, a, sn, b in C._folds(m0)]
        mine = score_region({"classical": h}, s, f, folds, band_support="mask")["methods"]["classical"]["mean"]
        # the same harness folds, bands over the scored half only (the protocol's band support)
        mine_sc = score_region({"classical": h}, s, f, folds, band_support="score")["methods"]["classical"]["mean"]
        diffs = {"r": mine["r"] - ref["r"], "rmse_nm": mine["rmse_nm"] - ref["rmse_nm"],
                 "rmse_nm_datum_free": mine["rmse_nm_datum_free"] - ref["rmse_nm_datum_free"]}
        for b in C.band_names():
            diffs[f"band {b} r"] = mine["band"][b]["r"] - ref["band"][b]["r"]
            diffs[f"band {b} rmse"] = mine["band"][b]["rmse_nm"] - ref["band"][b]["rmse_nm"]
        maxdiff = float(max(abs(v) for v in diffs.values()))
        rep[k] = {"max_abs_diff_vs_score_heights": maxdiff, "diffs": diffs,
                  "score_heights": {"0.5-2": [ref["band"]["0.5-2"]["r"], ref["band"]["0.5-2"]["rmse_nm"]],
                                    "2-8": [ref["band"]["2-8"]["r"], ref["band"]["2-8"]["rmse_nm"]],
                                    "df": [ref["r_datum_free"], ref["rmse_nm_datum_free"]], "strict": [ref["r"], ref["rmse_nm"]]},
                  "score_region_mask": {"0.5-2": [mine["band"]["0.5-2"]["r"], mine["band"]["0.5-2"]["rmse_nm"]],
                                        "2-8": [mine["band"]["2-8"]["r"], mine["band"]["2-8"]["rmse_nm"]],
                                        "0.5-8": [mine["band"]["0.5-8"]["r"], mine["band"]["0.5-8"]["rmse_nm"]],
                                        "df": [mine["r_datum_free"], mine["rmse_nm_datum_free"]], "strict": [mine["r"], mine["rmse_nm"]]},
                  "score_region_score_support": {"0.5-2": [mine_sc["band"]["0.5-2"]["r"], mine_sc["band"]["0.5-2"]["rmse_nm"]],
                                                 "2-8": [mine_sc["band"]["2-8"]["r"], mine_sc["band"]["2-8"]["rmse_nm"]],
                                                 "0.5-8": [mine_sc["band"]["0.5-8"]["r"], mine_sc["band"]["0.5-8"]["rmse_nm"]]},
                  "documented": doc[k]}
        print(f"[validate] {k}: max |diff| vs score_heights = {maxdiff:.2e}; "
              f"0.5-2 {mine['band']['0.5-2']['r']:.3f}/{mine['band']['0.5-2']['rmse_nm']:.2f} (doc {doc[k]['0.5-2']}), "
              f"2-8 {mine['band']['2-8']['r']:.3f}/{mine['band']['2-8']['rmse_nm']:.2f} (doc {doc[k]['2-8']}), "
              f"df {mine['r_datum_free']:.3f}/{mine['rmse_nm_datum_free']:.2f} (doc {doc[k]['df']}); "
              f"bands over scored half only: 0.5-2 rmse {mine_sc['band']['0.5-2']['rmse_nm']:.2f}, 2-8 {mine_sc['band']['2-8']['rmse_nm']:.2f}",
              flush=True)
    return rep


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", action="store_true", help="reproduce score_heights / documented classical numbers")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    info = {"written": _dt.datetime.now().isoformat(timespec="seconds"), "guard_um": GUARD_UM,
            "select": SELECT_QUADRANTS, "report": REPORT_QUADRANTS, "select_folds": SELECT_FOLDS, "report_folds": REPORT_FOLDS,
            "primary": f"held-out RMSE (nm) in the {PRIMARY_BAND} um band after the gain+plane fit; geo-mean ratio to classical",
            "boot_block_um": BOOT_BLOCK_UM, "fields": {}}
    for s, f in FIELDS:
        info["fields"][fkey(s, f)] = region_info(s, f)
        ri = info["fields"][fkey(s, f)]
        print(f"[regions] {s}/{f}: cut row {ri['cut_row']:.0f} col {ri['cut_col']:.0f}, guard {ri['guard_px']:.1f} px, "
              f"quadrant px {ri['quadrant_px']}, sizes um {ri['quadrant_size_um']}; dominant feature "
              f"{ri['dominant_feature']}: {ri['dominant_feature_fraction_by_quadrant']}", flush=True)
    if a.validate:
        info["validation"] = _validate()
    (OUT / "protocol.json").write_text(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)


def ledger_select(ev: dict, method: str, reference: str = "classical") -> dict:
    """The SELECT block of a ledger row for one method of an `evaluate` result."""
    out = {"region": ev["region"], "summary": ev["summary"].get(method, {}), "fields": {}, "reference": {}}
    for k, fd in ev["fields"].items():
        if method not in fd["all"]:
            continue
        d = dict(fd["all"][method]); d["nodom"] = fd["nodom"][method]
        out["fields"][k] = d
        out["reference"][k] = {"rmse_0.5-8": fd["all"][reference]["rmse_0.5-8"], "nodom_rmse_0.5-8": fd["nodom"][reference]["rmse_0.5-8"],
                               "rmse_df": fd["all"][reference]["rmse_df"]}
    return out
