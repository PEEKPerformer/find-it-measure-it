"""Per-fold evaluation for methods that are themselves fitted to AFM (fusion weights, gauge
coefficients, interval scaling, fine-tuning), keeping every score out-of-sample.

For each field, each variant (with / without the dominant feature) and each fold (fit quadrant ->
scored quadrant) of the region, `evaluate` calls the method's builder with a context `Ctx` that
exposes the AFM ONLY on the fit quadrant (`ctx.afm_fit`, NaN elsewhere). The builder returns the
prediction map for that fold (plus optionally a height sd and the nuisance model to use). The fold
is then scored with protocol.score_region on the scored quadrant: the method's own parameters and
the gain + plane both come from the fit quadrant only. Leave-one-field-out builders get AFM of the
OTHER fields' SELECT region through `select_afm` (never REPORT).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol as P  # noqa: E402
from fimi import calibrate as C  # noqa: E402


@dataclass
class Ctx:
    sample: str
    field: str
    fit_name: str
    score_name: str
    fit_mask: np.ndarray          # fit quadrant & AFM-valid & ~exclude
    exclude: np.ndarray | None
    afm_fit: np.ndarray           # AFM height (um) on the fit mask, NaN elsewhere
    afm_sig_fit: np.ndarray
    pixel_um: float
    variant: str

    @property
    def key(self):
        return P.fkey(self.sample, self.field)

    def nuisance(self, pred, fit="gain+plane"):
        """Gain + plane fitted on the fit quadrant (in-sample there): returns (params, fitted map)."""
        m = self.fit_mask & np.all([np.isfinite(p) for p in (pred if isinstance(pred, (list, tuple)) else [pred])], 0)
        ny, nx = m.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        rr, cc = np.nonzero(m)
        xc = (xx - cc.mean()) * self.pixel_um; yc = (yy - rr.mean()) * self.pixel_um
        P3 = np.stack(pred) if isinstance(pred, (list, tuple)) else np.asarray(pred)[None]
        p = C._nuisance_fit(np.where(m, self.afm_fit, 0.0), np.nan_to_num(P3), m, xc, yc, fit)
        full = np.tensordot(np.asarray(p["gains"]), np.nan_to_num(P3), 1) + p["offset"] + p["tilt_x_per_um"] * xc + p["tilt_y_per_um"] * yc
        return p, full, m, (xc, yc)

    def fit_residual_df(self, pred, sd=None):
        """Datum-free residual on the fit quadrant after the in-sample gain + plane fit, and the
        z-scores if an sd is given (sd in the prediction's units, AFM sigma in quadrature)."""
        p, full, m, (xc, yc) = self.nuisance(pred)
        g = np.tensordot(np.asarray(p["gains"]), np.nan_to_num(np.stack(pred) if isinstance(pred, (list, tuple)) else np.asarray(pred)[None]), 1)
        a_df = C._plane_resid(np.where(m, self.afm_fit, 0.0), m, xc, yc)
        p_df = C._plane_resid(g, m, xc, yc)
        e = a_df - p_df
        out = {"resid": e, "mask": m, "gain": p["gain"]}
        if sd is not None:
            s = np.sqrt((abs(p["gain"]) * sd[m]) ** 2 + np.nan_to_num(self.afm_sig_fit[m]) ** 2)
            out["z"] = e / np.maximum(s, 1e-12)
        return out


@lru_cache(maxsize=6)
def _afm(sample, field):
    return C.afm_on_grid(sample, field)


def select_afm(sample, field, exclude=None):
    """AFM height / sigma on the SELECT region of a field (NaN elsewhere), for leave-one-field-out fits."""
    afm, sig, valid = _afm(sample, field)
    m = P.region_mask(sample, field, "select") & valid
    if exclude is not None:
        m &= ~exclude
    return np.where(m, afm, np.nan), np.where(m, sig, np.nan), m


def _block_sums(r: dict, full_shape, px, block_um=P.BOOT_BLOCK_UM) -> dict:
    """One fold's primary-band residual map -> {block id on the full grid: [sum e^2 (nm^2), count]}."""
    blk = P.block_ids(full_shape, px, block_um)[r["slice"]]
    e = r["band_resid"] * 1e3
    ok = np.isfinite(e) & r["ssel"]
    ids = blk[ok]
    s = np.bincount(ids, e[ok] ** 2)
    c = np.bincount(ids)
    nz = np.nonzero(c)[0]
    return {int(i): [float(s[i]), int(c[i])] for i in nz}


def evaluate(builders: dict, region: str = "select", fields=P.FIELDS, include_baselines=True, extra_fixed: dict | None = None,
             keep_blocks: bool = False, extra_sds: dict | None = None, on_error: str = "raise"):
    """builders: {method: fn(ctx) -> pred | (pred, sd) | {"pred", "sd", "fit"}} (None = skip).
    extra_fixed: {fkey: {method: map}} fold-independent maps scored alongside (e.g. the network as is).
    Returns the same structure as protocol.evaluate (fields -> all/nodom -> method -> compact), plus
    "folds" with the raw fold results."""
    if region == "report":
        if not P.report_unlocked():
            raise PermissionError("REPORT is sealed until FINAL")
        P._log_opening(f"perfold.evaluate report {sorted(builders)}")
    out = {"region": region, "fields": {}, "summary": {}, "folds": {}, "blocks": {}}
    for s, f in fields:
        k = P.fkey(s, f)
        afm, asig, valid = _afm(s, f)
        dom = C.dominant_feature_mask(s, f)
        px = C.pixel_um(s, f)
        base = P.baseline_preds(s, f) if include_baselines else {}
        fixed = dict(base)
        fixed.update((extra_fixed or {}).get(k, {}))
        out["fields"][k] = {}
        out["folds"][k] = {}
        out["blocks"][k] = {}
        fixed_sds = dict((extra_sds or {}).get(k, {}))
        for variant, exc in (("all", None), ("nodom", dom)):
          try:                                        # on_error="record" (FINAL): keep the other fields / variants
            folds = {}
            blocks = {}
            for a, b in P.region_folds(region):
                fm = P.quadrant(s, f, a)
                fitm = fm & valid & (~exc if exc is not None else True)
                ctx = Ctx(s, f, a, b, fitm, exc, np.where(fitm, afm, np.nan), np.where(fitm, asig, np.nan), px, variant)
                by_fit = {"gain+plane": (dict(fixed), dict(fixed_sds))}
                for m, fn in builders.items():
                    r = fn(ctx)
                    if r is None:
                        continue
                    if isinstance(r, dict):
                        pred, sd, fit = r["pred"], r.get("sd"), r.get("fit", "gain+plane")
                    elif isinstance(r, tuple):
                        pred, sd, fit = r[0], r[1], "gain+plane"
                    else:
                        pred, sd, fit = r, None, "gain+plane"
                    preds, sds = by_fit.setdefault(fit, ({"classical": base["classical"]} if base else {}, {}))
                    preds[m] = pred
                    if sd is not None:
                        sds[m] = sd
                for fit, (preds, sds) in by_fit.items():
                    sc = P.score_region(preds, s, f, [(a, b)], sds=sds, exclude=exc, fit=fit, keep_residuals=keep_blocks)
                    for m, v in sc["methods"].items():
                        if fit != "gain+plane" and m == "classical":
                            continue
                        folds.setdefault(m, []).extend(v["folds"])
                        if keep_blocks:
                            blocks.setdefault(m, []).append(_block_sums(sc["_residuals"][m][0], afm.shape, px))
                    sc.pop("_residuals", None)
            out["fields"][k][variant] = {m: P.compact(P._mean_folds(fl)) for m, fl in folds.items()}
            out["folds"][k][variant] = folds
            if keep_blocks:
                out["blocks"][k][variant] = blocks
          except Exception:  # noqa: BLE001
            if on_error != "record":
                raise
            import traceback
            out.setdefault("errors", {}).setdefault(k, {})[variant] = traceback.format_exc()[-2000:]
            print(f"[perfold] {k} {variant} FAILED (recorded):\n{out['errors'][k][variant]}", file=sys.stderr, flush=True)
    methods = list(dict.fromkeys(m for fd in out["fields"].values() for m in fd.get("all", {})))
    for m in methods:
        sm = {}
        for variant in ("all", "nodom"):
            ratios = [fd[variant][m]["rmse_0.5-8"] / fd[variant]["classical"]["rmse_0.5-8"]
                      for fd in out["fields"].values() if m in fd.get(variant, {}) and "classical" in fd.get(variant, {})]
            sm[f"geo_ratio_{variant}"] = float(np.exp(np.mean(np.log(ratios)))) if len(ratios) == len(out["fields"]) else float("nan")
            sm[f"ratios_{variant}"] = ratios
        out["summary"][m] = sm
    return out


# ----------------------------------------------------------------------------- band helpers (no AFM)

BAND_SET = ((0.0, 0.5), (0.5, 2.0), (2.0, 8.0), (8.0, None))       # (lo, hi) um; 0 = no low cut; None = no high cut


def band_label(lo, hi):
    return f"<{hi:g}" if lo == 0 else (f">{lo:g}" if hi is None else f"{lo:g}-{hi:g}")


def split_bands(a: np.ndarray, support: np.ndarray, px: float, band_set=BAND_SET) -> dict:
    """Complete band decomposition (bands sum to `a` on the support): normalized convolution."""
    edges = sorted({e for b in band_set for e in b if e not in (0.0, None)})
    a0 = np.where(support, a, 0.0)
    lows = {0.0: a0}
    for e in edges:
        lows[e] = C.lowpass(a0, support, C.SIGMA_PER_WAVELENGTH * e / px)
    out = {}
    for lo, hi in band_set:
        if hi is None:
            out[band_label(lo, hi)] = lows[lo]
        else:
            out[band_label(lo, hi)] = lows[lo] - lows[hi]
    return out
