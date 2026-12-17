"""Metrics shared by synthetic and real evaluation: plane-removed height error, error and
correlation per spatial-frequency band, calibration of predicted uncertainties."""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy import ndimage as ndi

from fimi import bsd

BANDS_UM = (1e9, 8.0, 2.0, 0.5, 0.1)          # descending edges: >8, 2-8, 0.5-2, 0.1-0.5 um
BAND_NAMES = (">8", "2-8", "0.5-2", "0.1-0.5")


def remove_plane(a, mask):
    return bsd.remove_plane(np.where(mask, a, np.nan), mask)


def _bandpass(a, mask, pixel_um, edges=BANDS_UM):
    """Band-passed copies of `a` (masked pixels set to 0 after median removal, Tukey taper)."""
    a = np.where(mask, a - np.median(a[mask]), 0.0)
    A = sfft.fft2(a * bsd._taper(a.shape))
    return [np.real(sfft.ifft2(np.where(b, A, 0))) for b in bsd.radial_bands(a.shape, pixel_um, edges)]


def band_errors(pred, truth, mask, pixel_um, edges=BANDS_UM) -> list[dict]:
    """Per band: rms of (pred - truth), rms of truth, and their correlation, over `mask`."""
    bp = _bandpass(pred, mask, pixel_um, edges); bt = _bandpass(truth, mask, pixel_um, edges)
    out = []
    for name, p_, t_ in zip(BAND_NAMES, bp, bt):
        e = (p_ - t_)[mask]; tt = t_[mask]; pp = p_[mask]
        c = float(np.corrcoef(pp, tt)[0, 1]) if pp.std() > 0 and tt.std() > 0 else float("nan")
        out.append({"band_um": name, "rms_err": float(np.sqrt(np.mean(e ** 2))), "rms_truth": float(np.sqrt(np.mean(tt ** 2))),
                    "rms_pred": float(np.sqrt(np.mean(pp ** 2))), "corr": c})
    return out


def coverage(err, sigma, mask=None) -> dict:
    """Fraction of |err| within 1 and 1.96 sigma (ideal 0.683, 0.950) and the rms of err/sigma."""
    m = np.isfinite(err) & np.isfinite(sigma) & (sigma > 0)
    if mask is not None:
        m &= mask
    z = err[m] / sigma[m]
    return {"cov68": float(np.mean(np.abs(z) < 1.0)), "cov95": float(np.mean(np.abs(z) < 1.96)),
            "z_rms": float(np.sqrt(np.mean(z ** 2))), "n": int(m.sum())}


def reliability(err, sigma, mask=None, nbins: int = 10) -> dict:
    """Bins of predicted sigma (quantiles): mean predicted sigma vs observed rms error."""
    m = np.isfinite(err) & np.isfinite(sigma)
    if mask is not None:
        m &= mask
    e, s = err[m], sigma[m]
    edges = np.quantile(s, np.linspace(0, 1, nbins + 1))
    idx = np.clip(np.digitize(s, edges[1:-1]), 0, nbins - 1)
    pred = [float(np.sqrt(np.mean(s[idx == b] ** 2))) for b in range(nbins)]
    obs = [float(np.sqrt(np.mean(e[idx == b] ** 2))) for b in range(nbins)]
    return {"sigma_pred": pred, "rmse_obs": obs}


def masks_for(sample: dict, i: int, dilate_px: int = 3) -> dict:
    """Evaluation masks for scene i of a saved set: near pits, shadowed, composition edges
    (eta gradient without relief features), everything else."""
    tc = sample["type_codes"]
    ft = sample["feature_type"][i]
    valid = sample["valid"][i] > 0
    pit = ndi.binary_dilation(ft == tc["pit"], iterations=dilate_px)
    shadow = ndi.binary_dilation(sample["shadow"][i].astype(np.float32) < 0.98, iterations=dilate_px)
    eta = sample["eta"][i].astype(np.float64)
    ge = ndi.gaussian_gradient_magnitude(eta, 1.0)
    comp_edge = ndi.binary_dilation(ge > 0.01, iterations=dilate_px)
    cause = sample["cause"][i]
    comp_only_edge = comp_edge & ~ndi.binary_dilation((cause & 1) > 0, iterations=dilate_px)
    return {"all": valid, "pit": pit & valid, "shadow": shadow & valid, "comp_edge": comp_edge & valid,
            "comp_only_edge": comp_only_edge & valid}


def holdout_score(pred, ref, mask, pixel_um, fit: str = "gain+plane", edges=BANDS_UM) -> dict:
    """Fit ref ~ g * pred + plane on one spatial half of `mask` (split at the median column of
    the masked pixels) and score the residual on the other half, both directions. Returns the
    mean over the two directions of: rmse (ref units), band rms of the residual, band correlation
    of calibrated pred vs ref (plane removed), and the fitted gains."""
    H, W = pred.shape
    yy, xx = np.mgrid[0:H, 0:W]
    m = mask & np.isfinite(pred) & np.isfinite(ref)
    c = np.median(xx[m])
    halves = (m & (xx < c), m & (xx >= c))
    res = []
    for fa, sb in ((halves[0], halves[1]), (halves[1], halves[0])):
        cols = [pred, np.ones_like(pred), xx / W, yy / H] if fit == "gain+plane" else [np.ones_like(pred), xx / W, yy / H]
        X = np.stack([cc[fa] for cc in cols], 1)
        coef, *_ = np.linalg.lstsq(X, ref[fa], rcond=None)
        full = sum(k * cc for k, cc in zip(coef, cols))
        plane = full - (coef[0] * pred if fit == "gain+plane" else 0)
        resid = np.where(m, ref - full, 0.0)
        calp = np.where(m, full - plane, 0.0); refp = np.where(m, ref - plane, 0.0)
        bands = band_errors(calp, refp, sb, pixel_um, edges)
        res.append({"gain": float(coef[0]) if fit == "gain+plane" else None, "rmse": float(np.sqrt(np.mean(resid[sb] ** 2))),
                    "bands": bands, "n_fit": int(fa.sum()), "n_score": int(sb.sum())})
    out = {"rmse": float(np.mean([r["rmse"] for r in res])), "gains": [r["gain"] for r in res],
           "n_score": [r["n_score"] for r in res], "bands": []}
    for j, name in enumerate(BAND_NAMES):
        out["bands"].append({"band_um": name, "rms_err": float(np.mean([r["bands"][j]["rms_err"] for r in res])),
                             "rms_ref": float(np.mean([r["bands"][j]["rms_truth"] for r in res])),
                             "corr": _nanmean([r["bands"][j]["corr"] for r in res])})
    return out


def _nanmean(v):
    v = np.asarray(v, float)
    return float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else float("nan")
