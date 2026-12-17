"""Task 2: surface height from the four BSD quadrants, calibrated and scored against AFM.

Public API (stable; other modules and agents call these names)
--------------------------------------------------------------
    grid_channel(sample, field)                    -> fimi.io.Channel of the BSD raster (the grid)
    afm_on_grid(sample, field, which="afm")        -> (height_um, sigma_um, valid) on that grid
    score_height(pred, sample, field, ...)         -> dict of hold-out scores (any height-like map)
    score_heights({name: pred}, sample, field, ...) same, several maps on identical draws/folds
    calibration_gain(sample, field, leak)          -> AFM-on-BSD gain in the 0.5-8 um band (forward, reverse, r)
    calibrated_bsd_height(sample, field, ...)      -> CalibratedHeight over the whole BSD field
    fuse_sparse_afm(bsd_height, afm_height, measured, pixel_um, ...) -> dict (fused height)
    fusion_curve(sample, field, ...)               -> dict (error vs AFM time, per line placement)
    fusion_lookup(sample, field, target_rms_nm=)   -> precomputed curve + lines/time needed (for the planner)

Grid and units
--------------
Every map lives on the field's **BSD raster** (`grid_channel`, the `bsd_nw` channel; row 0 = first
scan line; x = column to the right, y = row downward). For brass the SE raster coincides with it to
0.05 um; for polymer fine the SE 7.5 kV frame is a separate acquisition 0.45 um away, so move SE
(or anything else) onto the grid with `fimi.registration.registered(src, grid_channel(...), sample)`.
Heights are in micrometers. Bands are named by wavelength in um.

Fields with BSD quadrants and AFM: ("brass", "main"), ("polymer", "fine"), ("polymer", "broad").
`which` selects the AFM reference: "afm" (default best reference: the contact scan for brass, the
FIRE topography for polymer fine, the FIRE topography for polymer broad), "fire" (polymer fine,
same as "afm") or "contact" (polymer fine contact-mode scan; worse registration and load-dependent
domain heights, see docs/findings/afm.md section 7).

AFM placement
-------------
`fimi.afm.ground_truth` returns the leveled mean of the aligned trace and retrace at the *mid*
position between the two passes (each pass shifted by half the fast-axis offset dx). The measured
registration (`outputs/registration/transforms.json`) was fitted on the trace pass, so the mean is
shifted back by dx/2 into the trace frame first (90 nm for brass, 180 nm for polymer contact) and
then resampled with `fimi.registration.registered(..., local=True)`.

Scoring (score_height)
----------------------
Nuisance model, identical for every method: AFM ~ gain * pred + a + b x + c y ("gain+plane";
"plane" fixes gain = 1 for predictions that are already in um). The nuisance parameters are fitted
on one half of the AFM overlap and applied to the other half (4 folds: left->right, right->left,
top->bottom, bottom->top); nothing is fitted on the scored half. Reported per fold and averaged:
Pearson r between (AFM - plane) and gain * pred, RMSE of AFM - (gain * pred + plane), and the same
per wavelength band. "Strict" scores extrapolate offset and tilt from the fit half; the
"datum-free" variants (r_datum_free, rmse_nm_datum_free) keep the fitted gain but remove a best
plane from AFM and prediction on the scored half, because offset and tilt are leveling conventions
of the AFM reference, not properties of the surface. A list of maps as `pred` fits one gain each. Bands use Gaussian low-pass filters with half power at the band edge,
evaluated by normalized convolution over the AFM mask (so holes and the footprint edge are handled):
    "0.1-0.5" = L(0.1) - L(0.5), "0.5-2" = L(0.5) - L(2), "2-8" = L(2) - L(8), ">8" = L(8).
The AFM's own ceiling uses the trace - retrace difference d (outputs/afm/tr_*_diff_um.npy)
placed on the same grid: the error of the two-pass mean is d / 2, so the best achievable RMSE in a
band is rms(B(d)) / 2 and the best achievable r is sqrt(1 - var(B(d)/2) / var(B(AFM))). This is a
floor: errors common to both passes (creep, z scale, tip shape) are not in d.
Registration uncertainty: the AFM map is re-warped with random displacement fields drawn from the
measured registration (global shift with the frame's 1-sigma, plus a smooth local field with the
residual tile-shift rms and correlation length), and everything is re-scored; the spread across
draws is reported.

Error model (calibrated_bsd_height.sigma_um)
--------------------------------------------
Height errors from integrating slopes are spatially correlated, so a per-pixel sigma of the absolute
height is not meaningful. We model the error of the height *relative to its surroundings*: the
calibrated height high-passed at a cut-off wavelength lambda_c (relief at wavelengths shorter than
lambda_c, i.e. height minus a Gaussian-weighted local mean of sigma 0.19 lambda_c). For each
lambda_c in (0.5, 2, 8) um, log sigma^2 is linear in BSD-only features (local curl, integrability
residual, validity flags, slope magnitude, distance to composition edges, composition contrast and
its gradient, local relief amplitude), fitted by Gaussian likelihood on AFM residuals. The relative
gain uncertainty (incl. the AFM z-scale systematic, which the AFM residuals cannot see) is added in
quadrature times the local relief. For height differences over a lateral baseline, see
`CalibratedHeight.baseline_sigma_nm` (structure function of the held-out residual).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field as dc_field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy import fft as sfft
from scipy import ndimage as ndi
from scipy import optimize, sparse
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "task2"
AFM_OUT = ROOT / "outputs" / "afm"

FIELDS = (("brass", "main"), ("polymer", "fine"), ("polymer", "broad"))
BAND_EDGES_UM = (0.1, 0.5, 2.0, 8.0)
SIGMA_PER_WAVELENGTH = float(np.sqrt(np.log(2) / 2) / np.pi)   # Gaussian sigma with half power at 1/lambda: 0.1874
ERROR_MODEL_CUTOFFS_UM = (0.5, 2.0, 8.0)

# AFM sources: (channel key carrying the registration frame, ground_truth source, trace-retrace map stem)
_AFM = {
    ("brass", "main", "afm"): ("main/afm_trace_raw", None, "brass_main"),
    ("polymer", "fine", "afm"): ("fine/fire_topography_trace", "fire", "polymer_fine_fire"),
    ("polymer", "fine", "fire"): ("fine/fire_topography_trace", "fire", "polymer_fine_fire"),
    ("polymer", "fine", "contact"): ("fine/afm_topography_trace", "afm", "polymer_fine_contact"),
    ("polymer", "broad", "afm"): ("broad/afm_topography_trace", None, "polymer_broad"),
    ("polymer", "broad", "fire"): ("broad/afm_topography_trace", None, "polymer_broad"),
}
# AFM frames that the registration agent matched directly against the BSD composition image (placed
# in the SE frame): their sigma already is the AFM-to-BSD sigma, the BSD frame's sigma must not be added.
_MATCHED_AGAINST_BSD = {("polymer", "fine")}


def _key(sample, field, which):
    k = (sample, field, which)
    if k not in _AFM:
        raise KeyError(f"no AFM reference {k}; options: {sorted(_AFM)}")
    return k


# ----------------------------------------------------------------------------- data access (cached)

@lru_cache(maxsize=3)
def _sample(name: str):
    from fimi.io import load_sample
    return load_sample(name)


@lru_cache(maxsize=1)
def _transforms():
    from fimi.registration import load_transforms
    return load_transforms()


def grid_channel(sample: str, field: str):
    """The BSD raster of a field (`bsd_nw` channel): every map in this module lives on its grid."""
    from fimi.bsd import FIELDS as BF
    if (sample, field) not in BF:
        raise KeyError(f"no BSD quadrants for {sample}/{field}")
    return _sample(sample)[f"{field}/bsd_nw"]


def pixel_um(sample: str, field: str) -> float:
    return float(abs(grid_channel(sample, field).pixel_size[0]))


@lru_cache(maxsize=4)
def _ground_truth(sample: str, field: str, source):
    from fimi.afm import ground_truth
    return ground_truth(sample, field, source=source)


def _to_grid(sample, field, which, arr, order=1, local=True, prealigned=True):
    """Resample an array on the AFM ground-truth grid (mid position of the two passes) onto the
    BSD grid through the measured registration of the trace frame."""
    from fimi.afm import shift_image
    from fimi.registration import registered
    key, src, _ = _AFM[_key(sample, field, which)]
    gt = _ground_truth(sample, field, src)
    a = np.asarray(arr, float)
    if prealigned:      # mid position -> trace position (order 0 keeps label values intact)
        a = shift_image(a, 0.0, -gt.info["dx_px"] / 2, order=0 if order == 0 else 1)
    s = _sample(sample)
    return registered(s[key], grid_channel(sample, field), s, data=a, order=order, local=local, transforms=_transforms())


def afm_array_to_grid(arr: np.ndarray, sample: str, field: str, which: str = "afm", *, order: int = 1,
                      local: bool = True) -> np.ndarray:
    """Resample any array that lives on the AFM ground-truth grid (e.g. outputs/afm segmentation
    labels; use order=0 for labels) onto the BSD grid, exactly as afm_on_grid places the height."""
    return _to_grid(sample, field, which, arr, order=order, local=local)


@lru_cache(maxsize=4)
def _afm_on_grid_cached(sample, field, which, local):
    _, src, _ = _AFM[_key(sample, field, which)]
    gt = _ground_truth(sample, field, src)
    h = _to_grid(sample, field, which, gt.height, local=local)
    sig = _to_grid(sample, field, which, gt.uncertainty, local=local)
    v = _to_grid(sample, field, which, gt.valid.astype(float), local=local)
    valid = np.isfinite(h) & np.isfinite(v) & (np.nan_to_num(v) > 0.999)
    return h, sig, valid


def afm_on_grid(sample: str, field: str, which: str = "afm", *, local: bool = True):
    """AFM reference height on the BSD grid via the measured registration.

    Returns (height_um, sigma_um, valid): height = `fimi.afm.ground_truth` (leveled mean of raw trace
    and retrace, background median 0) resampled bilinearly; sigma its per-pixel 1-sigma (no z-scale
    term); valid = AFM valid (no reason bit) and inside the AFM footprint. NaN outside the footprint.
    `local` applies the registration's smooth local displacement field where one is stored."""
    h, s, v = _afm_on_grid_cached(sample, field, which, bool(local))
    return h.copy(), s.copy(), v.copy()


@lru_cache(maxsize=4)
def afm_footprint_on_grid(sample: str, field: str, which: str = "afm", local: bool = True) -> np.ndarray:
    """Boolean map of the AFM scan rectangle on the BSD grid, from the registration geometry alone
    (a constant array pushed through the same transform as the height): it carries no AFM height,
    validity or any other measured AFM value. Use it to select sites "inside the existing scan"
    without letting AFM data choose them."""
    _, src, _ = _AFM[_key(sample, field, which)]
    shape = _ground_truth(sample, field, src).height.shape
    f = _to_grid(sample, field, which, np.ones(shape), order=0, local=local)
    return np.isfinite(f) & (np.nan_to_num(f) > 0.5)


DOMINANT_FEATURE = {
    ("brass", "main"): ("the 400-nm pit", "AFM segmentation pit label (outputs/afm/seg_brass_labels.npy[0]) dilated by 1 um"),
    ("polymer", "broad"): ("the raised region and its 260-nm step",
                           "AFM raised-region mask (outputs/afm/seg_polymer_broad_raised_region.npy) dilated by 1 um"),
    ("polymer", "fine"): ("the tall particles (> 60 nm)",
                          "AFM objects (outputs/afm/seg_polymer_fine_labels.npy[0]) whose 95th-percentile height above a "
                          "3-um rolling background exceeds 60 nm, dilated by 0.5 um"),
}


@lru_cache(maxsize=3)
def dominant_feature_mask(sample: str, field: str) -> np.ndarray:
    """Boolean BSD-grid map of the single feature that dominates a field's AFM relief (DOMINANT_FEATURE),
    used to report every task2 agreement / gain / fusion number with and without it. Defined from the
    AFM (it is an evaluation stratum, not a planner input)."""
    px = pixel_um(sample, field)
    if (sample, field) == ("brass", "main"):
        seg = np.load(AFM_OUT / "seg_brass_labels.npy")
        m = afm_array_to_grid(seg[0].astype(float), sample, field) > 0.5
        grow = 1.0
    elif (sample, field) == ("polymer", "broad"):
        m = afm_array_to_grid(np.load(AFM_OUT / "seg_polymer_broad_raised_region.npy").astype(float), sample, field) > 0.5
        grow = 1.0
    elif (sample, field) == ("polymer", "fine"):
        from fimi.afm import local_background
        afm, _, _ = afm_on_grid(sample, field)
        labs = np.load(AFM_OUT / "seg_polymer_fine_labels.npy")[0]
        lab = np.rint(afm_array_to_grid(labs.astype(float), sample, field, order=0)).astype(int)
        fin = np.isfinite(afm)
        lab[~fin] = 0
        sl = _bbox(fin, 0)
        hc = np.where(np.isfinite(afm[sl]), afm[sl], np.nanmedian(afm[sl]))
        rel = hc - local_background(hc, px, 3.0)
        L = lab[sl]
        m = np.zeros(afm.shape, bool)
        for k in np.unique(L[L > 0]):
            mk = L == k
            if mk.sum() >= 10 and np.percentile(rel[mk], 95) * 1e3 > 60:
                m[sl][mk] = True
        grow = 0.5
    else:
        raise KeyError((sample, field))
    return ndi.binary_dilation(m, iterations=max(1, int(round(grow / px))))


@lru_cache(maxsize=4)
def afm_diff_on_grid(sample: str, field: str, which: str = "afm", local: bool = True):
    """Trace - retrace difference d (um) on the BSD grid (NaN where unavailable). The error of the
    two-pass mean is d / 2. Read from outputs/afm/tr_<scan>_diff_um.npy (scripts/run_afm.py)."""
    _, _, stem = _AFM[_key(sample, field, which)]
    p = AFM_OUT / f"tr_{stem}_diff_um.npy"
    if not p.exists():
        return None
    return _to_grid(sample, field, which, np.load(p).astype(float), local=local)


@lru_cache(maxsize=4)
def afm_row_map(sample: str, field: str, which: str = "afm", local: bool = True):
    """AFM scan-line index (row of the AFM frame, 0 = first line) of every BSD-grid pixel, NaN outside."""
    _, src, _ = _AFM[_key(sample, field, which)]
    gt = _ground_truth(sample, field, src)
    rows = np.repeat(np.arange(gt.height.shape[0], dtype=float)[:, None], gt.height.shape[1], 1)
    return _to_grid(sample, field, which, rows, local=local, prealigned=False)


def line_period_s(sample: str, field: str, which: str = "afm") -> float:
    """Time per AFM scan line (trace + retrace) = 1 / line rate, from the channel metadata."""
    key, _, _ = _AFM[_key(sample, field, which)]
    m = _sample(sample)[key].meta
    fi = m.get("frame_info") or m.get("source_frame_info") or m.get("frame_attributes", {}).get("FRAME_INFO") or {}
    f = (fi.get("meta_data_raw_0") or {}).get("afm_lineFrequency")
    if not f:
        raise KeyError(f"no afm_lineFrequency in the metadata of {sample}:{key}")
    return 1.0 / float(f)


def afm_z_scale_bracket(sample: str, field: str, which: str = "afm") -> tuple[float, float]:
    """Range of the factor k (true height = k x AFM topography height) allowed by the unresolved
    topography-vs-z-sensor scale disagreement (docs/findings/afm.md 3.2).

    s = topography per z-sensor unit (outputs/afm/summary.json provenance.z_scale_check, written by
    scripts/run_afm.py: forward and reverse regressions of plane-leveled heights and of fast-axis
    gradients, start-transient rows excluded; all four are used). If the topography channel is right, k = 1;
    if the z-sensor is right, true = z = topography / s, so k = 1 / s. Bracket:
    [min(1, 1 / max(s)), max(1, 1 / min(s))]. On brass s < 1 (topography reads low), so k >= 1.
    Raises if the AFM summary has not been generated (run scripts/run_afm.py): no silent default."""
    _, _, stem = _AFM[_key(sample, field, which)]
    p = AFM_OUT / "summary.json"
    try:
        z = json.loads(p.read_text())["provenance"]["z_scale_check"][stem]
    except (OSError, KeyError, ValueError) as e:
        raise RuntimeError(f"AFM z-scale check for {stem} missing from {p} ({e!r}); run scripts/run_afm.py first") from e
    if not isinstance(z, dict):
        raise RuntimeError(f"no z-sensor scale check for {stem} in {p}: {z!r}")
    s = [float(v) for k, v in z.items() if k.startswith("slope_") and np.isfinite(v) and v > 0]
    s += [float(v) for k, v in (z.get("gradient_domain") or {}).items() if k in ("forward", "reverse") and np.isfinite(v) and v > 0]
    if not s:
        raise RuntimeError(f"z-scale check for {stem} holds no slope estimate: {z}")
    return float(min(1.0, 1.0 / max(s))), float(max(1.0, 1.0 / min(s)))


def registration_sigma(sample: str, field: str, which: str = "afm", local: bool = True) -> dict:
    """1-sigma of the AFM-to-BSD placement: global (x, y) um at the frame center, and the local
    residual (radial rms, um) left after the global (+ local) model, with its correlation length."""
    from fimi.registration import frame_of
    T = _transforms()
    key, _, _ = _AFM[_key(sample, field, which)]
    _, fa = frame_of(sample, key, T)
    _, fb = frame_of(sample, f"{field}/bsd_nw", T)
    sa = np.asarray(fa.get("sigma_um") or [0, 0], float)
    sb = np.asarray(fb.get("sigma_um") or [0, 0], float)
    sg = sa if (sample, field) in _MATCHED_AGAINST_BSD else np.hypot(sa, sb)
    lf = fa.get("local_field")
    if local and lf:
        res, ell = float(lf["loo_rms_um"]), float(lf["bandwidth_um"])
    else:
        res, ell = float((fa.get("residual_local_shift") or {}).get("rms_um", 0.0)), 3.0
    return {"global_sigma_um": [float(sg[0]), float(sg[1])], "local_rms_um": res, "local_corr_length_um": ell,
            "afm_frame_grade": fa.get("grade"), "bsd_frame_grade": fb.get("grade")}


# ----------------------------------------------------------------------------- filtering

def _gauss(a: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian filter by FFT with zero padding (zero outside the array), so that normalized
    convolution with a mask treats the frame edge like a mask edge."""
    if sigma_px <= 0:
        return a.copy()
    ny, nx = a.shape
    p = int(min(np.ceil(4 * sigma_px), max(ny, nx)))
    sh = (sfft.next_fast_len(ny + 2 * p, real=True), sfft.next_fast_len(nx + 2 * p, real=True))
    F = sfft.rfft2(a, s=sh)
    fy = sfft.fftfreq(sh[0])[:, None]
    fx = sfft.rfftfreq(sh[1])[None, :]
    F *= np.exp(-2 * np.pi ** 2 * sigma_px ** 2 * (fx ** 2 + fy ** 2))
    out = sfft.irfft2(F, s=sh)
    return out[:ny, :nx]


def smooth(a: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian smoothing with edge normalization (FFT for large sigma)."""
    a = np.nan_to_num(np.asarray(a, float))
    if sigma_px <= 8:
        return ndi.gaussian_filter(a, sigma_px, mode="reflect")
    return _gauss(a, sigma_px) / _gauss(np.ones_like(a), sigma_px)


def lowpass(a: np.ndarray, mask: np.ndarray, sigma_px: float, den: np.ndarray | None = None) -> np.ndarray:
    """Normalized convolution: G * (a m) / G * m (NaN where the mask support is < 1e-3)."""
    m = mask.astype(float)
    d = _gauss(m, sigma_px) if den is None else den
    n = _gauss(np.where(mask, a, 0.0), sigma_px)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 1e-3, n / d, np.nan)


def band_names(edges=BAND_EDGES_UM) -> list[str]:
    e = list(edges)
    return [f"{e[i]:g}-{e[i + 1]:g}" for i in range(len(e) - 1)] + [f">{e[-1]:g}"]


def band_split(a: np.ndarray, mask: np.ndarray, pixel: float, edges=BAND_EDGES_UM, dens: dict | None = None) -> dict:
    """Split `a` into wavelength bands (dict name -> array), normalized convolution over `mask`.
    Bands: L(e0)-L(e1), ..., L(e_last); L(lambda) = Gaussian low-pass with half power at lambda."""
    lows = []
    for e in edges:
        s = SIGMA_PER_WAVELENGTH * e / pixel
        lows.append(lowpass(a, mask, s, None if dens is None else dens.get(e)))
    names = band_names(edges)
    out = {names[i]: lows[i] - lows[i + 1] for i in range(len(edges) - 1)}
    out[names[-1]] = lows[-1]
    return out


def highpass(a: np.ndarray, mask: np.ndarray, pixel: float, cutoff_um: float) -> np.ndarray:
    """a - L(cutoff): relief at wavelengths shorter than `cutoff_um` (normalized convolution)."""
    return a - lowpass(a, mask, SIGMA_PER_WAVELENGTH * cutoff_um / pixel)


# ----------------------------------------------------------------------------- registration draws

def _smooth_field(shape, sigma_px, rng):
    """Zero-mean unit-rms smooth random field (white noise convolved with a Gaussian)."""
    f = ndi.gaussian_filter(rng.standard_normal(shape), max(sigma_px, 0.5), mode="wrap")
    return f / (f.std() + 1e-12)


def registration_draws(shape, pixel: float, reg: dict, n: int, seed: int = 0):
    """Yield n displacement fields (ux, uy) in pixels: a global shift drawn from the registration
    sigma plus a smooth local field (per-component rms = local_rms / sqrt(2), Gaussian correlation
    of width local_corr_length / 2). Generated on a 4x coarser grid and upsampled."""
    rng = np.random.default_rng(seed)
    gs = np.asarray(reg["global_sigma_um"], float) / pixel
    lr = reg["local_rms_um"] / np.sqrt(2) / pixel
    cs = (shape[0] // 4 + 1, shape[1] // 4 + 1)
    sig = reg["local_corr_length_um"] / 2 / pixel / 4
    for _ in range(n):
        g = rng.normal(0, 1, 2) * gs
        lx = ndi.zoom(_smooth_field(cs, sig, rng), 4, order=1)[:shape[0], :shape[1]] * lr
        ly = ndi.zoom(_smooth_field(cs, sig, rng), 4, order=1)[:shape[0], :shape[1]] * lr
        yield g[0] + lx, g[1] + ly


def warp(a: np.ndarray, valid: np.ndarray, ux: np.ndarray, uy: np.ndarray):
    """Sample a (and valid) at (x + ux, y + uy): the content moves by -u. Cubic for heights."""
    ny, nx = a.shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    fin = np.isfinite(a)
    idx = ndi.distance_transform_edt(~fin, return_distances=False, return_indices=True)
    af = a[tuple(idx)] if (~fin).any() else a
    co = [yy + uy, xx + ux]
    out = ndi.map_coordinates(af, co, order=3, mode="nearest")
    v = ndi.map_coordinates((valid & fin).astype(np.uint8), co, order=0, mode="constant", cval=0) > 0
    return np.where(v, out, np.nan), v


# ----------------------------------------------------------------------------- scoring

def _bbox(mask, pad):
    r = np.nonzero(mask.any(1))[0]; c = np.nonzero(mask.any(0))[0]
    return (slice(max(r[0] - pad, 0), r[-1] + pad + 1), slice(max(c[0] - pad, 0), c[-1] + pad + 1))


def _folds(mask):
    """Spatial hold-out folds: (fit, score) halves split at the median column / row of the mask."""
    rr, cc = np.nonzero(mask)
    cm, rm = np.median(cc), np.median(rr)
    ny, nx = mask.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    L, R = mask & (xx < cm), mask & (xx >= cm)
    T, B = mask & (yy < rm), mask & (yy >= rm)
    return [("left", L, "right", R), ("right", R, "left", L), ("top", T, "bottom", B), ("bottom", B, "top", T)]


FIT_MODELS = ("gain+plane", "gain+offset", "plane", "offset")


def _nuisance_fit(afm, pred, sel, xc, yc, fit):
    """Least-squares nuisance parameters on the pixels `sel`:
    AFM ~ sum_k gain_k * pred_k + offset (+ tilt_x x + tilt_y y). `pred` is (K, ny, nx) or (ny, nx).
    Gains are fixed to 1 for "plane"/"offset"; a constant regressor (e.g. the zero baseline) gets 0.
    Returns gain (first regressor), gains (all), offset, tilt_x_per_um, tilt_y_per_um."""
    if fit not in FIT_MODELS:
        raise ValueError(f"fit must be one of {FIT_MODELS}")
    P = pred[None] if pred.ndim == 2 else pred
    gain_free = fit.startswith("gain")
    use = [gain_free and float(np.std(p[sel])) > 1e-15 for p in P]
    cols = [p[sel] for p, u in zip(P, use) if u] + [np.ones(sel.sum())]
    if fit in ("gain+plane", "plane"):
        cols += [xc[sel], yc[sel]]
    y = afm[sel] if gain_free else afm[sel] - P.sum(0)[sel]
    c, *_ = np.linalg.lstsq(np.stack(cols, 1), y, rcond=None)
    c = list(map(float, c))
    gains = [(c.pop(0) if u else 0.0) if gain_free else 1.0 for u in use]
    tx, ty = (c[1], c[2]) if len(c) == 3 else (0.0, 0.0)
    return {"gain": gains[0], "gains": gains, "offset": c[0], "tilt_x_per_um": tx, "tilt_y_per_um": ty}


def _plane_resid(v, sel, xc, yc):
    """v[sel] minus its least-squares plane over sel."""
    X = np.c_[np.ones(sel.sum()), xc[sel], yc[sel]]
    c, *_ = np.linalg.lstsq(X, v[sel], rcond=None)
    return v[sel] - X @ c


def _corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / d) if d > 0 else float("nan")


def _rms(a):
    return float(np.sqrt(np.mean(a ** 2))) if a.size else float("nan")


def _score_once(afm, preds: dict, mask, pixel, edges, fit, holdout, diff=None):
    """One registration realization: all methods, all folds. afm/preds/mask already cropped."""
    ny, nx = mask.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr, cc = np.nonzero(mask)
    xc = (xx - cc.mean()) * pixel; yc = (yy - rr.mean()) * pixel
    names = band_names(edges)
    dens = {e: _gauss(mask.astype(float), SIGMA_PER_WAVELENGTH * e / pixel) for e in edges}
    bA = band_split(afm, mask, pixel, edges, dens)
    bX = band_split(xc, mask, pixel, edges, dens)
    bY = band_split(yc, mask, pixel, edges, dens)
    bD = band_split(diff, mask & np.isfinite(diff), pixel, edges) if diff is not None else None
    folds = _folds(mask) if holdout == "spatial" else [("all", mask, "all", mask)]
    ceiling = []
    for fn, fsel, sn, ssel in folds:
        c = {}
        if diff is not None:
            ok = ssel & np.isfinite(diff)
            noise = diff[ok] / 2
            av = afm[ok] - afm[ok].mean()
            c = {"rmse_nm": _rms(noise - noise.mean()) * 1e3,
                 "r": float(np.sqrt(max(0.0, 1 - np.var(noise) / np.var(av)))) if np.var(av) > 0 else None, "band": {}}
            for b in names:
                okb = ok & np.isfinite(bD[b]) & np.isfinite(bA[b])
                nb = bD[b][okb] / 2
                vb = np.var(bA[b][okb])
                c["band"][b] = {"rmse_nm": _rms(nb - nb.mean()) * 1e3,
                                "r": float(np.sqrt(max(0.0, 1 - np.var(nb) / vb))) if vb > 0 else None}
        ceiling.append(c)
    res = {}
    for m, pred in preds.items():
        P3 = pred[None] if pred.ndim == 2 else pred
        bPs = [band_split(np.where(mask, p, 0.0), mask, pixel, edges, dens) for p in P3]
        fl = []
        for (fn, fsel, sn, ssel), ceil in zip(folds, ceiling):
            p = _nuisance_fit(afm, P3, fsel, xc, yc, fit)
            gs, a0, tx, ty = p["gains"], p["offset"], p["tilt_x_per_um"], p["tilt_y_per_um"]
            plane = a0 + tx * xc + ty * yc
            gp = np.tensordot(np.asarray(gs), P3, 1)
            has = any(g != 0 for g in gs)
            e = (afm - gp - plane)[ssel]
            r = _corr((afm - plane)[ssel], gp[ssel]) if has else float("nan")
            a_df = _plane_resid(afm, ssel, xc, yc); p_df = _plane_resid(gp, ssel, xc, yc)
            f = {"fit_half": fn, "score_half": sn, "gain": p["gain"], "gains": gs, "offset_um": a0, "tilt_x_per_um": tx,
                 "tilt_y_per_um": ty, "n_fit": int(fsel.sum()), "n_score": int(ssel.sum()), "r": r, "rmse_nm": _rms(e) * 1e3,
                 "bias_nm": float(e.mean()) * 1e3, "std_nm": float(e.std()) * 1e3,
                 "r_datum_free": _corr(a_df, p_df) if has else float("nan"), "rmse_nm_datum_free": _rms(a_df - p_df) * 1e3,
                 "band": {}}
            for b in names:
                pb = tx * bX[b] + ty * bY[b] + (a0 if b == names[-1] else 0.0)
                gpb = sum(g * bp[b] for g, bp in zip(gs, bPs))
                ok = ssel & np.isfinite(bA[b]) & np.isfinite(gpb)
                A = (bA[b] - pb)[ok]; Pb = gpb[ok]
                d = {"r": _corr(A, Pb) if has else float("nan"), "rmse_nm": _rms(A - Pb) * 1e3, "afm_rms_nm": _rms(A - A.mean()) * 1e3}
                if b == names[-1]:           # datum-free variant only differs in the longest band
                    ra = _plane_resid(bA[b], ok, xc, yc); rp = _plane_resid(gpb, ok, xc, yc)
                    d.update({"r_datum_free": _corr(ra, rp) if has else float("nan"), "rmse_nm_datum_free": _rms(ra - rp) * 1e3,
                              "afm_rms_nm_datum_free": _rms(ra) * 1e3})
                f["band"][b] = d
            fl.append(f)
        res[m] = fl
    return res, ceiling


def _nanmean(v, axis=None):
    v = np.asarray(v, float)
    with np.errstate(invalid="ignore"):
        return np.nanmean(v, axis) if np.isfinite(v).any() else (np.full(v.shape[1:], np.nan) if axis == 0 else float("nan"))


def _mean_over_folds(folds, names):
    keys = ("r", "rmse_nm", "bias_nm", "std_nm", "gain", "r_datum_free", "rmse_nm_datum_free")
    out = {k: float(_nanmean([f[k] for f in folds])) for k in keys}
    out["gains"] = np.asarray(_nanmean([f["gains"] for f in folds], 0)).tolist()
    out["band"] = {b: {k: float(_nanmean([f["band"][b][k] for f in folds])) for k in folds[0]["band"][b]} for b in names}
    return out


def score_heights(preds: dict, sample: str, field: str, *, which: str = "afm", fit: str = "gain+plane",
                  holdout: str = "spatial", bands=BAND_EDGES_UM, n_registration_draws: int = 12,
                  mask: np.ndarray | None = None, seed: int = 0, local: bool = True) -> dict:
    """Score several height-like maps on the same folds and registration draws (see score_height).

    preds: dict name -> 2-D array on grid_channel(sample, field) (any units; NaN allowed). The scoring
    mask is AFM-valid & finite in *every* prediction & `mask`, so all methods share one pixel set."""
    names = band_names(bands)
    afm, _, valid = afm_on_grid(sample, field, which, local=local)
    preds = {k: (np.stack([np.asarray(x, float) for x in v]) if isinstance(v, (list, tuple)) else np.asarray(v, float))
             for k, v in preds.items()}
    for k, v in preds.items():
        if v.shape[-2:] != afm.shape:
            raise ValueError(f"prediction {k!r} has shape {v.shape}; expected the BSD grid {afm.shape} "
                             f"(resample with fimi.registration.registered(src, grid_channel('{sample}','{field}'), sample))")
    m0 = valid.copy()
    for v in preds.values():
        m0 &= np.isfinite(v).all(0) if v.ndim == 3 else np.isfinite(v)
    if mask is not None:
        m0 &= mask
    px = pixel_um(sample, field)
    sl = _bbox(m0, 8)
    diff = afm_diff_on_grid(sample, field, which, local)
    crop = lambda a: None if a is None else a[sl]
    A0, M0, D0 = afm[sl], m0[sl], crop(diff)
    P0 = {k: (v[(slice(None),) + sl] if v.ndim == 3 else v[sl]) for k, v in preds.items()}
    nominal, ceiling = _score_once(A0, P0, M0, px, bands, fit, holdout, D0)
    out = {"sample": sample, "field": field, "which": which, "fit": fit, "holdout": holdout, "bands": names,
           "band_definition": "Gaussian low-pass L(lambda) with half power at wavelength lambda (sigma = 0.1874 lambda), "
                              "normalized convolution over the scoring mask; band a-b = L(a) - L(b); '>e' = L(e)",
           "n_pixels": int(m0.sum()), "pixel_um": px, "afm_footprint_fraction_of_grid": float(np.isfinite(afm).mean()),
           "methods": {}}
    if ceiling and ceiling[0]:
        out["afm_ceiling"] = {"rmse_nm": float(np.mean([c["rmse_nm"] for c in ceiling])),
                              "r": float(np.mean([c["r"] for c in ceiling if c["r"] is not None])),
                              "band": {b: {k: float(np.mean([c["band"][b][k] for c in ceiling if c["band"][b][k] is not None]))
                                           for k in ("rmse_nm", "r")} for b in names},
                              "note": "error of the AFM two-pass mean from trace - retrace (d/2); a floor, not the full AFM error"}
    for k, folds in nominal.items():
        out["methods"][k] = {"holdout": _mean_over_folds(folds, names), "folds": folds}
    # in-sample fit on the whole overlap (reference only)
    ins, _ = _score_once(A0, P0, M0, px, bands, fit, "none", None)
    for k, f in ins.items():
        out["methods"][k]["in_sample"] = {kk: f[0][kk] for kk in ("gain", "gains", "r", "rmse_nm", "offset_um", "tilt_x_per_um", "tilt_y_per_um")}
        out["methods"][k]["in_sample"]["band"] = f[0]["band"]
    # registration draws
    if n_registration_draws and n_registration_draws > 0:
        reg = registration_sigma(sample, field, which, local)
        acc = {k: [] for k in preds}
        for ux, uy in registration_draws(A0.shape, px, reg, n_registration_draws, seed):
            Aw, Vw = warp(A0, M0, ux, uy)
            Mw = M0 & Vw
            res, _ = _score_once(Aw, P0, Mw, px, bands, fit, holdout, None)
            for k, folds in res.items():
                acc[k].append(_mean_over_folds(folds, names))
        for k, lst in acc.items():
            d = {"n_draws": len(lst)}
            for q in ("r", "rmse_nm", "gain", "rmse_nm_datum_free", "r_datum_free"):
                v = np.array([x[q] for x in lst])
                d[q] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v)), "p16": float(np.nanpercentile(v, 16)),
                        "p84": float(np.nanpercentile(v, 84))}
            d["band"] = {}
            for b in names:
                d["band"][b] = {}
                for q in ("r", "rmse_nm"):
                    v = np.array([x["band"][b][q] for x in lst])
                    d["band"][b][q] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v))}
            out["methods"][k]["registration"] = d
        out["registration_model"] = reg
    return out


def score_height(pred, sample: str, field: str, *, which: str = "afm", fit: str = "gain+plane",
                 holdout: str = "spatial", bands=BAND_EDGES_UM, n_registration_draws: int = 12,
                 mask: np.ndarray | None = None, seed: int = 0, local: bool = True) -> dict:
    """Score any height-like map against the registered AFM, method-agnostically.

    pred     2-D array on grid_channel(sample, field) (the BSD raster), or a fimi.io.Channel of the
             same sample (then registered onto the grid). Units are free with fit="gain+plane"
             (the gain absorbs them, its sign is the polarity); use fit="plane" for maps already in um.
             A list of 2-D arrays is a multi-regressor prediction: one gain per array is fitted
             (on the fit half only), e.g. [bsd_height, bsd_contrast].
    fit      nuisance model fitted on the fit half: "gain+plane" (default), "gain+offset", "plane", "offset".
    holdout  "spatial": 4 folds (fit left/score right, right/left, top/bottom, bottom/top), averaged;
             "none": fit and score on the whole overlap (in-sample; optimistic).
    bands    wavelength edges in um (default 0.1, 0.5, 2, 8 -> bands 0.1-0.5, 0.5-2, 2-8, >8).
    n_registration_draws  re-score under this many random AFM placements drawn from the measured
             registration uncertainty (0 = skip).
    mask     optional extra boolean mask on the grid (e.g. exclude a region).

    Returns a dict (JSON-serializable):
      methods["pred"]["holdout"]  r, rmse_nm, bias_nm, std_nm, gain (fold means) and band[name]{r, rmse_nm, afm_rms_nm};
                                  strict: offset and tilt extrapolated from the fit half. r_datum_free /
                                  rmse_nm_datum_free: same gain, but a best plane removed from AFM and
                                  prediction on the scored half (offset and tilt are leveling conventions
                                  of the AFM reference); the '>8' band carries both variants
      methods["pred"]["folds"]    the four folds with fitted gain/offset/tilts and per-band scores
      methods["pred"]["in_sample"]  one fit on the whole overlap (reference only)
      methods["pred"]["registration"]  mean/std/p16/p84 of r, rmse_nm, gain over the draws, per band
      afm_ceiling                 the AFM's own repeatability floor on the same pixels and bands
      n_pixels, pixel_um, bands, registration_model
    """
    if hasattr(pred, "data") and hasattr(pred, "key"):
        from fimi.registration import registered
        pred = registered(pred, grid_channel(sample, field), _sample(sample), transforms=_transforms())
    out = score_heights({"pred": pred}, sample, field, which=which, fit=fit, holdout=holdout, bands=bands,
                        n_registration_draws=n_registration_draws, mask=mask, seed=seed, local=local)
    return out


CALIBRATION_BAND_UM = (0.5, 8.0)


def band_gains(pred: np.ndarray, afm: np.ndarray, mask: np.ndarray, pixel: float, edges=BAND_EDGES_UM,
               extra=(CALIBRATION_BAND_UM,)) -> dict:
    """Per-band least-squares gain of AFM on pred (after band-passing both), with the reverse
    regression (1 / gain of pred on AFM) as an errors-in-variables bracket, and the band correlation.
    `extra` adds bands (lo, hi) um, e.g. the calibration band 0.5-8. Descriptive: the transfer
    function AFM / BSD per band."""
    names = band_names(edges)
    dens = {e: _gauss(mask.astype(float), SIGMA_PER_WAVELENGTH * e / pixel) for e in edges}
    bA = band_split(afm, mask, pixel, edges, dens)
    bP = band_split(np.where(mask, pred, 0), mask, pixel, edges, dens)
    for lo, hi in extra:
        nm = f"{lo:g}-{hi:g}"
        if nm not in bA:
            sp = band_split(afm, mask, pixel, (lo, hi)); sq = band_split(np.where(mask, pred, 0), mask, pixel, (lo, hi))
            bA[nm], bP[nm] = sp[nm], sq[nm]
            names = names + [nm]
    out = {}
    for b in names:
        ok = mask & np.isfinite(bA[b]) & np.isfinite(bP[b])
        a, p = bA[b][ok], bP[b][ok]
        if b == names[-1]:
            a, p = a - a.mean(), p - p.mean()
        g = float(a @ p / (p @ p)) if p @ p > 0 else float("nan")
        g2 = float((a @ a) / (a @ p)) if a @ p != 0 else float("nan")
        out[b] = {"gain": g, "gain_reverse": g2, "r": _corr(a, p), "afm_rms_nm": _rms(a) * 1e3}
    return out


def slope_gains(pred: np.ndarray, afm: np.ndarray, mask: np.ndarray, labels: np.ndarray, pixel: float, *,
                smooth_um: float = 0.5, highpass_um: float = 8.0, block_um: float | None = None, n_boot: int = 300,
                seed: int = 0) -> dict:
    """Gain per material class in slope space: AFM slope ~ gain x BSD-height slope, both heights
    band-passed (cut-off wavelengths `smooth_um` and `highpass_um`, default the reliable 0.5-8 um band), pooled over x and y
    slope components of the pixels of each label (> 0). Slope space keeps the estimate local to the
    class (heights are integrals over the whole field). 68 % interval from a spatial block bootstrap
    with blocks of `block_um` (default = `highpass_um`: band-passed slopes stay correlated over up to
    the longest wavelength kept, so smaller blocks are not independent and give intervals that are
    too narrow). Also the reverse regression as an errors-in-variables bracket."""
    block_um = highpass_um if block_um is None else block_um
    lo = lambda a: lowpass(a, mask, SIGMA_PER_WAVELENGTH * smooth_um / pixel) - lowpass(a, mask, SIGMA_PER_WAVELENGTH * highpass_um / pixel)
    A, P = lo(afm), lo(np.where(mask, pred, 0))
    ay, ax = np.gradient(A, pixel); py, pxx = np.gradient(P, pixel)
    bs = max(int(block_um / pixel), 4)
    ny, nx = mask.shape
    blk = (np.arange(ny)[:, None] // bs) * (nx // bs + 1) + (np.arange(nx)[None, :] // bs)
    rng = np.random.default_rng(seed)
    out = {}
    for lab in [l for l in np.unique(labels) if l > 0]:
        sel = mask & (labels == lab) & np.isfinite(ax) & np.isfinite(ay) & np.isfinite(pxx) & np.isfinite(py)
        if sel.sum() < 200:
            continue
        b = blk[sel]
        num = np.bincount(b, ax[sel] * pxx[sel] + ay[sel] * py[sel], blk.max() + 1)
        den = np.bincount(b, pxx[sel] ** 2 + py[sel] ** 2, blk.max() + 1)
        aa = np.bincount(b, ax[sel] ** 2 + ay[sel] ** 2, blk.max() + 1)
        used = np.nonzero(den > 0)[0]
        g = num[used].sum() / den[used].sum()
        boots = []
        for _ in range(n_boot):
            k = rng.choice(used, used.size)
            boots.append(num[k].sum() / den[k].sum())
        r = num[used].sum() / np.sqrt(den[used].sum() * aa[used].sum())
        out[int(lab)] = {"gain": float(g), "gain_p16": float(np.percentile(boots, 16)), "gain_p84": float(np.percentile(boots, 84)),
                         "gain_reverse": float(aa[used].sum() / num[used].sum()), "r_slope": float(r),
                         "n_pixels": int(sel.sum()), "n_blocks": int(used.size), "block_um": float(block_um)}
    return out


def structure_function(e: np.ndarray, mask: np.ndarray, pixel: float, lags_um=(0.25, 0.5, 1, 2, 4, 8)) -> dict:
    """RMS of e(x + L) - e(x) over pixel pairs both in `mask`, along x and y pooled, per lag L (um):
    the 1-sigma of a height difference measured over baseline L. Key: f"{L:g}"."""
    out = {}
    for L in lags_um:
        k = int(round(L / pixel))
        if k < 1 or k >= min(mask.shape) // 2:
            continue
        d = []
        for a, b, ma, mb in ((e[:, k:], e[:, :-k], mask[:, k:], mask[:, :-k]), (e[k:], e[:-k], mask[k:], mask[:-k])):
            ok = ma & mb
            d.append((a - b)[ok])
        d = np.concatenate(d)
        out[f"{L:g}"] = {"rms_nm": _rms(d) * 1e3, "n_pairs": int(d.size)}
    return out


# ----------------------------------------------------------------------------- error model

FEATURE_NAMES = ("log_curl", "log_residual", "hard_flag_frac", "soft_flag_frac", "log_slope", "near_comp_edge",
                 "log_contrast_grad", "abs_contrast", "log_relief")


def error_features(r, pixel: float, cutoff_um: float, height: np.ndarray | None = None) -> np.ndarray:
    """BSD-only per-pixel features (n_features, ny, nx) for the error model at cut-off `cutoff_um`.
    `r` is a fimi.bsd.BSDResult; `height` the BSD height used (default r.height). Features are
    smoothed over max(0.25 cutoff, 2 px) and standardized within the field (z-scores), so the
    coefficients can be compared and transferred between fields."""
    from fimi.bsd import HARD_FLAGS, SOFT_FLAGS, FLAG_COMP_EDGE
    h = r.height if height is None else height
    w = max(0.25 * cutoff_um / pixel, 2.0)
    G = lambda a: smooth(np.asarray(a, float), w)
    eps = 1e-9
    fin = np.isfinite(h)
    slope = np.hypot(np.nan_to_num(r.slope_x), np.nan_to_num(r.slope_y))
    edge = (r.flags & FLAG_COMP_EDGE) > 0
    d_edge = ndi.distance_transform_edt(~edge) * pixel if edge.any() else np.full(h.shape, 1e3)
    c = ndi.gaussian_filter(np.nan_to_num(r.contrast), 1.0)
    cg = np.hypot(*np.gradient(c, pixel))
    hp = highpass(np.where(fin, h, 0.0), fin, pixel, cutoff_um)
    relief = np.sqrt(G(np.nan_to_num(hp) ** 2))
    f = np.stack([np.log10(G(np.abs(r.curl)) + eps), np.log10(G(np.nan_to_num(r.residual)) + eps),
                  G((r.flags & HARD_FLAGS) > 0), G((r.flags & SOFT_FLAGS) > 0), np.log10(G(slope) + eps),
                  np.exp(-d_edge / cutoff_um), np.log10(G(cg) + eps), G(np.abs(c)), np.log10(relief + eps)])
    mu = np.nanmean(f, axis=(1, 2), keepdims=True); sd = np.nanstd(f, axis=(1, 2), keepdims=True)
    return (f - mu) / np.where(sd > 0, sd, 1.0)


def fit_error_model(F: np.ndarray, e: np.ndarray, sel: np.ndarray, stride: int = 4, ridge: float = 1e-2) -> dict:
    """Heteroscedastic Gaussian model log sigma^2 = b0 + b . F, fitted by maximum likelihood on the
    pixels of `sel` (subsampled on a `stride` grid). Returns {"beta": [...], "n": n}."""
    sub = np.zeros_like(sel); sub[::stride, ::stride] = True
    s = sel & sub & np.isfinite(e) & np.all(np.isfinite(F), 0)
    X = np.concatenate([np.ones((1, s.sum())), F[:, s]]).T
    y2 = e[s] ** 2

    def nll(b):
        eta = np.clip(X @ b, -60, 60)
        q = y2 * np.exp(-eta)
        f = np.mean(eta + q) + ridge * (b[1:] @ b[1:])
        g = X.T @ (1 - q) / len(q)
        g[1:] += 2 * ridge * b[1:]
        return f, g
    b0 = np.zeros(X.shape[1]); b0[0] = np.log(np.mean(y2) + 1e-30)
    res = optimize.minimize(nll, b0, jac=True, method="L-BFGS-B")
    return {"beta": res.x.tolist(), "n": int(s.sum()), "nll": float(res.fun), "converged": bool(res.success)}


def predict_sigma(F: np.ndarray, beta) -> np.ndarray:
    b = np.asarray(beta, float)
    return np.sqrt(np.exp(np.clip(b[0] + np.tensordot(b[1:], np.nan_to_num(F), 1), -60, 60)))


def calibration_stats(e: np.ndarray, sigma: np.ndarray, sel: np.ndarray, nbins: int = 10) -> dict:
    """Coverage of the 68 % and 95 % intervals, reliability curve (observed rms vs predicted sigma
    in quantile bins of sigma), and the Spearman rank correlation of |e| with sigma."""
    from scipy.stats import spearmanr
    ok = sel & np.isfinite(e) & np.isfinite(sigma) & (sigma > 0)
    z = e[ok] / sigma[ok]
    q = np.quantile(sigma[ok], np.linspace(0, 1, nbins + 1))
    idx = np.clip(np.searchsorted(q, sigma[ok], side="right") - 1, 0, nbins - 1)
    rel = [{"sigma_pred_nm": float(np.sqrt(np.mean(sigma[ok][idx == i] ** 2))) * 1e3,
            "rms_obs_nm": _rms(e[ok][idx == i]) * 1e3, "n": int((idx == i).sum())} for i in range(nbins) if (idx == i).any()]
    sub = slice(None, None, max(1, ok.sum() // 50000))
    return {"coverage_68": float(np.mean(np.abs(z) < 1.0)), "coverage_95": float(np.mean(np.abs(z) < 1.96)),
            "rms_z": float(np.sqrt(np.mean(z ** 2))), "spearman_abs_e_sigma": float(spearmanr(np.abs(e[ok])[sub], sigma[ok][sub])[0]),
            "reliability": rel, "n": int(ok.sum())}


# ----------------------------------------------------------------------------- calibrated BSD height

@dataclass
class CalibratedHeight:
    """Calibrated BSD height over the whole BSD field (grid = grid_channel(sample, field)).

    height_um      gain x BSD height (um), field mean removed; NaN where a quadrant is NaN
    sigma_um       predicted 1-sigma (um) of the relief at wavelengths < sigma_cutoff_um (height
                   relative to its surroundings), from the BSD-only error model + gain uncertainty
    valid          no hard BSD validity flag (fimi.bsd.HARD_FLAGS)
    gain           slope gain applied (AFM um per uncalibrated BSD um), sign = polarity
    gain_info      source, statistical/registration sigma, AFM z-scale bracket, Lambertian prior 1/K
    polarity       +1: the vendor-table sign used by fimi.bsd is right (bumps are bumps); -1: flipped
    bands          band-limited calibrated heights (dict band name -> array)
    sigma_by_cutoff_um  {cutoff: per-pixel 1-sigma map (um)} for cut-offs 0.5, 2, 8 um
    baseline_sigma_nm   {L: 1-sigma (nm) of a height difference over lateral baseline L (um)},
                   from the held-out AFM residual (field-level, not per pixel)
    """
    sample: str
    field: str
    height_um: np.ndarray
    sigma_um: np.ndarray
    valid: np.ndarray
    gain: float
    gain_info: dict
    polarity: int
    bands: dict
    sigma_by_cutoff_um: dict
    sigma_cutoff_um: float
    baseline_sigma_nm: dict
    pixel_size_um: float
    grid: Any
    leak_correction: bool
    notes: list = dc_field(default_factory=list)


@lru_cache(maxsize=2)
def _reconstruct(sample, field, leak):
    from fimi.bsd import reconstruct
    return reconstruct(sample, field, leak_correction=bool(leak))


def _summary():
    p = OUT / "summary.json"
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


LEAK_CORRECTION_RULE = (
    "Leak correction is OFF on every field. Rule (uses no AFM): the correction subtracts the slope component "
    "proportional to the BSD sum contrast that minimizes the curl of the slope field (fimi.bsd.estimate_leak). "
    "Apply it only where (a) the sum contrast is compositional rather than a film-thickness signal and (b) the fit "
    "removes at least half of the slope field's curl at the reconstruction scale (8 px). Polymer: (a) fails. The "
    "sum contrast of a film on Si is mostly thickness (docs/findings/task2_geometry.md 2.6), so contrast and relief "
    "are correlated by construction and the fitted 'leak' cannot be separated from thickness-correlated relief; (b) "
    "also fails at 8 px (fine 36 %, broad 10 % curl reduction), although at > 8 um the broad-field curl drops from "
    "0.44 to 0.13 (docs/findings/bsd.md section 5), so for broad at long wavelengths (a) is the deciding "
    "criterion. Brass: (b) fails, the fit removes 5 % of a curl fraction that is already 0.5 % (0.0048 -> 0.0046); "
    "there is no leak to remove. Before this rule the setting was chosen by held-out AFM RMSE, which let AFM into "
    "the planner's retrospective test (docs/findings/verification.md row 47).")
THIN_FILM_ON_SUBSTRATE = {"polymer"}       # samples whose BSD sum contrast is mostly film thickness (criterion a)
LEAK_MIN_CURL_REDUCTION = 0.5              # criterion (b)


def leak_rule_diagnostics(sample: str, field: str) -> dict:
    """The BSD-only numbers behind LEAK_CORRECTION_RULE (curl fraction before / after the leak fit)."""
    lk = _reconstruct(sample, field, False).info["leak"]
    red = 1.0 - lk["curl_fraction_after"] / lk["curl_fraction_before"] if lk["curl_fraction_before"] > 0 else 0.0
    thin = sample in THIN_FILM_ON_SUBSTRATE
    return {"curl_fraction_before": lk["curl_fraction_before"], "curl_fraction_after": lk["curl_fraction_after"],
            "curl_reduction": float(red), "sum_contrast_is_film_thickness": thin,
            "rule_applies_correction": bool((not thin) and red >= LEAK_MIN_CURL_REDUCTION),
            "w": lk["w"], "rule": LEAK_CORRECTION_RULE}


def default_leak_correction(sample: str, field: str) -> bool:
    """Leak-correction setting by LEAK_CORRECTION_RULE (no AFM used): False on all three fields.
    Criterion (b) needs the curl numbers; on these fields criterion (a) or the measured curl reduction
    (brass 5 %, below LEAK_MIN_CURL_REDUCTION) rules it out, so the result is fixed here and
    re-checked by scripts/run_task2.py (leak_rule_diagnostics) every run."""
    return False


class CalibrationMissing(RuntimeError):
    """outputs/task2 calibration records are absent or stale: run scripts/run_task2.py (scripts/run_all.py)."""


def gain_record(sample: str, field: str) -> dict:
    """The single source of a field's BSD gain and its uncertainty: the record that
    scripts/run_task2.py (section q3) writes to outputs/task2/summary.json["calibration"].

    Keys include gain, gain_reverse, prior_1_over_K, gain_over_prior, leak_correction, the relative
    sigma components (halves/folds, registration, errors-in-variables, AFM z-scale) and
    gain_rel_sigma_total, plus gain_without_dominant_feature. Raises CalibrationMissing if the
    record is absent, incomplete, or was made with a different leak setting than the current rule;
    it never falls back to a default."""
    p = OUT / "summary.json"
    rec = _summary().get("calibration", {}).get(f"{sample}/{field}")
    if not rec:
        raise CalibrationMissing(f"no BSD gain calibration for {sample}/{field} in {p}; run scripts/run_task2.py "
                                 f"(or scripts/run_all.py) before features / planner")
    need = ("gain", "prior_1_over_K", "gain_rel_sigma_total", "gain_rel_sigma_stat", "gain_rel_sigma_eiv",
            "gain_rel_sigma_z_scale", "leak_correction")
    miss = [k for k in need if k not in rec]
    if miss:
        raise CalibrationMissing(f"calibration record {sample}/{field} in {p} lacks {miss}; rerun scripts/run_task2.py")
    if bool(rec["leak_correction"]) != default_leak_correction(sample, field):
        raise CalibrationMissing(f"calibration record {sample}/{field} was made with leak_correction="
                                 f"{rec['leak_correction']}, the rule now gives {default_leak_correction(sample, field)}; "
                                 f"rerun scripts/run_task2.py")
    return dict(rec)


def prior_gain_rel_sigma(sample: str, field: str) -> dict:
    """Relative 1-sigma of the Lambertian prior gain 1/K on a field WITHOUT using that field's AFM:
    sqrt( mean over the other calibrated fields of (gain/prior - 1)^2  +  mean of their gain_rel_sigma_total^2 ).
    The first term is how far the prior was off elsewhere, the second how well those gains are known.
    Read from the task2 calibration records (gain_record) of the other fields only."""
    cal = _summary().get("calibration", {})
    others = [k for k in cal if k != f"{sample}/{field}"]
    if not others:
        raise CalibrationMissing(f"no calibration records of other fields in {OUT / 'summary.json'}; run scripts/run_task2.py")
    recs = {k: gain_record(*k.split("/")) for k in others}
    dev = np.array([r["gain_over_prior"] - 1.0 for r in recs.values()])
    tot = np.array([r["gain_rel_sigma_total"] for r in recs.values()])
    val = float(np.sqrt(np.mean(dev ** 2) + np.mean(tot ** 2)))
    return {"rel_sigma": val, "from_fields": others, "prior_offsets": dev.tolist(), "their_total_sigmas": tot.tolist(),
            "definition": "sqrt(mean_other_fields((gain/prior - 1)^2) + mean_other_fields(gain_rel_sigma_total^2)); "
                          "no AFM of this field used"}


def calibration_gain(sample: str, field: str, leak: bool = False, which: str = "afm", height: np.ndarray | None = None) -> dict:
    """Gain of AFM on BSD height in the calibration band (CALIBRATION_BAND_UM, 0.5-8 um, where the
    BSD slopes are integrable and above noise), over the whole AFM overlap: forward regression
    (used) and reverse regression (errors-in-variables bracket), band correlation."""
    r = _reconstruct(sample, field, leak)
    h = r.height if height is None else height
    afm, _, valid = afm_on_grid(sample, field, which)
    m = valid & np.isfinite(h)
    lo, hi = CALIBRATION_BAND_UM
    return band_gains(h, afm, m, float(r.pixel_size_um[0]))[f"{lo:g}-{hi:g}"]


def error_model_maps(sample: str, field: str, height_cal: np.ndarray, r, beta_by_cutoff: dict, pixel: float,
                     gain_rel_sigma: float) -> dict:
    """Per-pixel sigma maps (um) for each cut-off from stored coefficients, including the relative
    gain uncertainty times the local relief at that cut-off."""
    out = {}
    fin = np.isfinite(height_cal)
    for lc, beta in beta_by_cutoff.items():
        F = error_features(r, pixel, float(lc))
        s_model = predict_sigma(F, beta)
        hp = highpass(np.where(fin, height_cal, 0.0), fin, pixel, float(lc))
        relief = np.sqrt(smooth(np.nan_to_num(hp) ** 2, max(0.25 * float(lc) / pixel, 2.0)))
        out[float(lc)] = np.where(fin, np.sqrt(s_model ** 2 + (gain_rel_sigma * relief) ** 2), np.nan)
    return out


def calibrated_bsd_height(sample: str, field: str, *, gain="afm", leak_correction: bool | None = None,
                          which: str = "afm", sigma_cutoff_um: float = 2.0) -> CalibratedHeight:
    """Calibrated BSD height with per-pixel uncertainty, usable over the whole BSD field.

    gain   "afm"   : gain fitted on this field's AFM overlap in the 0.5-8 um band (calibration_gain);
           "prior" : Lambertian detector prior 1/K from the saved geometry (no AFM: the vendor's scale);
           "transfer": the slope gain of the *other* sample (normalized by its prior 1/K, times this
                     field's prior); this is what a user without AFM on this sample would apply;
           float   : use as is.
    leak_correction  None = LEAK_CORRECTION_RULE (default_leak_correction; no AFM used).
    The gain uncertainty comes from the task2 calibration record (gain_record, outputs/task2/summary.json)
    and the error-model coefficients and baseline sigmas from outputs/task2/error_model.json (both
    written by scripts/run_task2.py). For the default leak setting a missing record or error model
    raises CalibrationMissing; there is no silent fallback. Only an explicitly requested non-default
    leak setting falls back to the integrator spread for sigma, and a note says so.
    """
    from fimi.bsd import load_field, vendor_prior_gain
    leak = default_leak_correction(sample, field) if leak_correction is None else bool(leak_correction)
    is_default = leak == default_leak_correction(sample, field)
    r = _reconstruct(sample, field, leak)
    px = float(r.pixel_size_um[0])
    prior = vendor_prior_gain(load_field(sample, field))["gain_1_over_K"]
    rec = gain_record(sample, field)                  # raises if task2 has not been run (no silent default)
    notes = []
    if not is_default:
        notes.append(f"leak_correction={leak} differs from the rule ({LEAK_CORRECTION_RULE[:40]}...): the gain "
                     f"uncertainty terms are those of the calibrated setting")
    u_tr = 0.0
    if isinstance(gain, (int, float)):
        g, src = float(gain), "user"
        notes.append("user gain: gain uncertainty covers only the AFM-side terms")
    elif gain == "prior":
        g, src = prior, "Lambertian prior 1/K (vendor model)"
        pr = prior_gain_rel_sigma(sample, field)
        u_tr = pr["rel_sigma"]
    elif gain == "transfer":
        summ = _summary().get("calibration", {})
        other = [k for k in summ if not k.startswith(sample + "/")]
        if not other:
            raise CalibrationMissing("gain='transfer' needs other samples' calibration in outputs/task2/summary.json")
        ratios = np.array([gain_record(*k.split("/"))["gain_over_prior"] for k in other])
        g, src = float(np.mean(ratios)) * prior, f"transfer from {other} (gain/prior {np.round(ratios, 3).tolist()})"
        u_tr = float(np.std(ratios) / np.mean(ratios)) if ratios.size > 1 else float(abs(ratios[0] - 1.0))
    elif gain == "afm":
        g = calibration_gain(sample, field, leak, which)["gain"] if not is_default else float(rec["gain"])
        src = f"AFM regression on BSD in the {CALIBRATION_BAND_UM[0]:g}-{CALIBRATION_BAND_UM[1]:g} um band, this field's overlap ({which})"
    else:
        raise ValueError(gain)
    zlo, zhi = afm_z_scale_bracket(sample, field, which)
    u_stat = float(rec["gain_rel_sigma_stat"])
    u_eiv = float(rec["gain_rel_sigma_eiv"])
    u_z = (zhi - zlo) / 2
    if gain == "prior":
        # prior_gain_rel_sigma already holds the other fields' AFM-side terms (incl. their z-scale);
        # this field's own terms describe an AFM fit that a prior-gain user does not have
        u_g = float(u_tr)
    else:
        u_g = float(np.sqrt(u_stat ** 2 + u_eiv ** 2 + u_z ** 2 + u_tr ** 2))
    if gain == "afm" and is_default and which == "afm":
        u_g = float(rec["gain_rel_sigma_total"])          # identical by construction; the record is the source
    h = g * r.height
    h = h - np.nanmean(h)
    valid = r.valid & np.isfinite(h)
    em = {}
    try:
        em = json.loads((OUT / "error_model.json").read_text()).get(f"{sample}/{field}", {})
    except (OSError, ValueError):
        pass
    no_own_afm = gain in ("prior", "transfer")
    if em and em.get("leak_correction") == leak and (not no_own_afm or "lofo_beta_by_cutoff" in em):
        # model sigma is in AFM um (residual at the calibration gain); a different gain enters through u_g x relief.
        # Without this field's AFM (prior / transfer gain) the leave-one-field-out coefficients are used and the
        # baseline sigmas (this field's AFM residual) are withheld.
        betas = em["lofo_beta_by_cutoff"] if no_own_afm else em["beta_by_cutoff"]
        sig = error_model_maps(sample, field, h, r, dict(betas), px, u_g)
        base = {} if no_own_afm else em.get("baseline_sigma_nm", {})
        if no_own_afm:
            notes.append("sigma: leave-one-field-out error model (no AFM of this field); baseline sigmas withheld")
    elif is_default:
        raise CalibrationMissing(f"error model for {sample}/{field} (leak_correction={leak}) missing from "
                                 f"{OUT / 'error_model.json'}; run scripts/run_task2.py")
    else:
        notes.append("error model not available for this (non-default) setting: sigma = integrator spread + noise "
                     "floor (fimi.bsd), which underestimates the AFM-measured error")
        u = r.with_gain(g).uncertainty
        sig = {float(c): u for c in ERROR_MODEL_CUTOFFS_UM}
        base = {}
    sc = min(sig, key=lambda c: abs(c - sigma_cutoff_um))
    fin = np.isfinite(h)
    bands = band_split(np.where(fin, h, 0.0), fin, px)
    gi = {"source": src, "gain": g, "prior_1_over_K": prior, "gain_over_prior": g / prior,
          "gain_rel_sigma_folds_and_registration": u_stat, "gain_rel_sigma_errors_in_variables": u_eiv,
          "afm_z_scale_factor_bracket": [zlo, zhi], "gain_rel_sigma_transfer": u_tr, "gain_rel_sigma_total": u_g,
          "gain_record": "outputs/task2/summary.json calibration (fimi.calibrate.gain_record)",
          "note": "heights are in AFM-topography units; true gain = gain x k with k in the z-scale bracket "
                  "(k > 1 if the z-sensor, not the topography channel, has the right scale)"}
    if gain == "prior":
        gi["afm_z_scale_factor_bracket"] = None
        gi["gain_rel_sigma_folds_and_registration"] = gi["gain_rel_sigma_errors_in_variables"] = 0.0
        gi["note"] = "prior gain, no AFM of this field: gain_rel_sigma_total = prior_gain_rel_sigma (other fields only)"
    return CalibratedHeight(sample, field, h, sig[sc], valid, g, gi, int(np.sign(g)) if g else 0, bands, sig, sc, base,
                            px, r.grid, leak, notes)


# ----------------------------------------------------------------------------- sparse AFM fusion

def _harmonic_fill(values: np.ndarray, known: np.ndarray, max_size: int = 260) -> np.ndarray:
    """Membrane (Laplace) interpolation of `values` from the `known` pixels, Neumann boundary,
    solved on a grid coarsened to <= max_size per side and upsampled bilinearly. This is the
    correction field of a Poisson solve whose slopes are fixed and whose heights are pinned at the
    known pixels."""
    ny, nx = values.shape
    f = int(np.ceil(max(ny, nx) / max_size))
    cy, cx = int(np.ceil(ny / f)), int(np.ceil(nx / f))
    pad = lambda a: np.pad(a, ((0, cy * f - ny), (0, cx * f - nx)))
    kv = pad(np.where(known, values, 0.0)).reshape(cy, f, cx, f).sum((1, 3))
    kn = pad(known.astype(float)).reshape(cy, f, cx, f).sum((1, 3))
    K = kn > 0
    if not K.any():
        return np.zeros_like(values)
    v = np.where(K, kv / np.maximum(kn, 1), 0.0)
    n = cy * cx
    idx = np.arange(n).reshape(cy, cx)
    rows, cols, data = [], [], []
    for dy, dx in ((0, 1), (1, 0)):
        a = idx[:cy - dy, :cx - dx].ravel(); b = idx[dy:, dx:].ravel()
        rows += [a, b, a, b]; cols += [a, b, b, a]
        data += [np.ones(a.size), np.ones(a.size), -np.ones(a.size), -np.ones(a.size)]
    Lap = sparse.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    k = K.ravel()
    D = sparse.diags(k.astype(float))
    A = sparse.diags((~k).astype(float)) @ Lap + D
    rhs = np.where(k, v.ravel(), 0.0)
    sol = spsolve(A.tocsc(), rhs).reshape(cy, cx)
    yy = (np.arange(ny) + 0.5) / f - 0.5; xx = (np.arange(nx) + 0.5) / f - 0.5
    Y, X = np.meshgrid(yy, xx, indexing="ij")
    return ndi.map_coordinates(sol, [Y, X], order=1, mode="nearest")


def _profile(arr, sel, nx):
    """Column-wise mean of `arr` over the pixels `sel` (one AFM line covers 1-2 grid rows):
    returns (values[nx], present[nx])."""
    rr, cc = np.nonzero(sel)
    n = np.bincount(cc, minlength=nx)
    v = np.bincount(cc, arr[rr, cc], minlength=nx) / np.maximum(n, 1)
    return v, n > 0


def _smooth1d(v, present, s):
    """Normalized 1-D Gaussian smoothing over the present samples."""
    num = ndi.gaussian_filter1d(np.where(present, v, 0.0), s, mode="constant")
    den = ndi.gaussian_filter1d(present.astype(float), s, mode="constant")
    return np.where(den > 1e-6, num / np.maximum(den, 1e-12), 0.0)


def _line_gain(bsd, afm, measured, line_id, pixel, highpass_um=4.0):
    """Gain from high-passed profiles along each measured line (robust to BSD low-frequency drift)."""
    num = den = 0.0
    s = SIGMA_PER_WAVELENGTH * highpass_um / pixel
    nx = bsd.shape[1]
    for k in np.unique(line_id[measured]):
        sel = measured & (line_id == k)
        a, pr = _profile(afm, sel, nx)
        if pr.sum() < 20:
            continue
        b, _ = _profile(bsd, sel, nx)
        a = (a - _smooth1d(a, pr, s))[pr]; b = (b - _smooth1d(b, pr, s))[pr]
        num += a @ b; den += b @ b
    return num / den if den > 0 else float("nan")


def fuse_sparse_afm(bsd_height: np.ndarray | None, afm_height: np.ndarray, measured: np.ndarray, pixel: float, *,
                    gain: float | None = None, prior_gain: float = 1.0, line_id: np.ndarray | None = None,
                    smooth_um: float = 0.2, free_line_offsets: bool = False) -> dict:
    """Fuse BSD height (dense, relative, drifts at low spatial frequency) with sparse AFM heights.

    bsd_height   uncalibrated BSD height on the grid (None: AFM-only interpolation baseline)
    afm_height   AFM height on the same grid (only `measured` pixels are used)
    measured     boolean mask of the AFM pixels kept (e.g. a few scan lines)
    gain         BSD slope gain; None = estimate from high-passed profiles along the measured lines
                 (needs `line_id`, an int map of line numbers), falling back to `prior_gain`
    free_line_offsets  if True each measured line's mean residual is discarded (lines acquired
                 without a common z reference); only along-line shape is then used
    Method: weighted Poisson solve with sparse height constraints, which for fixed slopes reduces to
    fused = gain * bsd + c, where c is the harmonic (membrane) interpolant of the residual
    AFM - gain * bsd at the measured pixels (smoothed along the line over `smooth_um`).
    Returns {"height": fused (um), "gain": gain used, "gain_source": ..., "correction": c}.
    """
    if bsd_height is None:
        base, g, gsrc = np.zeros_like(afm_height), 0.0, "afm-only"
    else:
        base = np.nan_to_num(bsd_height)
        g, gsrc = gain, "given"
        if g is None:
            g = _line_gain(base, afm_height, measured, line_id, pixel) if (line_id is not None and measured.any()) else float("nan")
            gsrc = "lines (high-passed profiles)"
            if not np.isfinite(g):
                g, gsrc = prior_gain, "prior"
    res = np.where(measured, afm_height - g * base, 0.0)
    if line_id is not None and measured.any():
        s = max(smooth_um / pixel, 0.5)
        nx = res.shape[1]
        for k in np.unique(line_id[measured]):
            sel = measured & (line_id == k)
            v, pr = _profile(res, sel, nx)
            if free_line_offsets:
                v = np.where(pr, v - v[pr].mean(), 0.0)
            vs = _smooth1d(v, pr, s)
            rr, cc = np.nonzero(sel)
            res[rr, cc] = vs[cc]
    c = _harmonic_fill(res, measured) if measured.any() else np.zeros_like(base)
    return {"height": g * base + c, "gain": float(g), "gain_source": gsrc, "correction": c}


def _plane_free_rms(e, sel):
    ny, nx = sel.shape
    yy, xx = np.nonzero(sel)
    X = np.c_[np.ones(yy.size), xx, yy]
    c, *_ = np.linalg.lstsq(X, e[sel], rcond=None)
    return _rms(e[sel] - X @ c)


def choose_lines(n: int, rows: np.ndarray, placement: str, *, rng=None, row_score: dict | None = None) -> list:
    """Pick n AFM scan lines (row indices) from the available `rows` (sorted ints).
    uniform: evenly spaced; random: uniform random without replacement; sigma: greedy on
    `row_score` (row -> predicted BSD error), excluding +-span/(2n) around each chosen row."""
    rows = np.asarray(sorted(rows))
    if n <= 0:
        return []
    if placement == "uniform":
        pos = rows[0] + (np.arange(n) + 0.5) / n * (rows[-1] - rows[0])
        return sorted({int(rows[np.argmin(np.abs(rows - p))]) for p in pos})
    if placement == "random":
        rng = rng or np.random.default_rng(0)
        return sorted(rng.choice(rows, size=min(n, rows.size), replace=False).tolist())
    if placement == "sigma":
        sc = np.array([row_score.get(int(r_), 0.0) for r_ in rows])
        excl = max(1, int((rows[-1] - rows[0]) / (2 * n)))
        chosen = []
        avail = np.ones(rows.size, bool)
        while len(chosen) < n and avail.any():
            i = int(np.argmax(np.where(avail, sc, -np.inf)))
            chosen.append(int(rows[i]))
            avail &= np.abs(rows - rows[i]) > excl
        return sorted(chosen)
    raise ValueError(placement)


def fusion_curve(sample: str, field: str, *, which: str = "afm", n_lines=(0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64),
                 placements=("uniform", "random", "sigma"), n_random: int = 3, leak_correction: bool | None = None,
                 sigma_map: np.ndarray | None = None, prior_gain: float | None = None, bands=BAND_EDGES_UM,
                 free_line_offsets: bool = False, afm_only: bool = True, seed: int = 0,
                 exclude: np.ndarray | None = None) -> dict:
    """Retrospective sparse-AFM simulation: keep N real AFM scan lines, fuse with the BSD height,
    and score the fused map against the held-back AFM (all valid overlap pixels more than one AFM
    line away from a kept line). Error = rms after removing a best plane (offset and tilt are
    leveling conventions of the AFM reference) and per band. AFM time = N x line period (metadata).

    sigma_map   per-pixel predicted BSD error used by placement "sigma" (BSD-only; for an honest
                test it should come from a model not fitted on this field's AFM)
    prior_gain  gain used when N = 0 (default: Lambertian prior 1/K, i.e. no AFM on this sample)
    exclude     boolean map on the BSD grid removed from the AFM data before anything is done: kept
                lines carry no AFM there and it is not scored (e.g. a field's single dominant feature,
                to measure the value of fusion on the ground around it)
    Returns {"line_period_s", "n_lines", "results": {placement: [{n, time_s, rms_nm, band, gain}...]},
             "afm_only": {...}, "bsd_only_prior": ..., "full_frame_time_s"}."""
    from fimi.bsd import load_field, vendor_prior_gain
    leak = default_leak_correction(sample, field) if leak_correction is None else bool(leak_correction)
    r = _reconstruct(sample, field, leak)
    px = float(r.pixel_size_um[0])
    afm, _, valid = afm_on_grid(sample, field, which)
    if exclude is not None:
        valid = valid & ~exclude
    rows_map = afm_row_map(sample, field, which)
    if prior_gain is None:
        prior_gain = vendor_prior_gain(load_field(sample, field))["gain_1_over_K"]
    sl = _bbox(valid, 4)
    A, V, H, RM = afm[sl], valid[sl], r.height[sl], rows_map[sl]
    H = np.where(np.isfinite(H), H, 0.0)
    S = None if sigma_map is None else sigma_map[sl]
    lid = np.where(np.isfinite(RM), np.rint(RM), -1).astype(int)
    avail = np.unique(lid[V])
    avail = avail[avail >= 0]
    period = line_period_s(sample, field, which)
    row_score = None
    if S is not None:
        row_score = {int(k): float(np.nanmean(S[V & (lid == k)])) for k in avail if (V & (lid == k)).sum() > 10}
    names = band_names(bands)

    def evaluate(fused, kept):
        near = np.zeros_like(V)
        for k in kept:
            near |= np.abs(RM - k) <= 1.5
        ev = V & ~near & np.isfinite(fused)
        e = np.where(ev, A - fused, 0.0)
        bb = band_split(e, ev, px, bands)
        band = {}
        for b in names:
            x = bb[b][ev]; x = x[np.isfinite(x)]
            band[b] = _rms(x - x.mean()) * 1e3 if x.size else float("nan")
        return _plane_free_rms(e, ev) * 1e3, band, int(ev.sum())

    out = {"sample": sample, "field": field, "which": which, "line_period_s": period, "leak_correction": leak,
           "n_available_lines": int(avail.size), "full_frame_time_s": float(period * avail.size), "prior_gain": prior_gain,
           "excluded_pixels": int(exclude.sum()) if exclude is not None else 0,
           "error_definition": "rms of AFM - fused over held-back valid overlap pixels (>1.5 AFM lines from a kept line), "
                               "after removing a best-fit plane; per band: rms of the band-passed error",
           "results": {}, "afm_only": {}}
    rng = np.random.default_rng(seed)
    for pl in placements:
        reps = n_random if pl == "random" else 1
        rows_out = []
        for n in n_lines:
            if pl == "sigma" and row_score is None:
                continue
            vals = []
            for rep in range(reps):
                kept = choose_lines(n, avail, pl, rng=rng, row_score=row_score)
                meas = V & np.isin(lid, kept)
                fu = fuse_sparse_afm(H, A, meas, px, gain=None if n > 0 else prior_gain, prior_gain=prior_gain,
                                     line_id=lid, free_line_offsets=free_line_offsets)
                rm, band, nev = evaluate(fu["height"], kept)
                vals.append((rm, band, fu["gain"], kept))
            rows_out.append({"n": int(n), "time_s": float(n * period), "rms_nm": float(np.mean([v[0] for v in vals])),
                             "rms_nm_std": float(np.std([v[0] for v in vals])),
                             "band": {b: float(np.mean([v[1][b] for v in vals])) for b in names},
                             "gain": float(np.mean([v[2] for v in vals])), "lines": vals[0][3] if reps == 1 else None})
        out["results"][pl] = rows_out
    if afm_only:
        rows_out = []
        for n in [n for n in n_lines if n > 0]:
            kept = choose_lines(n, avail, "uniform")
            meas = V & np.isin(lid, kept)
            fu = fuse_sparse_afm(None, A, meas, px, line_id=lid, free_line_offsets=free_line_offsets)
            rm, band, nev = evaluate(fu["height"], kept)
            rows_out.append({"n": int(n), "time_s": float(n * period), "rms_nm": rm, "band": band})
        out["afm_only"]["uniform"] = rows_out
    return out


FUSION_MIN_BENEFIT = 1.15   # fused lines must beat the same lines alone by >= 15 % rms to count as a benefit

# Independent re-implementations of the fusion test that disagree with fusion_curve. The planner gates on
# the smaller of the two benefits, so a fusion recommendation never rests on one implementation alone.
FUSION_INDEPENDENT_CHECKS = {
    "brass/main": {"median_ratio": 1.0,
                   "source": "docs/findings/verification.md row 39 (scripts/verify/v_fusion.py, outputs/verify/fusion.json "
                             "no_pit / no_pit_valid): pit excluded, AFM-only / fused = 0.97-1.13 for N 2-16 "
                             "(N 6: 7.2 vs 7.3 nm). Truth on the AFM's native grid, per-column linear interpolation."},
}


def fusion_benefit(curve, afm_only, n_range=(3, 16)) -> dict:
    """Measured value of fusing N lines with the BSD over the same N lines alone, for N in n_range:
    ratio = rms(AFM lines only) / rms(fused) per N, its median, and whether it reaches FUSION_MIN_BENEFIT."""
    ao = {n: e for n, _, e in afm_only}
    rat = {int(n): float(ao[n] / e) for n, _, e in curve if n_range[0] <= n <= n_range[1] and n in ao and e > 0}
    med = float(np.median(list(rat.values()))) if rat else float("nan")
    return {"ratio_afm_only_over_fused": rat, "median_ratio": med, "n_range": list(n_range),
            "beneficial": bool(np.isfinite(med) and med >= FUSION_MIN_BENEFIT), "threshold": FUSION_MIN_BENEFIT}


def fusion_lookup(sample: str, field: str, *, placement: str = "uniform", target_rms_nm: float | None = None,
                  variant: str = "without_dominant_feature") -> dict:
    """Precomputed fusion curve (outputs/task2/summary.json, written by scripts/run_task2.py) for a
    planner: {"curve": [(n_lines, afm_time_s, rms_nm)], "afm_only": [...], "line_period_s",
    "full_frame_time_s", "benefit" (fusion_benefit), "variant", "dominant_feature", and, if
    target_rms_nm is given, "n_lines_needed" / "time_s_needed" (the smallest N on the curve reaching
    the target with BSD fusion, and with AFM lines alone; None if not reached)}.

    variant "without_dominant_feature" (default, for planning on ordinary ground): the curve measured
    with the field's single dominant feature (brass pit, polymer-broad raised region, polymer-fine tall
    particles) removed from the AFM; "all": the curve over the whole AFM overlap. Run fusion_curve()
    for other settings. For the default variant "benefit" is the smaller of this curve's benefit and any
    FUSION_INDEPENDENT_CHECKS entry (brass: the independent check finds none)."""
    d = _summary().get("q6_fusion", {}).get(f"{sample}/{field}")
    if d is None:
        raise CalibrationMissing(f"no fusion curve for {sample}/{field} in {OUT / 'summary.json'}; run scripts/run_task2.py --only q6")
    dom = d.get("dominant_feature_excluded")
    if variant == "without_dominant_feature":
        if dom is None:
            raise CalibrationMissing(f"no dominant-feature-excluded fusion curve for {sample}/{field}; rerun scripts/run_task2.py --only q6")
        src = dom
        placement = "uniform"
    elif variant == "all":
        src = d
    else:
        raise ValueError(variant)
    curve = [(x["n"], x["time_s"], x["rms_nm"]) for x in src["results"][placement]]
    afm = [(x["n"], x["time_s"], x["rms_nm"]) for x in src["afm_only"]["uniform"]]
    ben = fusion_benefit(curve, afm)
    ext = FUSION_INDEPENDENT_CHECKS.get(f"{sample}/{field}") if variant == "without_dominant_feature" else None
    if ext is not None:
        ben = dict(ben, median_ratio_task2=ben["median_ratio"], independent_check=ext,
                   median_ratio=float(min(ben["median_ratio"], ext["median_ratio"])))
        ben["beneficial"] = bool(ben["median_ratio"] >= FUSION_MIN_BENEFIT)
        ben["note"] = (f"task2 measures {ben['median_ratio_task2']:.2f}x, an independent implementation "
                       f"{ext['median_ratio']:.2f}x; the smaller is used")
    out = {"curve": curve, "afm_only": afm, "line_period_s": d["line_period_s"], "full_frame_time_s": d["full_frame_time_s"],
           "error_definition": d["error_definition"], "variant": variant,
           "dominant_feature": (dom or {}).get("feature"), "benefit": ben,
           "benefit_all": fusion_benefit([(x["n"], x["time_s"], x["rms_nm"]) for x in d["results"]["uniform"]],
                                         [(x["n"], x["time_s"], x["rms_nm"]) for x in d["afm_only"]["uniform"]])}
    if target_rms_nm is not None:
        first = lambda c: next(((n, t) for n, t, e in c if e <= target_rms_nm), (None, None))
        out["n_lines_needed"], out["time_s_needed"] = first(curve)
        out["n_lines_needed_afm_only"], out["time_s_needed_afm_only"] = first(afm)
    return out
