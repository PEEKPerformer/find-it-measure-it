"""Four-quadrant backscatter (BSD) model: composition vs slope, geometry, height-from-quadrants.

Conventions (read these before using any output)
------------------------------------------------
Grid      Every array lives on the field's SE/BSD raster (row 0 = first scan line, the upper edge
          of the displayed image). Use ``result.grid`` (a `fimi.io.Channel`) with
          `fimi.io.resample` to move other channels onto it.
Axes      x = column index, increasing to the right; y = row index, increasing DOWN the image.
          For the brass and polymer fields the stage Y also increases with row (extent y0 < y1),
          so +y is +stage-Y. ``pixel_size_um`` is (dx, dy), both positive.
Slopes    ``slope_x = dh/dx``, ``slope_y = dh/dy`` (dimensionless, y down). They are
          "uncalibrated": slope = gain * (detector response), with ``gain`` = 1 by default,
          where the response is the gain-balanced fractional quadrant asymmetry (for an ideal
          pair, minus the normalized difference (S_a - S_b) / (S_a + S_b - 2*offset)).
Heights   um * gain (uncalibrated). Mean removed. A later stage fits one gain (or one per
          material) against AFM with `fit_gain`; a negative fitted gain means the polarity below
          is wrong.
Azimuths  Detector azimuths are reported in degrees counter-clockwise from image +x with image-UP
          positive (the usual math convention as the image is displayed), i.e. 45 = up-right.
Polarity  Physics convention used throughout: a facet whose surface normal tilts toward a
          quadrant's azimuth is brighter in that quadrant (BSE emission peaks around the local
          normal). The data fix each quadrant's azimuth only up to a common 180 deg rotation
          (equivalently: bump vs pit). We break the tie with the vendor's own azimuth table
          (``NW 45, NE 225, SW 135, SE 315`` in the saved pipeline parameters) read in the
          convention above. This is an assumption until AFM confirms the sign of one feature.

Main entry point::

    from fimi.bsd import reconstruct, fit_gain
    r = reconstruct("brass", "main")          # BSDResult
    r.height, r.slope_x, r.slope_y, r.curl, r.flags, r.composition, r.attribution
    g = fit_gain(r, afm_on_bsd_grid)          # later stage, after registration

The forward model used everywhere (also by the synthetic tests)::

    S_i = offset + G_i * C(x, y) * (1 + K * n_h . u_i)      i in {nw, ne, sw, se}

with C the composition-like yield, n_h = -(dh/dx, dh/dy) the horizontal part of the unit
normal (small-slope limit), u_i the unit azimuth vector of quadrant i in image (x right,
y down) coordinates, G_i a per-quadrant gain and K the detector's slope sensitivity.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field, replace
from typing import Any

import json
import numpy as np
from scipy import fft as sfft
from scipy import linalg, ndimage as ndi
from scipy.sparse.linalg import LinearOperator, cg

QUADRANTS = ("nw", "ne", "sw", "se")

# Per-field channel names (vendor products differ between the brass and polymer exports).
FIELDS = {
    ("brass", "main"): dict(comp="bsd_comp", height="bsd_height", se="se"),
    ("polymer", "fine"): dict(comp="bsd_composition", height="bsd_height_shape_from_shading", se="sem_se_7p5kV"),
    ("polymer", "broad"): dict(comp="bsd_composition", height="bsd_height", se="sem_se"),
}

# Vendor "Shape From Shading Height" parameters, identical in all three saved pipelines.
VENDOR_AZIMUTH_DEG = {"nw": 45.0, "ne": 225.0, "sw": 135.0, "se": 315.0}
# Literal reading of the labels with image-up = north (what one would assume without checking).
LABEL_AZIMUTH_DEG = {"ne": 45.0, "nw": 135.0, "sw": 225.0, "se": 315.0}
VENDOR_SIGNAL_OFFSET = 0.048

# validity flags (bit values); HARD flags get weight 0 in the Poisson solve, SOFT a reduced weight
FLAG_NAN = 1            # a quadrant is NaN (start of frame)
FLAG_SPIKE = 2          # all four quadrants far above their neighborhood (frame-start transient)
FLAG_SATURATED = 4      # a quadrant at the top/bottom of the stored range
FLAG_LOW_SIGNAL = 8     # composition-like signal far below the field (deep/dark feature)
FLAG_STEEP = 16         # asymmetry outside the small-slope linear regime
FLAG_SHADOW = 32        # halo of low-signal/steep features with strong asymmetry (shadowing)
FLAG_HIGH_CURL = 64     # slope field locally non-integrable beyond the noise level
FLAG_COMP_EDGE = 128    # strong composition-like edge: false-slope risk
FLAG_MODEL = 256        # pair sums disagree (quadrupole mode): four-quadrant model violated
FLAG_SCANLINE = 512     # scan line whose level jumps (frame start, charging, beam instability)
FLAG_NAMES = {FLAG_NAN: "nan", FLAG_SPIKE: "spike", FLAG_SATURATED: "saturated",
              FLAG_LOW_SIGNAL: "low_signal", FLAG_STEEP: "steep", FLAG_SHADOW: "shadow",
              FLAG_HIGH_CURL: "high_curl", FLAG_COMP_EDGE: "composition_edge",
              FLAG_MODEL: "quadrupole_residual", FLAG_SCANLINE: "scanline"}
HARD_FLAGS = FLAG_NAN | FLAG_SPIKE | FLAG_SATURATED | FLAG_LOW_SIGNAL | FLAG_STEEP | FLAG_SHADOW
SOFT_FLAGS = FLAG_HIGH_CURL | FLAG_COMP_EDGE | FLAG_MODEL | FLAG_SCANLINE


# ----------------------------------------------------------------------------- data access

@dataclass
class FieldData:
    sample: str
    field: str
    quadrants: np.ndarray            # (4, ny, nx) in QUADRANTS order, NaN preserved
    vendor_comp: np.ndarray | None
    vendor_height: np.ndarray | None
    se: np.ndarray | None
    pixel_size_um: tuple[float, float]
    grid: Any                        # fimi.io.Channel of bsd_nw (shares the SE/BSD raster)
    vendor_params: dict = dc_field(default_factory=dict)
    beam_kv: float | None = None
    working_distance_mm: float | None = None


def _vendor_pipeline(meta: dict) -> tuple[dict, float | None, float | None]:
    fi = meta.get("frame_attributes", {}).get("FRAME_INFO") or meta.get("source_frame_info") or {}
    params: dict = {}
    for c in json.loads(fi.get("pipeline_string", '{"components": []}')).get("components", []):
        cc = json.loads(c)
        params[cc["componentName"]] = cc.get("componentParameters", {})
    raw = fi.get("meta_data_raw_0", {})
    kv = raw.get("beamVoltage")
    return params, (kv / 1000.0 if kv else None), raw.get("workingDistance")


def load_field(sample, field: str) -> FieldData:
    """Quadrants + vendor products of one BSD field. `sample` is a name or a loaded Sample."""
    from fimi.io import load_sample
    s = load_sample(sample) if isinstance(sample, str) else sample
    names = FIELDS[(s.name, field)]
    ch = s.in_field(field)
    q = np.stack([np.asarray(ch[f"bsd_{n}"].data, dtype=np.float64) for n in QUADRANTS])
    grid = ch["bsd_nw"]
    dx, dy = (abs(v) for v in grid.pixel_size)
    get = lambda k: np.asarray(ch[names[k]].data, dtype=np.float64) if names[k] in ch else None
    params, kv, wd = _vendor_pipeline(ch[names["height"]].meta)
    return FieldData(s.name, field, q, get("comp"), get("height"), get("se"), (dx, dy), grid, params, kv, wd)


# ----------------------------------------------------------------------------- small helpers

def _robust_sigma(a) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(1.4826 * np.median(np.abs(a - np.median(a)))) if a.size else float("nan")


def noise_sigma(a: np.ndarray) -> dict:
    """White-noise sigma from neighbor differences (robust; texture adds little at these SNRs)."""
    ok = np.isfinite(a)
    dh = (a[:, 1:] - a[:, :-1])[ok[:, 1:] & ok[:, :-1]]
    dv = (a[1:] - a[:-1])[ok[1:] & ok[:-1]]
    return {"horizontal": _robust_sigma(dh) / np.sqrt(2), "vertical": _robust_sigma(dv) / np.sqrt(2)}


def _fill(a: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Replace bad pixels by the nearest good pixel (keeps filters finite)."""
    if not bad.any():
        return a
    idx = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def _gsmooth(a, sigma):
    return ndi.gaussian_filter(a, sigma) if sigma and sigma > 0 else a


def _azimuth_vec(deg: float) -> np.ndarray:
    """Unit vector in image (x right, y down) coordinates for an azimuth measured CCW, image-up."""
    t = np.radians(deg)
    return np.array([np.cos(t), -np.sin(t)])


def _vec_azimuth(v) -> float:
    return float(np.degrees(np.arctan2(-v[1], v[0])) % 360.0)


def remove_poly(h: np.ndarray, mask: np.ndarray | None = None, deg: int = 2) -> np.ndarray:
    """Subtract the least-squares 2-D polynomial of total degree `deg` (fitted on `mask`)."""
    ny, nx = h.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    xx = xx / nx - 0.5; yy = yy / ny - 0.5
    m = np.isfinite(h) if mask is None else (mask & np.isfinite(h))
    cols = [xx ** i * yy ** j for i in range(deg + 1) for j in range(deg + 1 - i)]
    c, *_ = np.linalg.lstsq(np.stack([t[m] for t in cols], 1), h[m], rcond=None)
    return h - sum(ci * t for ci, t in zip(c, cols))


def remove_plane(h: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    ny, nx = h.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    m = np.isfinite(h) if mask is None else (mask & np.isfinite(h))
    A = np.c_[xx[m], yy[m], np.ones(m.sum())]
    c, *_ = np.linalg.lstsq(A, h[m], rcond=None)
    return h - (c[0] * xx + c[1] * yy + c[2])


# ----------------------------------------------------------------------------- signal model

@dataclass
class QuadrantModel:
    offset: float
    medians: np.ndarray              # per-quadrant field median (raw signal units)
    norm: np.ndarray                 # (4, ny, nx) offset-corrected, gain-balanced: (S - o) / (med - o)
    composition: np.ndarray          # mean of the raw quadrants (== vendor composition channel)
    contrast: np.ndarray             # common-mode fractional contrast: mean(norm) - 1
    frac: np.ndarray                 # (4, ny, nx) r_i = norm_i / mean(norm) - 1 (slope-like residuals)
    modes: dict                      # orthonormal modes of (norm - 1): common, dipole_a, dipole_b, quadrupole
    noise: dict                      # per-channel noise sigma (raw units) and per-mode sigma
    bad: np.ndarray                  # NaN anywhere


def quadrant_model(q: np.ndarray, offset: float = VENDOR_SIGNAL_OFFSET,
                   pairs=(("nw", "ne"), ("sw", "se")), flat_mask: np.ndarray | None = None) -> QuadrantModel:
    """Composition/slope decomposition of four quadrant images `q` (4, ny, nx), QUADRANTS order.

    norm_i = (S_i - offset) / (median_i - offset) balances quadrant gains assuming the field-mean
    slope is zero (a global tilt is not observable once gains are unknown). The orthonormal
    modes of n = norm - 1 (ordered by `pairs`) are
        common     = (n_a1 + n_a2 + n_b1 + n_b2) / 2      composition-like
        dipole_a   = (n_a1 - n_a2) / sqrt(2)              slope along pair-a axis
        dipole_b   = (n_b1 - n_b2) / sqrt(2)              slope along pair-b axis
        quadrupole = (n_a1 + n_a2 - n_b1 - n_b2) / 2      zero under the model
    so that sum_i n_i^2 = common^2 + dipole_a^2 + dipole_b^2 + quadrupole^2 exactly.
    """
    q = np.asarray(q, float)
    bad = ~np.isfinite(q).all(0)
    ref = np.ones_like(bad) if flat_mask is None else flat_mask
    med = np.array([np.nanmedian(qi[ref & ~bad]) for qi in q])
    qf = np.stack([_fill(qi, bad) for qi in q])
    norm = (qf - offset) / (med - offset)[:, None, None]
    mean = norm.mean(0)
    frac = norm / np.where(np.abs(mean) > 1e-6, mean, 1e-6) - 1.0
    i = {n: k for k, n in enumerate(QUADRANTS)}
    (a1, a2), (b1, b2) = [(i[x], i[y]) for x, y in pairs]
    n = norm - 1.0
    modes = {"common": (n[a1] + n[a2] + n[b1] + n[b2]) / 2,
             "dipole_a": (n[a1] - n[a2]) / np.sqrt(2),
             "dipole_b": (n[b1] - n[b2]) / np.sqrt(2),
             "quadrupole": (n[a1] + n[a2] - n[b1] - n[b2]) / 2}
    noise = {"quadrant_raw": {qn: noise_sigma(np.where(bad, np.nan, q[k]))["vertical"] for k, qn in enumerate(QUADRANTS)},
             "mode": {k: noise_sigma(np.where(bad, np.nan, v))["vertical"] for k, v in modes.items()}}
    comp = np.where(bad, np.nan, q.mean(0))
    return QuadrantModel(offset, med, norm, comp, mean - 1.0, frac, modes, noise, bad)


def gain_offset_regression(q: np.ndarray, flat: np.ndarray, smooth: float = 2.0, nbins: int = 20,
                           min_count: int = 500) -> dict:
    """Per-quadrant S_i = o_i + g_i * mean(S) over flat pixels, fitted to binned medians (bins in
    mean signal) so that a small dark/bright population still sets the slope. With a common dark
    offset o and gains G_i: g_i = G_i / mean(G) and o_i = o (1 - g_i). Ill-conditioned when the
    flat-pixel brightness range (reported) is narrow."""
    bad = ~np.isfinite(q).all(0)
    qs = np.stack([_gsmooth(_fill(qi, bad), smooth) for qi in q])
    m = qs.mean(0)
    sel = flat & ~ndi.binary_dilation(bad, iterations=int(3 * smooth) + 1)
    x = m[sel]
    edges = np.percentile(x, np.linspace(0.2, 99.8, nbins + 1))
    idx = np.digitize(x, edges) - 1
    ok = [b for b in range(nbins) if (idx == b).sum() >= min_count]
    xb = np.array([np.median(x[idx == b]) for b in ok])
    out = {"mean_signal_range_bins": [float(xb.min()), float(xb.max())] if xb.size else None, "n_bins": len(ok)}
    for k, n in enumerate(QUADRANTS):
        y = qs[k][sel]
        yb = np.array([np.median(y[idx == b]) for b in ok])
        if xb.size >= 3:
            g, o = np.polyfit(xb, yb, 1)
            out[n] = {"gain": float(g), "offset": float(o)}
    return out


def photon_transfer_offset(q: np.ndarray, mask: np.ndarray | None = None, nbins: int = 24, min_count: int = 2000) -> dict:
    """Dark-offset estimate per quadrant from noise variance vs local mean (photon-transfer curve).

    var = g * (S - o) for shot-noise-limited signals, so the x-intercept of a straight-line fit
    estimates the offset o. Needs a wide brightness range to be meaningful (report `S_range`).
    """
    bad = ~np.isfinite(q).all(0)
    sel0 = ~ndi.binary_dilation(bad, iterations=3)
    if mask is not None:
        sel0 &= mask
    out = {}
    for k, n in enumerate(QUADRANTS):
        a = _fill(q[k], bad)
        d2 = (2 * a[1:-1] - a[:-2] - a[2:]) / np.sqrt(6)    # vertical 2nd difference: white-noise var preserved
        mloc = ndi.uniform_filter(a, 9)[1:-1]
        s = sel0[1:-1]
        x, v = mloc[s], d2[s] ** 2
        edges = np.percentile(x, np.linspace(0.5, 99.5, nbins + 1))
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            b = (x >= lo) & (x < hi)
            if b.sum() >= min_count:
                xs.append(np.median(x[b]))
                ys.append(np.median(v[b]) / 0.4549)            # median of chi2(1) = 0.4549
        xs, ys = np.array(xs), np.array(ys)
        if xs.size < 3:
            out[n] = None
            continue
        g, c = np.polyfit(xs, ys, 1)
        out[n] = {"slope": float(g), "intercept": float(c), "offset": float(-c / g) if g > 0 else float("nan"),
                  "S_range": [float(xs.min()), float(xs.max())], "n_bins": int(xs.size)}
    return out


# ----------------------------------------------------------------------------- geometry

@dataclass
class Geometry:
    """Linear estimator slope = M @ r (r = fractional quadrant residuals), plus its reading."""
    M: np.ndarray                    # (2, 4): rows -> (slope_x, slope_y) in image axes (y down)
    azimuth_deg: dict                # per quadrant, CCW from image +x, image-up positive
    weight: dict                     # |m_i| relative to the canonical 1/2
    pairs: tuple                     # opposite pairs found
    source: str                      # "data" | "vendor" | "labels" | "custom"
    curl_fraction: float | None = None   # curl energy / (curl + div) energy of M r at `sigma`
    sigma: float | None = None
    second_eigenvalue: float | None = None
    rotation_deg: float | None = None    # mean rotation of the fitted azimuths vs vendor table
    pairing_curl_fraction: dict | None = None   # best curl fraction for each of the 3 pairings
    axis_angle_deg: float | None = None  # angle from pair-A axis to pair-B axis (90 = orthogonal)

    def as_dict(self):
        d = {k: getattr(self, k) for k in ("azimuth_deg", "weight", "pairs", "source", "curl_fraction",
                                            "sigma", "second_eigenvalue", "rotation_deg",
                                            "pairing_curl_fraction", "axis_angle_deg")}
        d["M"] = self.M.tolist()
        return d


def geometry_from_azimuths(az: dict, source: str = "custom", K: float = 1.0) -> Geometry:
    """Canonical least-squares estimator for unit-response quadrants at azimuths `az`.

    Forward model r_i = -K u_i . grad h  ->  grad h = -(1/K) (U U^T)^-1 U r.
    """
    U = np.stack([_azimuth_vec(az[n]) for n in QUADRANTS], axis=1)       # (2, 4)
    M = -np.linalg.solve(U @ U.T, U) / K
    pairs = _pairs_from_vectors(U.T)
    return Geometry(M, {n: float(az[n] % 360) for n in QUADRANTS}, {n: 1.0 for n in QUADRANTS}, pairs, source)


def _pairs_from_vectors(V) -> tuple:
    """Two most anti-parallel quadrant pairs."""
    V = np.asarray(V, float)
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    best, bestscore = None, 9.0
    for p in PAIRINGS:
        i = {n: k for k, n in enumerate(QUADRANTS)}
        sc = sum(V[i[a]] @ V[i[b]] for a, b in p)
        if sc < bestscore:
            best, bestscore = p, sc
    return best


def _derivs(frac: np.ndarray, sigma: float):
    dX = np.stack([ndi.gaussian_filter(r, sigma, order=(0, 1)) for r in frac])
    dY = np.stack([ndi.gaussian_filter(r, sigma, order=(1, 0)) for r in frac])
    return dX, dY


def _curl_div_rows(dX, dY, mask):
    """Rows of the linear maps mu -> curl, mu -> div for G = sum_i m_i r_i, mu = (m_0x, m_0y, ...)."""
    n = int(mask.sum())
    cv = np.empty((8, n)); dv = np.empty((8, n))
    for i in range(4):
        cv[2 * i] = -dY[i][mask]; cv[2 * i + 1] = dX[i][mask]     # curl = dGy/dx - dGx/dy (y down)
        dv[2 * i] = dX[i][mask]; dv[2 * i + 1] = dY[i][mask]
    return cv, dv


def curl_gram(frac: np.ndarray, mask: np.ndarray, sigma: float = 4.0, derivs=None) -> tuple[np.ndarray, np.ndarray]:
    """8x8 Gram matrices (curl, divergence) of G = sum_i m_i r_i over `mask`, Gaussian
    derivatives at `sigma` px; curl energy of any M is mu^T C mu with mu = M.T.ravel()."""
    dX, dY = derivs if derivs is not None else _derivs(frac, sigma)
    cv, dv = _curl_div_rows(dX, dY, mask)
    return cv @ cv.T, dv @ dv.T


def curl_fraction(M: np.ndarray, frac: np.ndarray | None = None, mask: np.ndarray | None = None, sigma: float = 4.0,
                  derivs=None, gram=None) -> float:
    """Fraction of the gradient energy of G = M r that is rotational (0 = perfectly integrable,
    about 0.5 for a random field)."""
    C, D = gram if gram is not None else curl_gram(frac, mask, sigma, derivs)
    mu = np.asarray(M).T.reshape(-1)
    c, d = mu @ C @ mu, mu @ D @ mu
    return float(c / (c + d))


PAIRINGS = ((("nw", "ne"), ("sw", "se")), (("nw", "se"), ("ne", "sw")), (("nw", "sw"), ("ne", "se")))


def _fit_pairs(C, D, pairs):
    """Generalized eigenproblem for G = v_A (r_a1 - r_a2)/2 + v_B (r_b1 - r_b2)/2."""
    i = {n: k for k, n in enumerate(QUADRANTS)}
    P = np.zeros((8, 4))
    for j, (a, b) in enumerate(pairs):
        for c in range(2):
            P[2 * i[a] + c, 2 * j + c] = 0.5
            P[2 * i[b] + c, 2 * j + c] = -0.5
    w, V = linalg.eigh(P.T @ C @ P, P.T @ (C + D) @ P)
    return w, V, P


def estimate_geometry(frac: np.ndarray, mask: np.ndarray, sigma: float = 4.0, derivs=None,
                      reference: dict = VENDOR_AZIMUTH_DEG, gram=None, pairs=None) -> Geometry:
    """Data-driven detector geometry: the slope estimator whose output is most nearly curl-free.

    Model: slope = v_A (r_a1 - r_a2)/2 + v_B (r_b1 - r_b2)/2 for two opposite quadrant pairs, with
    free 2-vectors v_A, v_B (pair axis directions and gains). We minimize
    curl energy / (curl + divergence energy) (a generalized eigenproblem). An integrable field
    stays integrable only under isotropic scaling, so the minimizer fixes both axis directions,
    their relative gain and the handedness; only the overall sign (a common 180 deg rotation =
    bump vs pit) is free and is set by aligning with `reference` (vendor table, module docstring).
    With `pairs=None` all three pairings are tried and the most integrable one is kept; the
    eigenvalues of all three are stored in `pairing_curl_fraction`.
    """
    C, D = gram if gram is not None else curl_gram(frac, mask, sigma, derivs)
    fits = {p: _fit_pairs(C, D, p) for p in (PAIRINGS if pairs is None else (pairs,))}
    best = min(fits, key=lambda p: fits[p][0][0])
    w, V, P = fits[best]
    mvec = (P @ V[:, 0]).reshape(4, 2)                      # row i = m_i (image x, y-down)
    mvec *= 0.5 / np.sqrt(np.mean(np.sum(mvec ** 2, 1)))   # canonical: m_i = -u_i / 2
    ref = np.stack([_azimuth_vec(reference[n]) for n in QUADRANTS])
    if np.sum(mvec * ref) > 0:                              # want m_i ~ -u_i(reference)
        mvec = -mvec
    az = {n: _vec_azimuth(-mvec[k]) for k, n in enumerate(QUADRANTS)}
    wt = {n: float(np.linalg.norm(mvec[k]) / 0.5) for k, n in enumerate(QUADRANTS)}
    rot = np.degrees(np.angle(np.mean([np.exp(1j * np.radians(az[n] - reference[n])) for n in QUADRANTS])))
    g = Geometry(mvec.T.copy(), az, wt, best, "data", float(w[0]), sigma, float(w[1]), float(rot))
    g.pairing_curl_fraction = {"/".join("-".join(x) for x in p): float(fits[p][0][0]) for p in fits}
    (a1, _), (b1, _) = best
    g.axis_angle_deg = float((az[b1] - az[a1]) % 360)
    return g


def rotation_scan(base: Geometry, gram, angles=np.arange(0, 360, 1.0)) -> dict:
    """Curl fraction of R(theta) M r (all azimuths rotated by theta, CCW as displayed) and of
    R(theta) F M r (mirrored, F flips image y) versus theta. An integrable assignment has a sharp
    minimum at theta = 0 and 180 (the bump/pit ambiguity) and the mirrored family stays high."""
    out = {"angles": np.asarray(angles, float), "proper": [], "mirrored": []}
    F = np.diag([1.0, -1.0])
    for t in np.radians(angles):
        R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])   # CCW as displayed (y down)
        out["proper"].append(curl_fraction(R @ base.M, gram=gram))
        out["mirrored"].append(curl_fraction(R @ F @ base.M, gram=gram))
    out["proper"] = np.array(out["proper"]); out["mirrored"] = np.array(out["mirrored"])
    return out


# ----------------------------------------------------------------------------- slopes

def slopes_from_quadrants(q_or_model, geometry: Geometry, gain: float = 1.0, offset: float = VENDOR_SIGNAL_OFFSET):
    """(slope_x, slope_y) = gain * M r, dimensionless dh/dx, dh/dy (x right, y down).

    `q_or_model` is the (4, ny, nx) quadrant stack or a QuadrantModel. With gain = 1 the slopes
    are in 'uncalibrated' units (fractional quadrant asymmetry)."""
    qm = q_or_model if isinstance(q_or_model, QuadrantModel) else quadrant_model(q_or_model, offset)
    sx = np.tensordot(geometry.M[0], qm.frac, axes=1) * gain
    sy = np.tensordot(geometry.M[1], qm.frac, axes=1) * gain
    return sx, sy


# ----------------------------------------------------------------------------- integration

def integrate_frankot_chellappa(p: np.ndarray, q: np.ndarray, dx: float = 1.0, dy: float = 1.0,
                                mirror: bool = True) -> np.ndarray:
    """Least-squares integrable surface (Frankot & Chellappa 1988) by FFT.

    p = dh/dx (along columns), q = dh/dy (along rows, y down). With `mirror` the gradient field
    is extended antisymmetrically to 2N x 2N (even extension of h), which removes the periodic
    wrap-around artifact. Mean of the result is zero.
    """
    p = np.nan_to_num(np.asarray(p, float)); q = np.nan_to_num(np.asarray(q, float))
    ny, nx = p.shape
    if mirror:
        p = np.block([[p, -p[:, ::-1]], [p[::-1, :], -p[::-1, ::-1]]])
        q = np.block([[q, q[:, ::-1]], [-q[::-1, :], -q[::-1, ::-1]]])
    Ny, Nx = p.shape
    wx = 2 * np.pi * sfft.fftfreq(Nx, d=dx)[None, :]
    wy = 2 * np.pi * sfft.fftfreq(Ny, d=dy)[:, None]
    P, Q = sfft.fft2(p), sfft.fft2(q)
    den = wx ** 2 + wy ** 2
    den[0, 0] = 1.0
    H = (-1j * wx * P - 1j * wy * Q) / den
    H[0, 0] = 0.0
    h = np.real(sfft.ifft2(H))[:ny, :nx]
    return h - h.mean()


def _dct_poisson_inverse(shape, dx, dy, lam):
    ny, nx = shape
    ex = (2 - 2 * np.cos(np.pi * np.arange(nx) / nx)) / dx ** 2
    ey = (2 - 2 * np.cos(np.pi * np.arange(ny) / ny)) / dy ** 2
    eig = ey[:, None] + ex[None, :] + lam
    eig[0, 0] = max(eig[0, 0], 1e-12 + lam)

    def solve(r):
        return sfft.idctn(sfft.dctn(r.reshape(shape), norm="ortho") / eig, norm="ortho")
    return solve


def integrate_poisson(p: np.ndarray, q: np.ndarray, weights: np.ndarray | None = None, dx: float = 1.0,
                      dy: float = 1.0, lam: float = 1e-6, membrane: float = 1e-2, x0: np.ndarray | None = None,
                      rtol: float = 1e-7, maxiter: int = 2000, return_info: bool = False):
    """Weighted, regularized least-squares integration (screened Poisson), solved by CG with an
    exact DCT Poisson preconditioner.

    minimize  sum_edges w_e (D h - g_e)^2 + membrane * (1 - w_e) (D h)^2 + lam' * h^2
    over forward-difference edges, g_e the average of the two pixel slopes. Pixel weights in
    [0, 1] (`weights`, NaN slopes get 0) become edge weights by taking the minimum of the two
    pixels. Weight-0 regions are filled by a membrane (harmonic) interpolant instead of following
    their slopes. `lam` is dimensionless (lam' = lam / dx^2): it suppresses wavelengths longer
    than ~2 pi / sqrt(lam) pixels (1e-6: no practical effect on a 1000 px field; 1e-3: high-pass
    at ~200 px). Mean of the result is zero.
    """
    p = np.asarray(p, float); q = np.asarray(q, float)
    shape = p.shape
    w = np.ones(shape) if weights is None else np.clip(np.asarray(weights, float), 0, 1)
    w = np.where(np.isfinite(p) & np.isfinite(q), w, 0.0)
    p = np.nan_to_num(p); q = np.nan_to_num(q)
    wx = np.minimum(w[:, 1:], w[:, :-1]); wy = np.minimum(w[1:], w[:-1])
    gx = 0.5 * (p[:, 1:] + p[:, :-1]); gy = 0.5 * (q[1:] + q[:-1])
    ox = wx + membrane * (1 - wx); oy = wy + membrane * (1 - wy)       # effective weights
    tx = wx * gx; ty = wy * gy                                          # weighted targets (= ox * shrunk target)
    lamp = lam / dx ** 2

    def Dx(h): return (h[:, 1:] - h[:, :-1]) / dx
    def Dy(h): return (h[1:] - h[:-1]) / dy

    def DxT(e):
        o = np.zeros(shape); o[:, 1:] += e / dx; o[:, :-1] -= e / dx; return o

    def DyT(e):
        o = np.zeros(shape); o[1:] += e / dy; o[:-1] -= e / dy; return o

    def A(v):
        h = v.reshape(shape)
        return (DxT(ox * Dx(h)) + DyT(oy * Dy(h)) + lamp * h).ravel()

    b = (DxT(tx) + DyT(ty)).ravel()
    pre = _dct_poisson_inverse(shape, dx, dy, lamp)
    n = p.size
    Aop = LinearOperator((n, n), matvec=A, dtype=float)
    Mop = LinearOperator((n, n), matvec=lambda r: pre(r).ravel(), dtype=float)
    if x0 is None:
        x0 = pre(b).ravel()
    it = [0]

    def cb(_):
        it[0] += 1
    h, info = cg(Aop, b, x0=np.asarray(x0, float).ravel(), rtol=rtol, maxiter=maxiter, M=Mop, callback=cb)
    h = h.reshape(shape)
    h -= h.mean()
    if return_info:
        return h, {"cg_info": int(info), "iterations": it[0]}
    return h


def gradient_residual(h: np.ndarray, p: np.ndarray, q: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """|grad h - (p, q)| at pixel centers (central differences), slope units."""
    hy, hx = np.gradient(h, dy, dx)
    return np.hypot(hx - p, hy - q)


def curl_map(p: np.ndarray, q: np.ndarray, dx: float, dy: float, sigma: float = 1.0) -> np.ndarray:
    """curl = dq/dx - dp/dy (1/um x gain), Gaussian derivatives at `sigma` px."""
    return ndi.gaussian_filter(q, sigma, order=(0, 1)) / dx - ndi.gaussian_filter(p, sigma, order=(1, 0)) / dy


def estimate_leak(slope_x: np.ndarray, slope_y: np.ndarray, contrast: np.ndarray, mask: np.ndarray,
                  sigma: float = 8.0) -> dict:
    """Slope component proportional to the composition-like contrast, w (2-vector, slope units per
    unit contrast, image x / y-down), chosen so that (slopes - w * contrast) has the least curl at
    scale `sigma` px (linear least squares; real topography is curl-free, a leak w * c is not).
    Such a leak arises from unequal dark offsets or gains within a quadrant pair, or from charging
    that deflects backscattered electrons. Returns w and the curl fraction before/after."""
    d = lambda a, o: ndi.gaussian_filter(np.nan_to_num(a), sigma, order=o)
    cx, cy = d(contrast, (0, 1)), d(contrast, (1, 0))
    curl0 = d(slope_y, (0, 1)) - d(slope_x, (1, 0))
    div0 = d(slope_x, (0, 1)) + d(slope_y, (1, 0))
    A = np.stack([-cy[mask], cx[mask]], 1)                 # curl of (wx c, wy c) = wy dc/dx - wx dc/dy
    w, *_ = np.linalg.lstsq(A, curl0[mask], rcond=None)
    curl1 = curl0[mask] - A @ w
    div1 = div0[mask] - (w[0] * cx[mask] + w[1] * cy[mask])
    cf = lambda c, v: float((c @ c) / (c @ c + v @ v))
    return {"w": [float(w[0]), float(w[1])], "sigma": sigma, "curl_fraction_before": cf(curl0[mask], div0[mask]),
            "curl_fraction_after": cf(curl1, div1),
            "w_azimuth_deg": _vec_azimuth(w), "w_magnitude": float(np.hypot(*w))}


# ----------------------------------------------------------------------------- validity

def line_noise(contrast: np.ndarray, bad: np.ndarray) -> dict:
    """Scan-line level instability: row means of the vertical second difference of the
    common-mode contrast, in units of what white pixel noise alone would give (horizontal
    neighbor differences, which line offsets do not affect, set the pixel noise)."""
    c = np.where(bad, np.nan, contrast)
    d2 = c[1:-1] - 0.5 * (c[:-2] + c[2:])
    n = np.isfinite(d2).sum(1)
    with np.errstate(invalid="ignore"):
        rm = np.nansum(d2, 1) / np.maximum(n, 1)
    sig_px = noise_sigma(c)["horizontal"]
    expected = sig_px * np.sqrt(1.5 / np.maximum(n, 1))
    z = np.full(contrast.shape[0], np.nan)
    z[1:-1] = np.where(n > 10, rm / expected, np.nan)
    return {"z": z, "ratio": float(_robust_sigma(z)), "pixel_sigma": float(sig_px)}


def validity_mask(q: np.ndarray, qm: QuadrantModel, slope_x, slope_y, curl, dx: float, *,
                  sat_hi: float = 0.95, sat_lo: float = 0.005, low_signal: float = 0.35,
                  steep_frac: float = 0.25, shadow_radius: int = 6, shadow_frac: float = 0.08, shadow_k: float = 6.0,
                  curl_k: float = 5.0, edge_k: float = 8.0, model_k: float = 5.0, spike_k: float = 20.0,
                  scanline_k: float = 6.0, soft_weight: float = 0.3, snr_weighting: bool = True
                  ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per-pixel bit flags (see FLAG_*), Poisson weights, and the thresholds actually used.

    Weights: 0 for HARD flags, `soft_weight` for SOFT flags, times (with `snr_weighting`) the
    inverse slope-noise variance relative to the field median, min(1, (contrast + 1)^2), since
    the slope noise scales as 1 / (S - offset)."""
    flags = np.zeros(q.shape[1:], np.uint16)
    bad = qm.bad
    flags[bad] |= FLAG_NAN
    # spikes: every quadrant far above its 5x5 neighborhood (frame-start transients)
    qf = np.stack([np.where(bad, np.nanmedian(qi), qi) for qi in q])     # median fill: a frame-start
    sig = np.array([qm.noise["quadrant_raw"][n] for n in QUADRANTS])        # transient next to NaNs stays an outlier
    exc = qf - np.stack([ndi.median_filter(a, 5) for a in qf])
    spike = (exc > spike_k * sig[:, None, None]).all(0)
    flags[ndi.binary_dilation(spike, iterations=1)] |= FLAG_SPIKE
    flags[((qf >= sat_hi) | (qf <= sat_lo)).any(0)] |= FLAG_SATURATED
    # low composition-like signal (offset-corrected): slope noise > 1/low_signal x the field's
    low = (qm.contrast + 1.0) < low_signal
    low = ndi.binary_opening(low, iterations=1)
    flags[low] |= FLAG_LOW_SIGNAL
    # asymmetry beyond the small-slope regime (lightly smoothed to keep noise out)
    asym = ndi.gaussian_filter(np.abs(qm.frac).max(0), 1.0)
    steep = asym > steep_frac
    flags[steep] |= FLAG_STEEP
    # shadow halo: next to low/steep features, asymmetry well above this field's typical level
    a_med, a_sig = float(np.median(asym[~bad])), _robust_sigma(asym[~bad])
    thr_shadow = max(shadow_frac, a_med + shadow_k * a_sig)
    near = ndi.binary_dilation(low | steep, iterations=shadow_radius) & ~(low | steep)
    flags[near & (asym > thr_shadow)] |= FLAG_SHADOW
    # non-integrable beyond noise
    c = ndi.gaussian_filter(np.abs(curl), 1.0)
    cs = _robust_sigma(curl[~bad])
    thr_curl = curl_k * cs
    flags[c > thr_curl] |= FLAG_HIGH_CURL
    # composition-like edges: gradient of the common-mode contrast
    gc = ndi.gaussian_gradient_magnitude(qm.contrast, 1.0)
    thr_edge = edge_k * _robust_sigma(gc[~bad]) + np.median(gc[~bad])
    flags[ndi.binary_dilation(gc > thr_edge, iterations=1)] |= FLAG_COMP_EDGE
    # quadrupole residual: pair sums disagree
    qd = ndi.gaussian_filter(qm.modes["quadrupole"], 1.0)
    qd = qd - np.median(qd[~bad])
    thr_q = model_k * _robust_sigma(qd[~bad])
    flags[np.abs(qd) > thr_q] |= FLAG_MODEL
    # scan-line level jumps in the composition-like signal (rows = scan lines)
    ln = line_noise(qm.contrast, bad)
    z = np.nan_to_num(ln["z"] - np.nanmedian(ln["z"]))
    jumps = np.nonzero(np.abs(z) > scanline_k * ln["ratio"])[0]
    flags[jumps, :] |= FLAG_SCANLINE
    w = np.ones(flags.shape)
    w[(flags & SOFT_FLAGS) > 0] = soft_weight
    w[(flags & HARD_FLAGS) > 0] = 0.0
    if snr_weighting:
        w *= np.clip(qm.contrast + 1.0, 0, 1) ** 2
    thr = {"sat_hi": sat_hi, "sat_lo": sat_lo, "low_signal_rel": low_signal, "steep_frac": steep_frac,
           "shadow_radius_px": shadow_radius, "shadow_asym": float(thr_shadow), "curl_abs_per_um": float(thr_curl),
           "edge_grad": float(thr_edge), "quadrupole": float(thr_q), "spike_k_sigma": spike_k,
           "scanline_k_sigma": scanline_k, "n_scanline_rows": int(jumps.size), "line_noise_ratio": ln["ratio"],
           "soft_weight": soft_weight, "snr_weighting": snr_weighting}
    return flags, w, thr


def flag_fractions(flags: np.ndarray) -> dict:
    out = {name: float(((flags & bit) > 0).mean()) for bit, name in FLAG_NAMES.items()}
    out["any_hard"] = float(((flags & HARD_FLAGS) > 0).mean())
    out["any_soft_only"] = float((((flags & SOFT_FLAGS) > 0) & ((flags & HARD_FLAGS) == 0)).mean())
    out["clean"] = float((flags == 0).mean())
    return out


# ----------------------------------------------------------------------------- attribution

def contrast_attribution(qm: QuadrantModel, sigma: float = 3.0, valid: np.ndarray | None = None) -> dict:
    """Per-pixel split of local quadrant-signal energy into composition-like (common mode),
    slope-like (two dipoles) and unexplained (quadrupole) parts.

    Energies are Gaussian-windowed squares of the orthonormal modes with the field median
    removed and each mode's white-noise variance (scaled to the window) subtracted, clipped at
    zero. Fractions are NaN where no mode rises above noise. The composition-like part also
    contains second-order topographic contrast (tilt-dependent yield, edges, shadowing), so it
    is an upper bound on true composition contrast where slopes are large.
    """
    bad = qm.bad if valid is None else (qm.bad | ~valid)
    neff = 4 * np.pi * sigma ** 2                         # effective number of pixels in the window
    E = {}
    for k, v in qm.modes.items():
        v0 = v - np.median(v[~bad])
        e = ndi.gaussian_filter(v0 ** 2, sigma)
        nv = qm.noise["mode"][k] ** 2
        E[k] = np.clip(e - nv, 0, None)
        E[k + "_noise_floor"] = nv * np.sqrt(2.0 / neff)   # std of the windowed noise energy
    comp = E["common"]; slope = E["dipole_a"] + E["dipole_b"]; resid = E["quadrupole"]
    tot = comp + slope + resid
    floor = 3 * (E["common_noise_floor"] + E["dipole_a_noise_floor"] + E["dipole_b_noise_floor"])
    with np.errstate(invalid="ignore", divide="ignore"):
        f = {"composition": np.where(tot > floor, comp / tot, np.nan),
             "slope": np.where(tot > floor, slope / tot, np.nan),
             "residual": np.where(tot > floor, resid / tot, np.nan)}
    return {"fractions": f, "energy": {"composition": comp, "slope": slope, "residual": resid, "total": tot},
            "floor": float(floor), "sigma": sigma}


def attribute_features(att: dict, qm: QuadrantModel, slope_mag: np.ndarray, pixel_um: float,
                       min_area: int = 20, flags: np.ndarray | None = None) -> list[dict]:
    """Connected features where the windowed signal energy is above 3x the noise floor; per
    feature: energy fractions, mean common-mode contrast and slope magnitude."""
    E = att["energy"]
    above = E["total"] > att["floor"]
    if flags is not None:
        above &= (flags & FLAG_NAN) == 0
    lab, n = ndi.label(above)
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    area = ndi.sum(np.ones_like(lab), lab, idx)
    keep = idx[area >= min_area]
    sums = {k: ndi.sum(E[k], lab, keep) for k in ("composition", "slope", "residual", "total")}
    cmean = ndi.mean(qm.contrast, lab, keep)
    smean = ndi.mean(slope_mag, lab, keep)
    com = ndi.center_of_mass(above, lab, keep)
    hard = ndi.mean(((flags & HARD_FLAGS) > 0).astype(float), lab, keep) if flags is not None else np.zeros(len(keep))
    out = []
    for j, k in enumerate(keep):
        t = sums["total"][j]
        out.append({"id": int(k), "area_px": int(area[k - 1]), "area_um2": float(area[k - 1] * pixel_um ** 2),
                    "row": float(com[j][0]), "col": float(com[j][1]),
                    "f_composition": float(sums["composition"][j] / t), "f_slope": float(sums["slope"][j] / t),
                    "f_residual": float(sums["residual"][j] / t), "mean_contrast": float(cmean[j]),
                    "mean_slope_uncal": float(smean[j]), "frac_hard_invalid": float(hard[j])})
    return out


# ----------------------------------------------------------------------------- comparison tools

def radial_bands(shape, pixel_um: float, edges_um) -> list[np.ndarray]:
    """Boolean FFT masks for wavelength bands [edges_um[i], edges_um[i+1]) (descending edges)."""
    ny, nx = shape
    fx = sfft.fftfreq(nx, d=pixel_um)[None, :]; fy = sfft.fftfreq(ny, d=pixel_um)[:, None]
    f = np.hypot(fx, fy)
    with np.errstate(divide="ignore"):
        lam = np.where(f > 0, 1.0 / f, np.inf)
    return [(lam <= hi) & (lam > lo) for hi, lo in zip(edges_um[:-1], edges_um[1:])]


def _taper(shape, frac=0.1):
    def tukey(n):
        w = np.ones(n); m = int(frac * n)
        if m > 0:
            r = 0.5 * (1 - np.cos(np.pi * np.arange(m) / m)); w[:m] = r; w[-m:] = r[::-1]
        return w
    return tukey(shape[0])[:, None] * tukey(shape[1])[None, :]


def band_compare(a: np.ndarray, b: np.ndarray, pixel_um: float, edges_um, mask: np.ndarray | None = None) -> list[dict]:
    """Per wavelength band: correlation of band-passed a and b, the least-squares gain of b on a
    (b ~ g a) and the band power of each (a, b: same grid; NaN filled with the median; Tukey taper)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b) if mask is None else (mask & np.isfinite(a) & np.isfinite(b))
    w = _taper(a.shape)
    A = sfft.fft2((np.where(m, a, np.median(a[m])) - np.median(a[m])) * w)
    B = sfft.fft2((np.where(m, b, np.median(b[m])) - np.median(b[m])) * w)
    out = []
    for (hi, lo), band in zip(zip(edges_um[:-1], edges_um[1:]), radial_bands(a.shape, pixel_um, edges_um)):
        if not band.any():
            continue
        ab = np.real(sfft.ifft2(np.where(band, A, 0)))[m]; bb = np.real(sfft.ifft2(np.where(band, B, 0)))[m]
        sab, saa, sbb = ab @ bb, ab @ ab, bb @ bb
        out.append({"lambda_um": [float(hi), float(lo)], "corr": float(sab / np.sqrt(saa * sbb)) if saa > 0 and sbb > 0 else None,
                    "gain_b_on_a": float(sab / saa) if saa > 0 else None,
                    "rms_a": float(np.sqrt(saa / m.sum())), "rms_b": float(np.sqrt(sbb / m.sum()))})
    return out


def transfer_function(a: np.ndarray, b: np.ndarray, pixel_um: float, nbins: int = 40) -> dict:
    """Ring-averaged cross-spectral transfer T(f) = <B A*> / <|A|^2> (b relative to a), coherence
    and power spectra of both, f in cycles/um."""
    a = np.nan_to_num(a - np.nanmean(a)); b = np.nan_to_num(b - np.nanmean(b))
    w = _taper(a.shape)
    A = sfft.fft2(a * w); B = sfft.fft2(b * w)
    ny, nx = a.shape
    f = np.hypot(sfft.fftfreq(nx, pixel_um)[None, :], sfft.fftfreq(ny, pixel_um)[:, None])
    fmin, fmax = 1.0 / (max(nx, ny) * pixel_um), 0.5 / pixel_um
    edges = np.geomspace(fmin, fmax, nbins + 1)
    idx = np.digitize(f.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < nbins)
    def ring(v):
        return np.bincount(idx[ok], weights=v.ravel()[ok], minlength=nbins)[:nbins]
    cnt = np.maximum(ring(np.ones_like(f)), 1)
    paa = ring(np.abs(A) ** 2) / cnt; pbb = ring(np.abs(B) ** 2) / cnt
    pba = (ring(np.real(B * np.conj(A))) + 1j * ring(np.imag(B * np.conj(A)))) / cnt
    with np.errstate(invalid="ignore", divide="ignore"):
        T = pba / paa
        coh = np.abs(pba) ** 2 / (paa * pbb)
    fc = np.sqrt(edges[:-1] * edges[1:])
    return {"f_per_um": fc, "T_abs": np.abs(T), "T_phase": np.angle(T), "coherence": coh, "psd_a": paa, "psd_b": pbb,
            "count": cnt}


def curl_fraction_bands(p: np.ndarray, q: np.ndarray, pixel_um: float, edges_um, mask=None) -> list[dict]:
    """Rotational energy fraction of the slope field per wavelength band (0 integrable, ~0.5 noise)."""
    w = _taper(p.shape)
    if mask is not None:
        p = np.where(mask, p, 0); q = np.where(mask, q, 0)
    P = sfft.fft2((p - p.mean()) * w); Q = sfft.fft2((q - q.mean()) * w)
    ny, nx = p.shape
    fx = sfft.fftfreq(nx, pixel_um)[None, :]; fy = sfft.fftfreq(ny, pixel_um)[:, None]
    f = np.hypot(fx, fy); f[0, 0] = 1
    L = (fx * P + fy * Q) / f; T = (fx * Q - fy * P) / f
    out = []
    for (hi, lo), band in zip(zip(edges_um[:-1], edges_um[1:]), radial_bands(p.shape, pixel_um, edges_um)):
        if band.any():
            el, et = np.sum(np.abs(L[band]) ** 2), np.sum(np.abs(T[band]) ** 2)
            out.append({"lambda_um": [float(hi), float(lo)], "curl_fraction": float(et / (el + et))})
    return out


def fit_gain(result: "BSDResult", reference: np.ndarray, mask: np.ndarray | None = None, labels: np.ndarray | None = None,
             which: str = "height", detrend: str | None = "plane", use_validity: bool = True) -> dict:
    """Fit reference ~ gain * result.<which> + c (+ plane) on the BSD grid.

    `reference` must already be on result.grid (e.g. AFM via fimi.io.resample with a measured
    registration shift). With `labels` (int array, 0 = ignore), one gain per label is returned
    in addition to the global one. A negative gain means the BSD polarity (bump vs pit) is wrong.
    Returns gain, intercept, correlation, rms residual and n for each fit.
    """
    h = getattr(result, which)
    m = np.isfinite(reference) & np.isfinite(h)
    if mask is not None:
        m &= mask
    if use_validity:
        m &= (result.flags & HARD_FLAGS) == 0
    ny, nx = h.shape
    yy, xx = np.mgrid[0:ny, 0:nx]

    def _fit(sel):
        cols = [h[sel], np.ones(sel.sum())]
        if detrend == "plane":
            cols += [xx[sel] / nx, yy[sel] / ny]
        X = np.stack(cols, 1)
        c, *_ = np.linalg.lstsq(X, reference[sel], rcond=None)
        res = reference[sel] - X @ c
        hr = h[sel] - h[sel].mean(); rr = reference[sel] - (X[:, 1:] @ c[1:])
        r = float(np.corrcoef(hr, rr)[0, 1]) if sel.sum() > 2 else float("nan")
        return {"gain": float(c[0]), "intercept": float(c[1]), "corr": r, "rms_residual": float(res.std()), "n": int(sel.sum())}

    out = {"global": _fit(m)}
    if labels is not None:
        out["per_label"] = {int(l): _fit(m & (labels == l)) for l in np.unique(labels[m]) if l != 0 and (m & (labels == l)).sum() > 50}
    return out


# ----------------------------------------------------------------------------- top level

@dataclass
class BSDResult:
    sample: str
    field: str
    pixel_size_um: tuple[float, float]
    grid: Any
    geometry: Geometry
    gain: float
    offset: float
    composition: np.ndarray       # mean of raw quadrants == vendor composition channel
    contrast: np.ndarray          # offset-corrected common-mode fractional contrast
    slope_x: np.ndarray
    slope_y: np.ndarray
    height_fc: np.ndarray
    height_ls: np.ndarray
    method: str
    curl: np.ndarray              # 1/um x gain
    residual: np.ndarray          # |grad h_ls - g| (slope units x gain)
    height_spread: np.ndarray     # |h_fc - h_ls| after plane removal (um x gain)
    flags: np.ndarray
    weights: np.ndarray
    thresholds: dict
    model: QuadrantModel
    attribution: dict
    vendor_height: np.ndarray | None = None
    info: dict = dc_field(default_factory=dict)

    @property
    def height(self) -> np.ndarray:
        return self.height_ls if self.method == "poisson" else self.height_fc

    @property
    def valid(self) -> np.ndarray:
        return (self.flags & HARD_FLAGS) == 0

    @property
    def uncertainty(self) -> np.ndarray:
        """Per-pixel height uncertainty proxy (um x gain): integrator disagreement combined with
        the noise-propagated height floor; NaN where the pixel is hard-invalid."""
        floor = self.info.get("height_noise_floor_per_gain", 0.0) * abs(self.gain)
        u = np.sqrt(self.height_spread ** 2 + floor ** 2)
        return np.where(self.valid, u, np.nan)

    def with_gain(self, gain: float) -> "BSDResult":
        """Copy with slopes/heights rescaled to an externally calibrated gain (e.g. from fit_gain)."""
        s = gain / self.gain
        return replace(self, gain=gain, slope_x=self.slope_x * s, slope_y=self.slope_y * s,
                       height_fc=self.height_fc * s, height_ls=self.height_ls * s, curl=self.curl * s,
                       residual=self.residual * s, height_spread=self.height_spread * abs(s))


def reconstruct(sample, field: str, *, geometry: str | dict | Geometry = "data", offset: float = VENDOR_SIGNAL_OFFSET,
                gain: float = 1.0, method: str = "poisson", geometry_sigma: float = 4.0, lam: float = 1e-6,
                attribution_sigma: float = 3.0, mask_kwargs: dict | None = None, leak_correction: bool = False,
                leak_sigma: float = 8.0, fd: FieldData | None = None) -> BSDResult:
    """Height-from-quadrants for one field, on the SE/BSD grid.

    sample, field  e.g. ("brass", "main"), ("polymer", "fine"), ("polymer", "broad")
    geometry       "data" (curl-minimizing fit on this field, sign from the vendor table),
                   "vendor" (vendor azimuth table), "labels" (literal compass labels, image-up
                   north), an {quadrant: azimuth_deg} dict, or a Geometry
    offset         detector dark offset subtracted before normalizing (vendor value 0.048)
    gain           slope per unit response; 1 = uncalibrated
    method         which integrator `result.height` returns: "poisson" (weighted, validity-aware)
                   or "fc" (Frankot-Chellappa); both are always computed
    lam            screened-Poisson regularizer (see integrate_poisson)
    leak_correction  subtract the contrast-proportional slope leak found by `estimate_leak`
                   (always estimated and stored in result.info["leak"]; applied only if True)
    """
    fd = fd or load_field(sample, field)
    q = fd.quadrants
    dx, dy = fd.pixel_size_um
    qm = quadrant_model(q, offset)
    # mask for geometry estimation: exclude NaN, low-signal and steep regions (+ halo)
    pre_bad = qm.bad | ((qm.contrast + 1) < 0.5) | (np.abs(qm.frac) > 0.25).any(0)
    gmask = ~ndi.binary_dilation(pre_bad, iterations=int(3 * geometry_sigma) + 2)
    b = int(3 * geometry_sigma) + 2
    if gmask.mean() < 0.2:      # very dark/steep field: fall back to everything but NaN
        gmask = ~ndi.binary_dilation(qm.bad, iterations=b)
    gmask[:b] = gmask[-b:] = False; gmask[:, :b] = gmask[:, -b:] = False
    gram = curl_gram(qm.frac, gmask, geometry_sigma)
    if isinstance(geometry, Geometry):
        geo = geometry
    elif isinstance(geometry, dict):
        geo = geometry_from_azimuths(geometry, "custom")
    elif geometry == "vendor":
        geo = geometry_from_azimuths(VENDOR_AZIMUTH_DEG, "vendor")
    elif geometry == "labels":
        geo = geometry_from_azimuths(LABEL_AZIMUTH_DEG, "labels")
    else:
        geo = estimate_geometry(qm.frac, gmask, geometry_sigma, gram=gram)
    if geo.curl_fraction is None:
        geo.curl_fraction = curl_fraction(geo.M, gram=gram)
        geo.sigma = geometry_sigma
    if geo.pairs != (("nw", "ne"), ("sw", "se")):
        qm = quadrant_model(q, offset, pairs=geo.pairs)
    sx, sy = slopes_from_quadrants(qm, geo, gain)
    leak = estimate_leak(sx, sy, qm.contrast, gmask, leak_sigma)
    leak["applied"] = bool(leak_correction)
    if leak_correction:
        sx = sx - leak["w"][0] * qm.contrast
        sy = sy - leak["w"][1] * qm.contrast
    curl = curl_map(sx, sy, dx, dy, 1.0)
    flags, w, thr = validity_mask(q, qm, sx, sy, curl, dx, **(mask_kwargs or {}))
    sxv = np.where(qm.bad, np.nan, sx); syv = np.where(qm.bad, np.nan, sy)
    h_fc = integrate_frankot_chellappa(np.where(qm.bad, 0, sx), np.where(qm.bad, 0, sy), dx, dy)
    h_ls, cginfo = integrate_poisson(sxv, syv, w, dx, dy, lam=lam, x0=h_fc, return_info=True)
    resid = gradient_residual(h_ls, np.nan_to_num(sx), np.nan_to_num(sy), dx, dy)
    valid = (flags & HARD_FLAGS) == 0
    spread = np.abs(remove_plane(h_fc, valid) - remove_plane(h_ls, valid))
    # noise-propagated height floor: integrate white slope noise of the measured level (FC)
    rng = np.random.default_rng(0)
    s_noise = float(np.sqrt(np.sum(geo.M ** 2, 1).mean()) *
                    np.mean([qm.noise["quadrant_raw"][n] / (qm.medians[k] - offset) for k, n in enumerate(QUADRANTS)]) * abs(gain))
    hn = integrate_frankot_chellappa(rng.normal(0, s_noise, sx.shape), rng.normal(0, s_noise, sx.shape), dx, dy)
    att = contrast_attribution(qm, attribution_sigma)
    info = {"cg": cginfo, "leak": leak, "geometry_mask": gmask, "curl_gram": gram, "slope_noise_per_px_per_gain": s_noise / abs(gain),
            "height_noise_floor_per_gain": float(remove_plane(hn).std()) / abs(gain),
            "geometry_mask_fraction": float(gmask.mean()), "beam_kV": fd.beam_kv}
    return BSDResult(fd.sample, fd.field, (dx, dy), fd.grid, geo, gain, offset, qm.composition, qm.contrast,
                     np.where(qm.bad, np.nan, sx), np.where(qm.bad, np.nan, sy), np.where(qm.bad, np.nan, h_fc),
                     np.where(qm.bad, np.nan, h_ls), method, curl, resid, spread, flags, w, thr, qm, att,
                     fd.vendor_height, info)


# ----------------------------------------------------------------------------- synthetic forward model

def render_quadrants(h: np.ndarray, dx: float = 1.0, dy: float | None = None, composition: np.ndarray | None = None,
                     azimuth_deg: dict = VENDOR_AZIMUTH_DEG, K: float = 1.0, gains: dict | None = None,
                     offset: float = VENDOR_SIGNAL_OFFSET, scale: float = 0.1, noise: float = 0.0,
                     rng: np.random.Generator | None = None) -> np.ndarray:
    """Forward model (module docstring): quadrant images (4, ny, nx) for surface h (um) on a grid
    with pixel (dx, dy) um. Slopes from central differences; facets tilted toward a quadrant's
    azimuth are brighter in it."""
    dy = dx if dy is None else dy
    hy, hx = np.gradient(np.asarray(h, float), dy, dx)
    C = np.ones_like(hx) if composition is None else composition
    rng = rng or np.random.default_rng(0)
    out = []
    for n in QUADRANTS:
        u = _azimuth_vec(azimuth_deg[n])
        resp = 1.0 - K * (hx * u[0] + hy * u[1])          # n_h . u = -(grad h . u)
        g = 1.0 if gains is None else gains[n]
        s = offset + scale * g * C * resp
        if noise:
            s = s + rng.normal(0, noise, s.shape)
        out.append(s)
    return np.stack(out)


def detector_slope_sensitivity(r_in_mm: float, r_out_mm: float, height_mm: float) -> float:
    """K in r = -K u.grad h for an annular quadrant detector and cosine (Lambertian) emission about
    the local normal, small slopes: K = (2 sqrt2 / pi) * int sin^2(a) da / int sin(a) cos(a) da over
    the polar range subtended by the detector at `height_mm` above the sample. A first-order prior
    only; the effective K must come from AFM calibration."""
    a1, a2 = np.arctan(r_in_mm / height_mm), np.arctan(r_out_mm / height_mm)
    num = (a2 - a1) / 2 - (np.sin(2 * a2) - np.sin(2 * a1)) / 4
    den = (np.sin(a2) ** 2 - np.sin(a1) ** 2) / 2
    return float(2 * np.sqrt(2) / np.pi * num / den)


def vendor_prior_gain(fd: FieldData) -> dict:
    """Slope gain 1/K implied by the vendor's saved detector geometry (annulus inner/outer radius,
    'Detector Height Offset' subtracted from the working distance), Lambertian emission."""
    p = fd.vendor_params.get("Shape From Shading Height", {})
    r_in, r_out, off = p.get("Detector Inner Radius", 3.0), p.get("Detector Outer Radius", 9.35), p.get("Detector Height Offset", 2.8)
    H = (fd.working_distance_mm or 15.0) - off
    K = detector_slope_sensitivity(r_in, r_out, H)
    return {"r_in_mm": r_in, "r_out_mm": r_out, "height_offset_mm": off, "working_distance_mm": fd.working_distance_mm,
            "detector_height_mm": H, "K": K, "gain_1_over_K": 1.0 / K}


def emulate_vendor_height(fd: FieldData, offset: float = VENDOR_SIGNAL_OFFSET) -> np.ndarray:
    """Our best reading of the vendor 'Shape From Shading Height' step: vendor azimuth table,
    dark offset subtracted, gain 1/K from the saved detector geometry, mirror-extended
    Frankot-Chellappa integration, shifted so the minimum is 0 (um as the vendor labels it).
    Agrees with the saved product up to a quadratic background and a mild high-frequency roll-off
    (see docs/findings/bsd.md)."""
    qm = quadrant_model(fd.quadrants, offset)
    geo = geometry_from_azimuths(VENDOR_AZIMUTH_DEG, "vendor")
    sx, sy = slopes_from_quadrants(qm, geo, vendor_prior_gain(fd)["gain_1_over_K"])
    h = integrate_frankot_chellappa(sx, sy, *fd.pixel_size_um)
    h = np.where(qm.bad, np.nan, h)
    return h - np.nanmin(h)
