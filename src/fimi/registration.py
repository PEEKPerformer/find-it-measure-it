"""Measured cross-modal registration for the FusionScope datasets (problem 1.22).

Why this exists: the saved stage coordinates are nominal. For brass the AFM field sits ~8 um
away from where the stage says it is. Everything that compares two channels pixel by pixel
(BSD-derived height vs AFM, EDS composition attached to SEM features) must go through
`registered()` below, which applies the transform measured by `scripts/run_registration.py`.

Conventions
-----------
* World coordinates are the vendor stage coordinates in um, as in `fimi.io`
  (`extent = (x0, x1, y0, y1)`, x0/y0 = center of the first column/row, no rotation).
* Every channel belongs to an acquisition *frame* (channels recorded in one raster, e.g. SE and
  the four BSD quadrants). Each frame has a 2x3 affine `A` (um) that maps its NOMINAL world
  coordinates to its MEASURED position expressed in the nominal world frame of the sample's
  reference frame (usually the SE raster of that field):

      [x_true, y_true] = A[:, :2] @ [x_nom, y_nom] + A[:, 2]

  For a pure translation A = [[1, 0, dx], [0, 1, dy]], and (dx, dy) is exactly the `shift_um`
  of `fimi.io.resample(src, dst, shift_um=(dx, dy))` when dst is in the reference frame.
* `registered(src, dst, sample)` composes the two frames' transforms, so any channel can be put
  on any other channel's grid.

Estimators (all operate on images already sampled on a common square pixel grid):
* `masked_ncc`: normalized cross-correlation for every integer shift, honoring masks
  (Padfield 2012). NCC = Pearson correlation of the overlapping pixels; 1 = identical up to
  brightness/contrast, 0 = unrelated.
* `peak_stats`: peak position (sub-pixel), peak height, ratio to the second-highest local
  maximum ("peak-to-second-peak ratio": ~1 means an ambiguous match, >1.3 a distinct one).
* `mutual_information`: histogram mutual information, a contrast-agnostic similarity used as an
  independent check where the two modalities' intensities are not linearly related.
* `tile_shifts` + `fit_model` + `cross_validate`: register small tiles independently after the
  global fit, fit translation / similarity / affine models to the tile correspondences and keep
  the more complex model only if it predicts held-out tiles better.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[2]
TRANSFORMS_PATH = ROOT / "outputs" / "registration" / "transforms.json"


# ----------------------------------------------------------------------------- geometry

@dataclass
class Geom:
    """Minimal stand-in for `fimi.io.Channel` geometry (extent + shape), used in tests."""
    extent: tuple
    shape: tuple

    def world_to_pixel(self, x, y):
        x0, x1, y0, y1 = self.extent
        ny, nx = self.shape[:2]
        return (np.asarray(x) - x0) / (x1 - x0) * (nx - 1), (np.asarray(y) - y0) / (y1 - y0) * (ny - 1)

    def pixel_to_world(self, col, row):
        x0, x1, y0, y1 = self.extent
        ny, nx = self.shape[:2]
        return x0 + np.asarray(col) / (nx - 1) * (x1 - x0), y0 + np.asarray(row) / (ny - 1) * (y1 - y0)

    @property
    def pixel_size(self):
        x0, x1, y0, y1 = self.extent
        ny, nx = self.shape[:2]
        return (x1 - x0) / (nx - 1), (y1 - y0) / (ny - 1)


def geom_of(ch) -> Geom:
    return Geom(tuple(ch.extent), tuple(ch.shape[:2]))


@dataclass
class Grid:
    """Regular square-pixel grid in world um: pixel (r, c) center at (x0 + c*p, y0 + r*p)."""
    x0: float
    y0: float
    p: float
    nx: int
    ny: int

    @classmethod
    def covering(cls, extent, p, pad_um=0.0):
        x0, x1, y0, y1 = extent
        xa, xb = sorted((x0, x1)); ya, yb = sorted((y0, y1))
        xa -= pad_um; ya -= pad_um; xb += pad_um; yb += pad_um
        nx = int(np.floor((xb - xa) / p)) + 1
        ny = int(np.floor((yb - ya) / p)) + 1
        return cls(xa, ya, p, nx, ny)

    @property
    def shape(self):
        return (self.ny, self.nx)

    @property
    def extent(self):
        return (self.x0, self.x0 + (self.nx - 1) * self.p, self.y0, self.y0 + (self.ny - 1) * self.p)

    def world(self):
        c, r = np.meshgrid(np.arange(self.nx), np.arange(self.ny))
        return self.x0 + c * self.p, self.y0 + r * self.p

    def to_pixel(self, x, y):
        return (np.asarray(x) - self.x0) / self.p, (np.asarray(y) - self.y0) / self.p


def identity_affine():
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def shift_affine(dx, dy):
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])


def apply_affine(A, x, y):
    A = np.asarray(A, float)
    return A[0, 0] * x + A[0, 1] * y + A[0, 2], A[1, 0] * x + A[1, 1] * y + A[1, 2]


def invert_affine(A):
    A = np.asarray(A, float)
    M = np.linalg.inv(A[:, :2])
    return np.hstack([M, -M @ A[:, 2:3]])


def compose_affine(A, B):
    """Return C with C(p) = A(B(p))."""
    A = np.vstack([np.asarray(A, float), [0, 0, 1]]); B = np.vstack([np.asarray(B, float), [0, 0, 1]])
    return (A @ B)[:2]


def decompose_affine(A, center=(0.0, 0.0)):
    """Rotation (deg), scales, shear and the translation of `center` for a 2x3 affine."""
    A = np.asarray(A, float)
    M = A[:, :2]
    sx = float(np.hypot(M[0, 0], M[1, 0]))
    rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    det = float(np.linalg.det(M))
    sy = det / sx
    shear = float((M[0, 0] * M[0, 1] + M[1, 0] * M[1, 1]) / det)
    cx, cy = center
    tx, ty = apply_affine(A, cx, cy)
    return {"rotation_deg": rot, "scale_x": sx, "scale_y": sy, "shear": shear,
            "shift_at_center_um": [float(tx - cx), float(ty - cy)]}


# ----------------------------------------------------------------------------- sampling

def sample_on_grid(arr, geom, grid: Grid, affine=None, order=1, antialias=True):
    """Sample `arr` (living on `geom`'s nominal pixel grid) at the world points of `grid`.

    `affine` maps the array's nominal world coords to grid world coords (None = identity).
    Returns (image, mask); mask is False outside the footprint or where the source is NaN.
    The source is Gaussian-prefiltered when the grid is coarser than the native pixels.
    """
    a = np.asarray(arr, dtype=np.float64)
    nan = ~np.isfinite(a)
    if nan.any():
        a = np.where(nan, np.nanmedian(a), a)
    px, py = (abs(v) for v in geom.pixel_size)
    if antialias:
        sx = 0.42 * np.sqrt(max((grid.p / px) ** 2 - 1, 0.0))
        sy = 0.42 * np.sqrt(max((grid.p / py) ** 2 - 1, 0.0))
        if sx > 0.3 or sy > 0.3:
            a = ndi.gaussian_filter(a, (sy, sx), mode="nearest")
    wx, wy = grid.world()
    if affine is not None:
        wx, wy = apply_affine(invert_affine(affine), wx, wy)
    c, r = geom.world_to_pixel(wx, wy)
    ny, nx = a.shape
    inside = (c >= -0.5) & (c <= nx - 0.5) & (r >= -0.5) & (r <= ny - 0.5)
    img = ndi.map_coordinates(a, [r, c], order=order, mode="nearest")
    if nan.any():
        bad = ndi.map_coordinates(nan.astype(np.float32), [r, c], order=0, mode="nearest") > 0
        inside &= ~bad
    img[~inside] = 0.0
    return img, inside


# ----------------------------------------------------------------------------- feature images

def _fill(img, mask):
    if mask is None or mask.all():
        return img
    out = img.copy()
    out[~mask] = np.median(img[mask]) if mask.any() else 0.0
    return out


def normalize(img, mask=None, clip=(1, 99)):
    """Robust zero-mean / unit-scale normalization with percentile clipping inside mask."""
    m = np.ones(img.shape, bool) if mask is None else mask
    v = img[m]
    lo, hi = np.percentile(v, clip)
    out = np.clip(img, lo, hi)
    med = np.median(out[m])
    sc = np.std(out[m]) + 1e-12
    out = (out - med) / sc
    out[~m] = 0.0
    return out


def highpass(img, mask, sigma_px):
    """img - Gaussian(img), with the Gaussian normalized over the valid mask only."""
    m = mask.astype(float)
    num = ndi.gaussian_filter(img * m, sigma_px, mode="constant")
    den = ndi.gaussian_filter(m, sigma_px, mode="constant")
    low = num / np.maximum(den, 1e-6)
    out = (img - low) * m
    return out


def smooth(img, mask, sigma_px):
    if sigma_px <= 0:
        return img
    m = mask.astype(float)
    num = ndi.gaussian_filter(img * m, sigma_px, mode="constant")
    den = ndi.gaussian_filter(m, sigma_px, mode="constant")
    return np.where(mask, num / np.maximum(den, 1e-6), 0.0)


def gradients(img, mask, sigma_px=1.0):
    """Derivative-of-Gaussian gradients (d/dx along columns, d/dy along rows), per pixel."""
    f = _fill(img, mask)
    gx = ndi.gaussian_filter(f, sigma_px, order=(0, 1), mode="nearest")
    gy = ndi.gaussian_filter(f, sigma_px, order=(1, 0), mode="nearest")
    return gx, gy


def erode(mask, n):
    return ndi.binary_erosion(mask, iterations=int(n)) if n > 0 else mask


def local_norm(f, mask, sigma_px):
    """Divide by the local RMS so that weak texture (scratches) weighs as much as one big feature."""
    m = mask.astype(float)
    f0 = f - (ndi.gaussian_filter(f * m, sigma_px) / np.maximum(ndi.gaussian_filter(m, sigma_px), 1e-6))
    v = ndi.gaussian_filter(f0 * f0 * m, sigma_px) / np.maximum(ndi.gaussian_filter(m, sigma_px), 1e-6)
    floor = np.percentile(v[mask], 10) if mask.any() else 1.0
    return f0 / np.sqrt(v + floor + 1e-30) * m


def feature(img, mask, kind, p, sigma_um=None, hp_um=None, ln_um=None):
    """Feature image used for matching.

    kind: 'raw' (normalized intensity), 'hp' (high-pass), 'gmag' (gradient magnitude),
    'gx' / 'gy' (signed derivatives), 'log' (Laplacian of Gaussian, sign-flipped: bumps positive).
    sigma_um: smoothing scale; hp_um: high-pass scale (removes tilt, bow, charging gradients);
    ln_um: optional local-contrast normalization scale (see `local_norm`).
    Returns (feature, valid_mask) with the mask eroded by the filter support.
    """
    f, m = _feature(img, mask, kind, p, sigma_um, hp_um)
    if ln_um:
        f = local_norm(f, m, ln_um / p)
        f = normalize(f, m)
    return f, m


def _feature(img, mask, kind, p, sigma_um=None, hp_um=None):
    s = max((sigma_um or p) / p, 0.5)
    h = (hp_um / p) if hp_um else None
    base = _fill(img, mask)
    if kind in ("raw", "hp"):
        f = smooth(base, mask, s) if s > 0.6 else base
        if h:
            f = highpass(f, mask, h)
        m = erode(mask, int(np.ceil(2 * s)))
    elif kind in ("gmag", "gx", "gy"):
        if h:
            base = highpass(base, mask, h)
        gx, gy = gradients(base, mask, s)
        f = {"gmag": np.hypot(gx, gy), "gx": gx, "gy": gy}[kind]
        m = erode(mask, int(np.ceil(3 * s)))
    elif kind == "log":
        f = -ndi.gaussian_laplace(base, s, mode="nearest")
        m = erode(mask, int(np.ceil(3 * s)))
    else:
        raise ValueError(kind)
    return normalize(f, m), m


# ----------------------------------------------------------------------------- correlation

def _xcorr(a, b):
    """Full cross-correlation C[k] = sum_x a[x + k - (shape(b) - 1)] * b[x]."""
    return fftconvolve(a, b[::-1, ::-1], mode="full")


def masked_ncc(fixed, moving, fixed_mask=None, moving_mask=None, min_overlap=0.3):
    """Masked normalized cross-correlation for every integer shift (Padfield 2012).

    Returns (ncc, offset). ncc[k] compares moving[x] with fixed[x + s] where s = k - offset,
    offset = (moving.shape[0] - 1, moving.shape[1] - 1). Shifts whose overlap is below
    `min_overlap` x (number of valid moving pixels) are NaN.
    """
    f = np.asarray(fixed, float); m = np.asarray(moving, float)
    mf = np.ones(f.shape) if fixed_mask is None else fixed_mask.astype(float)
    mm = np.ones(m.shape) if moving_mask is None else moving_mask.astype(float)
    f = f * mf; m = m * mm
    n = _xcorr(mf, mm)
    sf = _xcorr(f, mm); sm = _xcorr(mf, m)
    sff = _xcorr(f * f, mm); smm = _xcorr(mf, m * m)
    sfm = _xcorr(f, m)
    n = np.round(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        num = sfm - sf * sm / n
        vf = sff - sf * sf / n
        vm = smm - sm * sm / n
        den = np.sqrt(np.clip(vf, 0, None) * np.clip(vm, 0, None))
        ncc = num / den
    need = max(min_overlap * mm.sum(), 16)
    ok = (n >= need) & np.isfinite(den)
    tiny = 1e-6 * max(float(den[ok].max()) if ok.any() else 0.0, 1e-30)
    ncc[~ok | ~np.isfinite(ncc) | (den <= tiny)] = np.nan
    return np.clip(ncc, -1, 1), (m.shape[0] - 1, m.shape[1] - 1)


def _subpixel(surface, r, c):
    """Separable parabolic refinement of an integer maximum."""
    def para(a, b, c_):
        d = a - 2 * b + c_
        return 0.0 if (not np.isfinite(d) or d >= 0) else float(np.clip(0.5 * (a - c_) / d, -0.5, 0.5))
    H, W = surface.shape
    dr = para(surface[r - 1, c], surface[r, c], surface[r + 1, c]) if 0 < r < H - 1 else 0.0
    dc = para(surface[r, c - 1], surface[r, c], surface[r, c + 1]) if 0 < c < W - 1 else 0.0
    return r + dr, c + dc


def peak_stats(surface, exclusion_px, window=None):
    """Find the best peak and the second-best *separate* local maximum.

    window: optional boolean array restricting where peaks may be.
    Returns dict(rc=(row, col) sub-pixel index, value, second, second_rc, ratio, z, at_edge).
    ratio = value / second (second clipped to >= 0.01); z = (value - median) / robust sigma.
    """
    s = np.array(surface, float)
    valid = np.isfinite(s)
    if window is not None:
        valid &= window
    if not valid.any():
        return None
    s_fill = np.where(valid, s, -np.inf)
    r, c = np.unravel_index(np.argmax(s_fill), s.shape)
    best = float(s[r, c])
    ex = max(int(round(exclusion_px)), 1)
    fp = np.ones((2 * ex + 1, 2 * ex + 1), bool)
    s_floor = np.where(valid, s, np.nanmin(s[valid]) - 1)
    locmax = (ndi.maximum_filter(s_floor, footprint=fp, mode="nearest") == s_floor) & valid
    rr, cc = np.nonzero(locmax)
    d2 = (rr - r) ** 2 + (cc - c) ** 2
    keep = d2 > ex ** 2
    if keep.any():
        vals = s[rr[keep], cc[keep]]
        j = int(np.argmax(vals))
        second, second_rc = float(vals[j]), (int(rr[keep][j]), int(cc[keep][j]))
    else:
        second, second_rc = float("nan"), None
    v = s[valid]
    med = float(np.median(v)); mad = float(np.median(np.abs(v - med))) * 1.4826 + 1e-12
    rs, cs = _subpixel(np.where(valid, s, np.nan), r, c)
    # a peak on the boundary of the allowed window is not a real maximum
    vpad = np.pad(valid, 1, constant_values=False)
    at_edge = not vpad[r:r + 3, c:c + 3].all()
    ratio = best / max(second, 0.01) if np.isfinite(second) else float("inf")
    return {"rc": (float(rs), float(cs)), "value": best, "second": second, "second_rc": second_rc,
            "ratio": float(ratio), "z": (best - med) / mad, "at_edge": bool(at_edge)}


def mutual_information(a, b, mask=None, bins=32):
    """Mutual information (nats) between two images over `mask` (rank-binned marginals)."""
    if mask is None:
        mask = np.ones(a.shape, bool)
    x = a[mask].ravel(); y = b[mask].ravel()
    if x.size < 50:
        return np.nan
    qx = np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1]); qy = np.quantile(y, np.linspace(0, 1, bins + 1)[1:-1])
    ix = np.searchsorted(qx, x); iy = np.searchsorted(qy, y)
    h = np.bincount(ix * bins + iy, minlength=bins * bins).reshape(bins, bins).astype(float)
    pxy = h / h.sum(); px = pxy.sum(1, keepdims=True); py = pxy.sum(0, keepdims=True)
    nz = pxy > 0
    return float((pxy[nz] * np.log(pxy[nz] / (px @ py)[nz])).sum())


# ----------------------------------------------------------------------------- global search

@dataclass
class Prepared:
    """An image sampled on a Grid (with its validity mask) and the affine used to place it."""
    img: np.ndarray
    mask: np.ndarray
    grid: Grid
    affine: np.ndarray


def prepare(arr, geom, p, affine=None, pad_um=0.0, grid=None):
    """Sample a channel array on a square grid of pixel size p covering its (transformed) footprint."""
    A = identity_affine() if affine is None else np.asarray(affine, float)
    if grid is None:
        x0, x1, y0, y1 = geom.extent
        cx, cy = apply_affine(A, np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]))
        grid = Grid.covering((cx.min(), cx.max(), cy.min(), cy.max()), p, pad_um)
    img, m = sample_on_grid(arr, geom, grid, affine=A)
    return Prepared(img, m, grid, A)


def ncc_translation(fixed_feats, moving_feats, fixed_grid, moving_grid, fixed_mask, moving_mask,
                    min_overlap=0.3, search_um=None, center_um=(0.0, 0.0), exclusion_um=1.0, weights=None):
    """Translation search maximizing the (weighted mean) masked NCC of one or more feature pairs.

    fixed_feats / moving_feats: lists of feature images (same length, paired).
    Returns dict with 'shift_um' = extra (dx, dy) to add to the moving image's current placement,
    the peak statistics and the NCC surface (for plotting).
    """
    p = fixed_grid.p
    assert abs(moving_grid.p - p) < 1e-9 * p
    w = np.ones(len(fixed_feats)) if weights is None else np.asarray(weights, float)
    acc = None
    for wi, f, m in zip(w, fixed_feats, moving_feats):
        s, off = masked_ncc(f, m, fixed_mask, moving_mask, min_overlap)
        acc = wi * s if acc is None else acc + wi * s
    surf = acc / w.sum()
    # world shift for index k: d = (fixed origin - moving origin) + (k - offset) * p
    base_x = fixed_grid.x0 - moving_grid.x0 - off[1] * p
    base_y = fixed_grid.y0 - moving_grid.y0 - off[0] * p
    window = None
    if search_um is not None:
        kk_r, kk_c = np.meshgrid(np.arange(surf.shape[0]), np.arange(surf.shape[1]), indexing="ij")
        dx = base_x + kk_c * p - center_um[0]; dy = base_y + kk_r * p - center_um[1]
        sx, sy = (search_um, search_um) if np.isscalar(search_um) else search_um
        window = (np.abs(dx) <= sx) & (np.abs(dy) <= sy)
    st = peak_stats(surf, exclusion_um / p, window)
    if st is None:
        return None
    r, c = st["rc"]
    st["shift_um"] = (base_x + c * p, base_y + r * p)
    if st["second_rc"] is not None:
        r2, c2 = st["second_rc"]
        st["second_shift_um"] = (base_x + c2 * p, base_y + r2 * p)
    st["surface"] = surf
    st["surface_extent"] = (base_x, base_x + (surf.shape[1] - 1) * p, base_y, base_y + (surf.shape[0] - 1) * p)
    return st


# ----------------------------------------------------------------------------- tiles & models

def tile_shifts(fixed, fixed_mask, moving, moving_mask, grid: Grid, tile_um, step_um=None, search_um=1.0,
                min_valid=0.85, exclusion_um=None, min_std=0.3):
    """Register tiles of `moving` (already resampled onto the same grid as `fixed` with the current
    transform) against `fixed`, allowing a residual shift of up to +-search_um.

    fixed / moving may be single feature images or lists of paired feature images (NCC averaged).
    Returns a list of dicts: center (world x, y on the grid = current-transform position),
    shift (residual dx, dy, um), ncc, ratio, ok flag.
    """
    fixed = fixed if isinstance(fixed, (list, tuple)) else [fixed]
    moving = moving if isinstance(moving, (list, tuple)) else [moving]
    p = grid.p
    t = int(round(tile_um / p)); st = int(round((step_um or tile_um) / p)); S = int(np.ceil(search_um / p))
    ex = (exclusion_um or max(search_um / 2, 2 * p)) / p
    H, W = fixed[0].shape
    out = []
    for r0 in range(S, H - t - S + 1, st):
        for c0 in range(S, W - t - S + 1, st):
            mm = moving_mask[r0:r0 + t, c0:c0 + t]
            if mm.mean() < min_valid:
                continue
            fm = fixed_mask[r0 - S:r0 + t + S, c0 - S:c0 + t + S]
            if fm.mean() < min_valid:
                continue
            acc = None; texture = np.inf
            for fimg, mimg in zip(fixed, moving):
                mt = mimg[r0:r0 + t, c0:c0 + t]
                ft = fimg[r0 - S:r0 + t + S, c0 - S:c0 + t + S]
                texture = min(texture, np.std(mt[mm]), np.std(ft[fm]))
                s_, off = masked_ncc(ft, mt, fm, mm, min_overlap=0.95)
                acc = s_ if acc is None else acc + s_
            ncc = acc / len(fixed)
            # tile top-left nominally at (S, S) inside the window -> index S + off
            kr = np.arange(ncc.shape[0]) - off[0] - S
            kc = np.arange(ncc.shape[1]) - off[1] - S
            win = (np.abs(kr)[:, None] <= S) & (np.abs(kc)[None, :] <= S)
            pk = peak_stats(ncc, ex, win)
            if pk is None:
                continue
            dr = pk["rc"][0] - off[0] - S; dc = pk["rc"][1] - off[1] - S
            cx = grid.x0 + (c0 + (t - 1) / 2) * p; cy = grid.y0 + (r0 + (t - 1) / 2) * p
            ok = (texture >= min_std) and not pk["at_edge"]
            out.append({"center": (cx, cy), "shift": (dc * p, dr * p), "ncc": pk["value"], "ratio": pk["ratio"],
                        "z": pk["z"], "texture": float(texture), "ok": bool(ok)})
    return out


def _design(P, model, center):
    x = P[:, 0] - center[0]; y = P[:, 1] - center[1]
    one = np.ones_like(x); zero = np.zeros_like(x)
    if model == "translation":
        X = np.stack([np.stack([one, zero], 1), np.stack([zero, one], 1)], 1)  # (n, 2, 2)
    elif model == "similarity":  # [a -b; b a] + t
        X = np.stack([np.stack([x, -y, one, zero], 1), np.stack([y, x, zero, one], 1)], 1)
    elif model == "affine":
        X = np.stack([np.stack([x, y, zero, zero, one, zero], 1), np.stack([zero, zero, x, y, zero, one], 1)], 1)
    else:
        raise ValueError(model)
    return X


def _params_to_affine(theta, model, center):
    cx, cy = center
    if model == "translation":
        M = np.eye(2); t = theta
    elif model == "similarity":
        a, b, tx, ty = theta
        M = np.array([[1 + a, -b], [b, 1 + a]]); t = np.array([tx, ty])
    else:
        m00, m01, m10, m11, tx, ty = theta
        M = np.array([[1 + m00, m01], [m10, 1 + m11]]); t = np.array([tx, ty])
    c = np.array([cx, cy])
    return np.hstack([M, (c + t - M @ c)[:, None]])


def fit_model(P, Q, model="translation", weights=None, center=None, robust=True):
    """Least-squares fit of Q ~ A(P) (um). The fitted displacement is Q - P = (M - I)(P - c) + t,
    parametrized around `center` for conditioning. Robust: two passes dropping >3 sigma (MAD) outliers.
    Returns (A 2x3, inlier mask)."""
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    w = np.ones(len(P)) if weights is None else np.asarray(weights, float)
    c = P.mean(0) if center is None else np.asarray(center, float)
    D = Q - P
    inl = np.ones(len(P), bool)
    for _ in range(3 if robust else 1):
        X = _design(P[inl], model, c)
        sw = np.sqrt(w[inl])
        Xw = (X * sw[:, None, None]).reshape(-1, X.shape[2])
        yw = (D[inl] * sw[:, None]).reshape(-1)
        theta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        A = _params_to_affine(theta, model, c)
        if not robust:
            break
        qx, qy = apply_affine(A, P[:, 0], P[:, 1])
        res = np.hypot(Q[:, 0] - qx, Q[:, 1] - qy)
        mad = 1.4826 * np.median(np.abs(res[inl] - np.median(res[inl]))) + 1e-9
        new = res <= max(np.median(res[inl]) + 3 * mad, 1e-6)
        if new.sum() < {"translation": 2, "similarity": 3, "affine": 4}[model] or (new == inl).all():
            break
        inl = new
    return A, inl


def residuals(A, P, Q):
    qx, qy = apply_affine(A, P[:, 0], P[:, 1])
    return np.stack([Q[:, 0] - qx, Q[:, 1] - qy], 1)


def cross_validate(P, Q, weights=None, models=("translation", "similarity", "affine")):
    """Spatial hold-out: fit on one half of the field (left/right/top/bottom), predict the other.
    Returns {model: held-out RMS residual (um)}; NaN if a fold has too few points."""
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    w = np.ones(len(P)) if weights is None else np.asarray(weights, float)
    mx, my = np.median(P[:, 0]), np.median(P[:, 1])
    folds = [P[:, 0] < mx, P[:, 0] >= mx, P[:, 1] < my, P[:, 1] >= my]
    need = {"translation": 1, "similarity": 2, "affine": 3}
    out = {}
    for model in models:
        errs = []
        for test in folds:
            train = ~test
            if train.sum() < need[model] + 2 or test.sum() < 1:
                errs = None
                break
            A, _ = fit_model(P[train], Q[train], model, w[train], center=P.mean(0))
            r = residuals(A, P[test], Q[test])
            errs.append(np.hypot(r[:, 0], r[:, 1]))
        out[model] = float(np.sqrt(np.mean(np.concatenate(errs) ** 2))) if errs else float("nan")
    return out


def shift_stats(r):
    """Summary of residual local shifts r (n, 2) in um."""
    r = np.asarray(r, float)
    if len(r) == 0:
        return {"n": 0}
    mag = np.hypot(r[:, 0], r[:, 1])
    return {"n": int(len(r)), "rms_um": float(np.sqrt(np.mean(mag ** 2))), "median_um": float(np.median(mag)),
            "p90_um": float(np.percentile(mag, 90)), "max_um": float(mag.max()),
            "std_x_um": float(np.std(r[:, 0])), "std_y_um": float(np.std(r[:, 1]))}


# ----------------------------------------------------------------------------- landmarks (blob centroids)

def blob_centroids(arr, geom, dark=True, radius_um=(0.25, 0.8), hp_um=3.0, threshold=0.05):
    """Centers (world um) of round blobs (Laplacian-of-Gaussian detector), e.g. polymer domains.
    dark=True finds dark blobs. A contrast-independent landmark set: a symmetric blob's center does
    not depend on how bright it is, unlike intensity correlation of shaded features."""
    from skimage.feature import blob_log
    a = np.asarray(arr, float)
    a = np.where(np.isfinite(a), a, np.nanmedian(a))
    p = abs(geom.pixel_size[0])
    a = a - ndi.gaussian_filter(a, hp_um / p)
    lo, hi = np.percentile(a, [1, 99])
    a = np.clip((a - lo) / (hi - lo + 1e-12), 0, 1)
    if dark:
        a = 1 - a
    b = blob_log(a, min_sigma=radius_um[0] / p / 1.414, max_sigma=radius_um[1] / p / 1.414, num_sigma=6, threshold=threshold)
    x, y = geom.pixel_to_world(b[:, 1], b[:, 0])
    return np.stack([x, y], 1)


def match_landmarks(ref_pts, mov_pts, affine, rmax_um=0.5, iters=3):
    """Translation that best maps moved landmarks (nominal coords, placed with `affine`) onto
    reference landmarks: iterated nearest-neighbor matching with shrinking radius, robust median.
    Returns dict(extra_shift_um, n_matched, sem_um, mad_um)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(ref_pts)
    mx, my = apply_affine(affine, mov_pts[:, 0], mov_pts[:, 1])
    M = np.stack([mx, my], 1)
    t = np.zeros(2); r = rmax_um
    for _ in range(iters):
        d, i = tree.query(M + t, distance_upper_bound=r)
        ok = np.isfinite(d)
        if ok.sum() < 5:
            return {"extra_shift_um": [float("nan")] * 2, "n_matched": int(ok.sum())}
        D = ref_pts[i[ok]] - (M[ok] + t)
        t = t + np.median(D, 0)
        r = max(r * 0.6, 0.2)
    d, i = tree.query(M + t, distance_upper_bound=r)
    ok = np.isfinite(d)
    D = ref_pts[i[ok]] - (M[ok] + t)
    mad = 1.4826 * np.median(np.abs(D - np.median(D, 0)), 0)
    t = t + np.mean(D, 0)
    return {"extra_shift_um": [float(t[0]), float(t[1])], "n_matched": int(ok.sum()),
            "sem_um": [float(v) for v in mad / np.sqrt(ok.sum())], "mad_um": [float(v) for v in mad]}


# ----------------------------------------------------------------------------- local (non-affine) correction

def local_field_predict(centers, vectors, pts, bandwidth_um):
    """Smooth displacement field from tile residuals: Gaussian-weighted average (Nadaraya-Watson),
    tapering to zero where no tile is within ~2 bandwidths. centers/vectors (n, 2), pts (m, 2)."""
    C = np.asarray(centers, float); V = np.asarray(vectors, float); X = np.asarray(pts, float)
    out = np.empty_like(X)
    for a in range(0, len(X), 50000):  # chunked: (chunk x n_tiles) weights
        d2 = ((X[a:a + 50000, None, :] - C[None, :, :]) ** 2).sum(-1)
        w = np.exp(-0.5 * d2 / bandwidth_um ** 2)
        ws = w.sum(1, keepdims=True)
        taper = 1 - np.exp(-ws)        # ~1 inside the tile cloud, -> 0 far outside
        out[a:a + 50000] = (w @ V) / np.maximum(ws, 1e-12) * taper
    return out


def local_field_loo(centers, vectors, bandwidth_um):
    """Leave-one-out prediction error (rms, um) of the local field at each tile."""
    C = np.asarray(centers, float); V = np.asarray(vectors, float)
    errs = []
    for i in range(len(C)):
        m = np.ones(len(C), bool); m[i] = False
        p = local_field_predict(C[m], V[m], C[i:i + 1], bandwidth_um)[0]
        errs.append(V[i] - p)
    e = np.array(errs)
    return float(np.sqrt(np.mean((e ** 2).sum(1)))), e


# ----------------------------------------------------------------------------- drivers

def _feats(fn, prep: Prepared):
    """Apply a feature callable fn(img, mask, p) -> (list_of_feature_images, mask)."""
    fs, m = fn(prep.img, prep.mask, prep.grid.p)
    return (fs if isinstance(fs, (list, tuple)) else [fs]), m


def estimate_translation(src_arr, src_geom, dst_arr, dst_geom, p, src_fn, dst_fn, init=None,
                         search_um=None, min_overlap=0.3, exclusion_um=1.0, src_scale=1.0):
    """Global translation of src relative to its nominal stage position, on a grid of pixel p (um).

    src_fn / dst_fn: callables (img, mask, p) -> (feature image or list, valid mask); paired lists
    are averaged in NCC. init: initial 2x3 affine for src (default identity); the search window
    (search_um, half-width) is centered on it. src_scale: optional isotropic scale about the src
    center applied before the search (used for scale scans).
    Returns the peak dict with 'affine' (translation added to init) and 'shift_um' (total shift
    of the src center relative to nominal).
    """
    A0 = identity_affine() if init is None else np.asarray(init, float)
    x0, x1, y0, y1 = src_geom.extent
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if src_scale != 1.0:
        S = np.array([[src_scale, 0, cx * (1 - src_scale)], [0, src_scale, cy * (1 - src_scale)]])
        A0 = compose_affine(A0, S)
    ps = prepare(src_arr, src_geom, p, affine=A0)
    pd = prepare(dst_arr, dst_geom, p)
    fs, ms = _feats(src_fn, ps)
    fd, md = _feats(dst_fn, pd)
    res = ncc_translation(fd, fs, pd.grid, ps.grid, md, ms, min_overlap=min_overlap,
                          search_um=search_um, center_um=(0.0, 0.0), exclusion_um=exclusion_um)
    if res is None:
        return None
    dx, dy = res["shift_um"]
    A = compose_affine(shift_affine(dx, dy), A0)
    tx, ty = apply_affine(A, cx, cy)
    res["affine"] = A
    res["shift_um"] = (float(tx - cx), float(ty - cy))
    res["extra_um"] = (float(dx), float(dy))
    if "second_shift_um" in res:
        res["second_extra_um"] = res["second_shift_um"]
    return res


def tile_analysis(src_arr, src_geom, dst_arr, dst_geom, p, src_fn, dst_fn, affine, tile_um, step_um=None,
                  search_um=1.0, min_ncc=0.15, min_ratio=1.05, min_valid=0.85, exclusion_um=None):
    """Register tiles after a global transform. Returns (tiles, P, Q, ok) where P are tile centers in
    src nominal coords, Q their measured true positions (dst/ref frame) and ok the quality mask."""
    pd = prepare(dst_arr, dst_geom, p)
    src_img, src_mask = sample_on_grid(src_arr, src_geom, pd.grid, affine=affine)
    ps = Prepared(src_img, src_mask, pd.grid, np.asarray(affine, float))
    fs, ms = _feats(src_fn, ps)
    fd, md = _feats(dst_fn, pd)
    tiles = tile_shifts(fd, md, fs, ms, pd.grid, tile_um, step_um, search_um, min_valid=min_valid,
                        exclusion_um=exclusion_um, min_std=0.0)
    if not tiles:
        return tiles, np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, bool)
    C = np.array([t["center"] for t in tiles]); D = np.array([t["shift"] for t in tiles])
    Ainv = invert_affine(affine)
    Px, Py = apply_affine(Ainv, C[:, 0], C[:, 1])
    P = np.stack([Px, Py], 1); Q = C + D
    ok = np.array([t["ok"] and t["ncc"] >= min_ncc and t["ratio"] >= min_ratio for t in tiles])
    for t, o in zip(tiles, ok):
        t["ok"] = bool(o)
    return tiles, P, Q, ok


def select_model(P, Q, weights=None, models=("translation", "similarity", "affine"), rel_gain=0.15, abs_gain_um=0.0):
    """Fit all models; keep a more complex model only if its spatially held-out RMS beats the
    simpler one by > rel_gain (fraction) and > abs_gain_um. Returns dict with the chosen model,
    its affine, inlier mask, per-model held-out RMS and in-sample residual stats."""
    cv = cross_validate(P, Q, weights, models)
    fits = {m: fit_model(P, Q, m, weights) for m in models}
    chosen = models[0]
    for m in models[1:]:
        a, b = cv[chosen], cv[m]
        if np.isfinite(b) and np.isfinite(a) and b < a * (1 - rel_gain) and (a - b) > abs_gain_um:
            chosen = m
    A, inl = fits[chosen]
    r = residuals(A, P, Q)
    return {"model": chosen, "affine": A, "inliers": inl, "cv_rms_um": cv,
            "fits": {m: fits[m][0] for m in models},
            "residual": shift_stats(r[inl]), "residual_all": shift_stats(r), "residual_vectors": r}


# ----------------------------------------------------------------------------- transforms I/O

def load_transforms(path=None) -> dict:
    """Load outputs/registration/transforms.json (written by scripts/run_registration.py)."""
    return json.loads(Path(path or TRANSFORMS_PATH).read_text())


def frame_of(sample: str, key: str, transforms: dict):
    """Return (frame_name, frame_dict) whose channel patterns match `key` (e.g. 'main/afm_trace')."""
    frames = transforms["samples"][sample]["frames"]
    for name, fr in frames.items():
        if any(fnmatch(key, pat) for pat in fr["channels"]):
            return name, fr
    raise KeyError(f"{sample}:{key} is not in any registered frame")


def affine_for(sample: str, key: str, transforms: dict | None = None, allow_nominal=False):
    """2x3 affine (um) taking channel `key`'s nominal coords to the sample's reference frame."""
    transforms = transforms or load_transforms()
    try:
        _, fr = frame_of(sample, key, transforms)
    except KeyError:
        if allow_nominal:
            return identity_affine(), None
        raise
    if fr.get("affine_um") is None:
        if allow_nominal:
            return identity_affine(), fr
        raise KeyError(f"{sample}:{key}: frame has no usable transform ({fr.get('grade')}): {fr.get('justification')}")
    return np.asarray(fr["affine_um"], float), fr


def _sample_name(sample):
    return sample if isinstance(sample, str) else sample.name


def _local(fr, pts):
    lf = (fr or {}).get("local_field")
    if not lf:
        return np.zeros_like(pts)
    return local_field_predict(lf["centers_um"], lf["vectors_um"], pts, lf["bandwidth_um"])


def registered(src, dst, sample, transforms=None, order=1, data=None, allow_nominal=False,
               min_grade="unreliable", local=False):
    """Resample channel `src` (or `data` living on src's grid) onto `dst`'s pixel grid using the
    measured transforms. NaN outside src's footprint, as `fimi.io.resample`.

    sample: Sample object or its name ('brass', 'polymer', 'wire').
    min_grade: refuse (KeyError) if either frame is graded below this ('good' > 'usable' > 'unreliable').
    allow_nominal: fall back to nominal stage coordinates for channels with no measured transform.
    local: also apply the frame's smooth local displacement field (tile residuals after the global
        model), where the run script found it predicts held-out tiles better ('local_field' in json).
    """
    name = _sample_name(sample)
    transforms = transforms or load_transforms()
    A_src, fs = affine_for(name, src.key, transforms, allow_nominal)
    A_dst, fd = affine_for(name, dst.key, transforms, allow_nominal)
    rank = {"good": 2, "usable": 1, "unreliable": 0}
    for fr, key in ((fs, src.key), (fd, dst.key)):
        if fr is not None and rank.get(fr.get("grade", "good"), 0) < rank[min_grade]:
            raise KeyError(f"{name}:{key} registration graded {fr.get('grade')} < {min_grade}: {fr.get('justification')}")
    # dst pixel -> dst nominal world -> reference world -> src nominal world -> src pixel
    ny, nx = dst.shape
    cols, rows = np.meshgrid(np.arange(nx), np.arange(ny))
    wx, wy = dst.pixel_to_world(cols, rows)
    rx, ry = apply_affine(A_dst, wx, wy)
    if local:
        pts = np.stack([rx.ravel(), ry.ravel()], 1)
        pts = pts + _local(fd, pts)                    # dst frame's own local distortion
        pts = pts - _local(fs, pts)                    # undo src frame's local distortion
        rx, ry = pts[:, 0].reshape(rx.shape), pts[:, 1].reshape(ry.shape)
    sx_, sy_ = apply_affine(invert_affine(A_src), rx, ry)
    sc, sr = src.world_to_pixel(sx_, sy_)
    arr = np.asarray(src.data if data is None else data, dtype=float)
    h, w = arr.shape[:2]
    inside = (sc >= 0) & (sc <= w - 1) & (sr >= 0) & (sr <= h - 1)
    nan = np.isnan(arr)
    filled = np.where(nan, np.nanmedian(arr), arr) if nan.any() else arr
    out = ndi.map_coordinates(filled, [sr, sc], order=order, mode="nearest")
    if nan.any():
        inside &= ~(ndi.map_coordinates(nan.astype(float), [sr, sc], order=0, mode="nearest") > 0)
    out[~inside] = np.nan
    return out


def shift_for(sample: str, src_key: str, dst_key: str, transforms=None):
    """Translation part (dx, dy) um to pass as `fimi.io.resample(src, dst, shift_um=...)`.
    Exact when both frames are translation-only; otherwise the shift at the src frame center."""
    transforms = transforms or load_transforms()
    A_s, fs = affine_for(sample, src_key, transforms)
    A_d, _ = affine_for(sample, dst_key, transforms)
    C = compose_affine(invert_affine(A_d), A_s)
    c = (fs or {}).get("center_um", [0.0, 0.0])
    x, y = apply_affine(C, c[0], c[1])
    return float(x - c[0]), float(y - c[1])
