"""AFM-side analysis for the FusionScope datasets (problem 1.22).

What this module provides, all on the AFM pixel grid (no registration to SEM is done here):

* access to channels that exist only in the native `.fsexp` containers (scanner X/Y/Z position,
  error signal, the wire trace pass), via `native_channel` (needs h5py);
* leveling: masked plane / polynomial subtraction and median-of-differences line flattening,
  plus `vendor_line_detrend`, which reproduces the vendor "processed" channels exactly;
* trace/retrace repeatability: `align_fast_axis` + `trace_retrace_agreement`;
* tip-shape limits: nominal cone, Villarrubia blind tip estimation, dilation/erosion,
  tip-limited depth vs feature width;
* scale-aware surface metrics (ISO 25178 style): Sa, Sq, Sz, Ssk, Sku, Sdq, Sdr, PSD, HHCF,
  correlation length, `local_roughness`, Sq vs window size;
* AFM-only segmentation helpers;
* `ground_truth(sample, field)`: best-estimate height, per-pixel uncertainty, validity mask
  with reasons.

Conventions. Heights are in micrometers unless a name says _nm. Arrays are (row, col) with
row = slow-scan axis (stage +y downward in the image) and col = fast-scan axis (stage +x).
All five AFM scans in the package were checked against the scanner X/Y position channels in the
native containers: the fast axis is x (columns) for every scan, the trace pass runs left to
right (+x) and the retrace pass right to left; both are stored left to right. Row 0 is the
first line scanned.

Vendor processing ("Detrend", mode 1, order 1) is a per-line least-squares straight-line
subtraction, unmasked. It is exactly reproduced by `vendor_line_detrend` (residual < 1e-6 nm).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy import optimize

UM_TO_NM = 1000.0

# --------------------------------------------------------------------------------------------
# Native container access (optional; h5py)
# --------------------------------------------------------------------------------------------

# (sample, field) -> (container path relative to the sample root, region group)
NATIVE_FIELDS = {
    ("brass", "main"): ("native_experiment/Hackathon 5.0.fsexp", "1_Region_1"),
    ("polymer", "broad"): ("native_experiment/Hackathon 7.0.fsexp", "4_Region_4"),        # FIRE mode
    ("polymer", "fine_afm"): ("native_experiment/Hackathon 7.0.fsexp", "5_Region_5"),     # contact mode
    ("polymer", "fine_fire"): ("native_experiment/Hackathon 7.0.fsexp", "6_Region_6"),    # FIRE mode
    ("wire", "20um"): ("native_experiment/SuperConductingWire10.fsexp", "3_Region_3"),    # = exported 20 um
    ("wire", "20um_1000px"): ("native_experiment/SuperConductingWire10.fsexp", "2_Region_2"),  # earlier scan, same area
    ("wire", "afm1"): ("native_experiment/SuperConductingWire10.fsexp", "1_Region_1"),    # 20 x 16 um, 800 lines
}


def _have_h5py() -> bool:
    try:
        import h5py  # noqa: F401
        return True
    except ImportError:
        return False


def _layer_channel_name(layer_json: str) -> tuple[str, str]:
    """'AFM Topography (Trace)' -> ('topography', 'trace')."""
    name = json.loads(layer_json).get("name", "")
    if "(" in name:
        base, d = name.rsplit("(", 1)
        d = d.strip(") ").lower()
    else:
        base, d = name, ""
    base = base.replace("AFM", "").strip().lower()
    return base, d


def native_channel(sample: str, fld: str, channel: str = "topography", direction: str = "trace",
                   state: str = "Raw") -> tuple[np.ndarray, dict]:
    """Read one AFM channel from the native .fsexp container.

    channel: topography | error signal | deflection | x position | y position | z position |
             stiffness | adhesion | amplitude | phase  (whatever the region holds)
    direction: trace | retrace;  state: Raw | Processed (only some channels have Processed).
    Returns (array float64, frame_info dict incl. xStart/xEnd/yStart/yEnd and raw scan params).
    """
    import h5py
    from fimi.io import SAMPLE_DIRS

    rel, region = NATIVE_FIELDS[(sample, fld)]
    di = {"trace": 0, "retrace": 1}[direction]
    with h5py.File(SAMPLE_DIRS[sample] / rel, "r") as f:
        frames = f["PipelineData"][region]["SourceFrames"]
        for fr in frames:
            g = frames[fr]
            lay = g.attrs.get("IMAGE_LAYERS_JSON_0")
            if lay is None:
                continue
            base, _ = _layer_channel_name(lay)
            if base != channel:
                continue
            arr = np.asarray(g[state][f"DataIndex_{di}"][()], dtype=float)
            fi = json.loads(g.attrs["FRAME_INFO"])
            return arr, fi
    raise KeyError(f"{channel!r} not found in {sample}/{fld} ({region})")


def native_channels(sample: str, fld: str) -> list[str]:
    import h5py
    from fimi.io import SAMPLE_DIRS

    rel, region = NATIVE_FIELDS[(sample, fld)]
    out = []
    with h5py.File(SAMPLE_DIRS[sample] / rel, "r") as f:
        frames = f["PipelineData"][region]["SourceFrames"]
        for fr in frames:
            lay = frames[fr].attrs.get("IMAGE_LAYERS_JSON_0")
            if lay is not None:
                out.append(_layer_channel_name(lay)[0])
    return out


def scan_params(frame_info: dict) -> dict:
    """Pull the acquisition parameters that matter for data quality out of a FRAME_INFO dict."""
    raw = frame_info.get("meta_data_raw_0") or {}
    keys = ["afm_mode", "afm_lineFrequency", "afm_surfaceSpeed", "afm_pidgains_p", "afm_pidgains_i",
            "afm_setpoint", "afm_setpoint_units", "afm_excitationFrequency", "afm_excitationAmplitude",
            "afm_free_amplitude", "afm_tipType", "afm_tip_radius", "afm_tip_half_angle",
            "afm_tip_spring_constant", "afm_tipResonanceFrequency", "afm_tipSensitivity", "scanDirection"]
    out = {k: raw.get(k) for k in keys if k in raw}
    if not out:  # wire result frames keep params under processed_0
        raw = frame_info.get("meta_data_processed_0") or {}
        out = {k: raw.get(k) for k in keys if k in raw}
    for k in ("xStart", "xEnd", "yStart", "yEnd", "samplesPerLine", "num_lines"):
        if k in frame_info:
            out[k] = frame_info[k]
    return out


AFM_MODE_NAMES = {1: "contact (static deflection feedback)", 2: "tapping (amplitude feedback)",
                  3: "FIRE (off-resonance force-curve mapping)"}

# --------------------------------------------------------------------------------------------
# Leveling
# --------------------------------------------------------------------------------------------


def _norm_coords(shape):
    ny, nx = shape
    y = np.linspace(-1, 1, ny)
    x = np.linspace(-1, 1, nx)
    return np.meshgrid(x, y)


def poly_surface(z: np.ndarray, order: int = 1, mask: np.ndarray | None = None) -> np.ndarray:
    """Least-squares 2-D polynomial (total degree <= order) fitted to z[mask]; returns the surface."""
    X, Y = _norm_coords(z.shape)
    use = np.isfinite(z) if mask is None else (mask & np.isfinite(z))
    terms = [X ** i * Y ** j for i in range(order + 1) for j in range(order + 1 - i)]
    A = np.stack([t[use] for t in terms], axis=1)
    c, *_ = np.linalg.lstsq(A, z[use], rcond=None)
    return sum(ci * t for ci, t in zip(c, terms))


def level_poly(z, order=1, mask=None):
    return z - poly_surface(z, order, mask)


def level_plane(z, mask=None):
    """Subtract the least-squares plane fitted to the pixels in `mask` (True = background)."""
    return level_poly(z, 1, mask)


def robust_background_mask(z: np.ndarray, order: int = 1, k: float = 2.5, n_iter: int = 5,
                           line_correct: bool = False) -> np.ndarray:
    """Iteratively fit a polynomial and exclude |residual| > k * robust sigma.

    Returns True for background pixels (used for fitting), False for features (bumps, pits,
    scratches). With line_correct, a median-of-differences row offset is removed at each
    iteration so that line jumps do not masquerade as features.
    """
    mask = np.isfinite(z)
    zz = z.copy()
    for _ in range(n_iter):
        r = zz - poly_surface(zz, order, mask)
        if line_correct:
            r = r - line_offsets(r, mask)[:, None]
        med = np.median(r[mask])
        s = 1.4826 * np.median(np.abs(r[mask] - med))
        new = np.isfinite(z) & (np.abs(r - med) < k * s)
        if np.array_equal(new, mask):
            break
        mask = new
    return mask


def line_offsets(z: np.ndarray, mask: np.ndarray | None = None, method: str = "median_diff") -> np.ndarray:
    """Per-row offsets (length ny) to subtract from z.

    median_diff: offset[i] - offset[i-1] = median over columns (masked) of z[i] - z[i-1]
                 (Gwyddion's "median of differences"). Preserves features that are not
                 elongated along the fast axis because the median ignores them.
    median:      offset[i] = median of row i (masked).
    """
    ny, nx = z.shape
    m = np.isfinite(z) if mask is None else (mask & np.isfinite(z))
    if method == "median":
        off = np.array([np.median(z[i, m[i]]) if m[i].sum() > 3 else np.nan for i in range(ny)])
        off = np.where(np.isfinite(off), off, np.nanmedian(off))
        return off - np.median(off)
    steps = np.zeros(ny)
    for i in range(1, ny):
        both = m[i] & m[i - 1]
        if both.sum() >= max(5, nx // 20):
            steps[i] = np.median(z[i, both] - z[i - 1, both])
        else:
            fin = np.isfinite(z[i]) & np.isfinite(z[i - 1])
            steps[i] = np.median(z[i, fin] - z[i - 1, fin]) if fin.any() else 0.0
    off = np.cumsum(steps)
    return off - np.median(off)


def level_lines(z, mask=None, method="median_diff"):
    return z - line_offsets(z, mask, method)[:, None]


def vendor_line_detrend(z: np.ndarray, order: int = 1) -> np.ndarray:
    """Per-row least-squares polynomial subtraction with no mask: what the vendor 'Detrend'
    (mode 1, order 1) step does. Rows through a large feature get a wrong offset and tilt."""
    x = np.linspace(-1, 1, z.shape[1])
    V = np.vander(x, order + 1)
    c, *_ = np.linalg.lstsq(V, z.T, rcond=None)
    return z - (V @ c).T


def level_with_mask(z: np.ndarray, scheme: str, bg: np.ndarray) -> np.ndarray:
    """Apply `scheme` to z using a given background mask (to level trace and retrace identically)."""
    if scheme in ("plane", "vendor_line_linear"):
        return level(z, scheme)[0]
    order = {"plane_masked": 1, "poly2_masked": 2, "poly3_masked": 3, "lines_median_diff_masked": 1}[scheme]
    out = level_poly(z, order, bg)
    if scheme.startswith("lines"):
        out = level_lines(out, bg)
    return out - np.median(out[bg])


LEVEL_SCHEMES = ("plane", "plane_masked", "poly2_masked", "poly3_masked", "lines_median_diff_masked",
                 "vendor_line_linear")


def level(z: np.ndarray, scheme: str = "plane_masked", mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Level a height map. Returns (leveled, background_mask_used).

    plane                      plain least-squares plane, all pixels
    plane_masked               plane fitted to robust background (features excluded)
    poly2_masked/poly3_masked  2nd/3rd-order polynomial to robust background (removes bow)
    lines_median_diff_masked   plane_masked, then median-of-differences row offsets on background
    vendor_line_linear         per-row straight line, unmasked (vendor default)
    """
    if scheme == "plane":
        return level_plane(z), np.isfinite(z)
    if scheme == "vendor_line_linear":
        return vendor_line_detrend(z), np.isfinite(z)
    order = {"plane_masked": 1, "poly2_masked": 2, "poly3_masked": 3, "lines_median_diff_masked": 1}[scheme]
    line = scheme.startswith("lines")
    bg = robust_background_mask(z, order=order, line_correct=line) if mask is None else mask
    out = level_poly(z, order, bg)
    if line:
        out = level_lines(out, bg)
        out = out - np.median(out[bg])
    else:
        out = out - np.median(out[bg])
    return out, bg


# --------------------------------------------------------------------------------------------
# Shifts and trace/retrace
# --------------------------------------------------------------------------------------------


def shift_image(z: np.ndarray, dy: float = 0.0, dx: float = 0.0, order: int = 3) -> np.ndarray:
    """out(y, x) = z(y - dy, x - dx); pixels pulled from outside the frame become NaN."""
    out = ndi.shift(np.nan_to_num(z, nan=float(np.nanmedian(z))), (dy, dx), order=order, mode="nearest")
    ny, nx = z.shape
    yy, xx = np.mgrid[:ny, :nx]
    outside = (yy - dy < -0.01) | (yy - dy > ny - 0.99) | (xx - dx < -0.01) | (xx - dx > nx - 0.99)
    out[outside] = np.nan
    if np.isnan(z).any():
        nanm = ndi.shift(np.isnan(z).astype(float), (dy, dx), order=0, mode="nearest") > 0
        out[nanm] = np.nan
    return out


def _rms_after_shift(a, b, dx, crop):
    bs = shift_image(b, 0.0, -dx)   # bs(x) = b(x + dx)
    d = a[:, crop:-crop] - bs[:, crop:-crop]
    d = d - np.nanmedian(d, axis=1, keepdims=True)
    return float(np.sqrt(np.nanmean(d ** 2)))


def align_fast_axis(a: np.ndarray, b: np.ndarray, max_shift_px: float = 6.0, step: float = 0.1,
                    mask: np.ndarray | None = None) -> dict:
    """Find dx (px) such that b(x + dx) best matches a(x) along the fast axis (columns).

    The cost is the RMS of the difference after removing each row's median offset, so line
    offsets do not bias it. A coarse grid search is refined with a bounded scalar minimizer.
    Positive dx: features appear dx pixels further right in b than in a.
    """
    a = np.array(a, float)
    b = np.array(b, float)
    if mask is not None:
        a = np.where(mask, a, np.nan)
        b = np.where(mask, b, np.nan)
    crop = int(np.ceil(max_shift_px)) + 2
    grid = np.arange(-max_shift_px, max_shift_px + step / 2, step)
    costs = np.array([_rms_after_shift(a, b, g, crop) for g in grid])
    i = int(np.argmin(costs))
    lo, hi = grid[max(i - 2, 0)], grid[min(i + 2, len(grid) - 1)]
    res = optimize.minimize_scalar(lambda s: _rms_after_shift(a, b, s, crop), bounds=(lo, hi), method="bounded",
                                   options={"xatol": 1e-3})
    # curvature of the cost around the minimum -> rough 1-sigma of the shift is not well defined;
    # report the cost profile instead
    return {"dx_px": float(res.x), "rms_at_min": float(res.fun), "rms_at_zero": float(_rms_after_shift(a, b, 0.0, crop)),
            "grid_px": grid, "cost": costs}


def estimate_shift_2d(a: np.ndarray, b: np.ndarray, upsample: int = 50, highpass_px: float = 10.0) -> tuple[float, float]:
    """Phase-correlation estimate of (dy, dx) with b(y + dy, x + dx) ~ a(y, x), on high-passed images."""
    from skimage.registration import phase_cross_correlation

    def prep(z):
        z = np.nan_to_num(z - np.nanmedian(z))
        z = z - ndi.gaussian_filter(z, highpass_px)
        w = np.outer(np.hanning(z.shape[0]), np.hanning(z.shape[1]))
        return z * w

    shift, _, _ = phase_cross_correlation(prep(b), prep(a), upsample_factor=upsample, normalization=None)
    # skimage returns the shift that moves the 2nd image (a) onto the 1st (b): features of b sit
    # at a + shift
    return float(shift[0]), float(shift[1])


def _local_rms(d: np.ndarray, size: int) -> np.ndarray:
    fin = np.isfinite(d)
    num = ndi.uniform_filter(np.where(fin, d * d, 0.0), size)
    den = ndi.uniform_filter(fin.astype(float), size)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.sqrt(num / den)
    out[den < 0.3] = np.nan
    return out


def slope_maps(z: np.ndarray, pixel_um: float | tuple) -> tuple[np.ndarray, np.ndarray]:
    """(dz/dx, dz/dy), dimensionless (um/um), central differences."""
    px, py = (pixel_um, pixel_um) if np.isscalar(pixel_um) else (abs(pixel_um[0]), abs(pixel_um[1]))
    gy, gx = np.gradient(z, py, px)
    return gx, gy


def radial_psd(z: np.ndarray, pixel_um: float, nbins: int | None = None, window: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Radially averaged 2-D power spectral density.

    Normalized so that sum(PSD2D) * dk^2 = mean(z^2); returned C(k) (um^4) on spatial frequency
    k (1/um), with Sq^2 ~= integral C(k) 2 pi k dk. NaNs are replaced by 0 after mean removal.
    """
    z = np.nan_to_num(z - np.nanmean(z))
    ny, nx = z.shape
    w = np.outer(np.hanning(ny), np.hanning(nx)) if window else np.ones_like(z)
    F = np.fft.fftshift(np.fft.fft2(z * w))
    psd2 = (np.abs(F) ** 2) * pixel_um ** 2 / (nx * ny) / np.mean(w ** 2)
    ky = np.fft.fftshift(np.fft.fftfreq(ny, pixel_um))
    kx = np.fft.fftshift(np.fft.fftfreq(nx, pixel_um))
    KX, KY = np.meshgrid(kx, ky)
    K = np.hypot(KX, KY)
    dk = 1.0 / (max(nx, ny) * pixel_um)
    kmax = 0.5 / pixel_um
    nb = nbins or int(kmax / dk)
    edges = np.linspace(0, kmax, nb + 1)
    idx = np.digitize(K.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < nb)
    sums = np.bincount(idx[ok], psd2.ravel()[ok], nb)
    cnt = np.bincount(idx[ok], minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = sums / cnt
    kc = 0.5 * (edges[1:] + edges[:-1])
    good = cnt > 0
    return kc[good], c[good]


def psd_1d_fast(z: np.ndarray, pixel_um: float, window: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """One-sided 1-D PSD along the fast axis (rows), averaged over rows; units um^3.
    Normalized so that sum(P) * dk = mean(z^2) (one-sided)."""
    z = np.nan_to_num(z - np.nanmean(z, axis=1, keepdims=True))
    nx = z.shape[1]
    w = np.hanning(nx) if window else np.ones(nx)
    F = np.fft.rfft(z * w, axis=1)
    p = (np.abs(F) ** 2).mean(axis=0) * pixel_um / nx / np.mean(w ** 2)
    p[1:-1] *= 2
    k = np.fft.rfftfreq(nx, pixel_um)
    return k[1:], p[1:]


def trace_retrace_agreement(trace: np.ndarray, retrace: np.ndarray, pixel_um: float,
                            level_scheme: str = "plane_masked", max_shift_px: float = 6.0,
                            slope_bins_deg=(0, 2, 5, 10, 20, 30, 45, 90), local_window_px: int = 5) -> dict:
    """Repeatability of an AFM scan from its forward (trace) and backward (retrace) passes.

    Steps: (1) level each pass with the same scheme; (2) find the fast-axis offset dx between them
    (`align_fast_axis`); (3) shift each pass by half of dx in opposite directions so both sit at
    the mid position; (4) d = trace - retrace. Reported:

    rms_nm               RMS of d over all valid pixels (the best-case agreement any prediction
                         could be scored against)
    rms_rowcorr_nm       same after removing each row's median of d (line-offset part removed)
    sigma_mad_nm         1.4826 * MAD of d (robust, ~noise floor on flat ground)
    rms_flat_nm          RMS of d where the local slope of the mean is < 2 deg (noise floor)
    single_pass_noise_nm rms_flat / sqrt(2) (if the two passes have independent noise)
    mean_uncertainty_nm  rms_nm / 2 (|trace - mean| = |d| / 2)
    rms_vs_slope         RMS of d in bins of local slope (deg) of the mean surface
    lag_um               regression d ~ -2 * lag * dz/dx after alignment (residual lag)
    downhill_uphill      mean error of the trace pass relative to the mean on steep downhill vs
                         uphill pixels in the trace scan direction; |downhill| >> |uphill| with
                         downhill error > 0 indicates parachuting (tip leaves the surface)
    psd                  radial PSD of d and of the mean (um^4), and their ratio
    maps                 mean, diff, local_rms (window local_window_px), aligned trace/retrace
    """
    # Line-offset schemes: row offsets are computed once, on the aligned mean, and subtracted
    # identically from both passes. Leveling each pass separately would let the cumulative
    # (random-walk) error of median-of-differences differ between passes and show up in d as
    # bands that are a leveling artifact, not a measurement disagreement.
    lines = level_scheme.startswith("lines")
    base = "plane_masked" if lines else level_scheme
    t0, bg_t = level(trace, base)
    r0, bg_r = level(retrace, base)
    al = align_fast_axis(t0, r0, max_shift_px=max_shift_px)
    dx = al["dx_px"]
    ta = shift_image(t0, 0.0, dx / 2)    # trace feature moves right by dx/2
    ra = shift_image(r0, 0.0, -dx / 2)   # retrace feature moves left by dx/2
    d = ta - ra
    d = d - np.nanmedian(d)
    m = 0.5 * (ta + ra)
    if lines:
        mf = np.where(np.isfinite(m), m, np.nanmedian(m))
        bgm = robust_background_mask(mf, order=1, line_correct=True)
        off = line_offsets(mf, bgm)[:, None]
        ta, ra, m = ta - off, ra - off, m - off
        c = np.nanmedian(m[bgm])
        ta, ra, m = ta - c, ra - c, m - c
    fin = np.isfinite(d)
    row_off = np.nanmedian(d, axis=1)
    d_rc = d - row_off[:, None]
    gx, gy = slope_maps(np.nan_to_num(m, nan=np.nanmedian(m)), pixel_um)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    flat = fin & (slope_deg < 2.0)

    def rms(v):
        v = v[np.isfinite(v)]
        return float(np.sqrt(np.mean(v ** 2))) if v.size else float("nan")

    out = {
        "dx_px": dx, "dx_nm": dx * pixel_um * UM_TO_NM,
        "rms_before_align_nm": al["rms_at_zero"] * UM_TO_NM, "rms_after_align_rowcorr_nm": al["rms_at_min"] * UM_TO_NM,
        "rms_nm": rms(d) * UM_TO_NM,
        "rms_rowcorr_nm": rms(d_rc) * UM_TO_NM,
        "sigma_mad_nm": float(1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d)))) * UM_TO_NM,
        "rms_flat_nm": rms(d[flat]) * UM_TO_NM,
        "p95_abs_nm": float(np.nanpercentile(np.abs(d), 95)) * UM_TO_NM,
        "p99_abs_nm": float(np.nanpercentile(np.abs(d), 99)) * UM_TO_NM,
        "row_offset_std_nm": float(np.nanstd(row_off)) * UM_TO_NM,
        "flat_fraction": float(flat.sum() / fin.sum()),
        "level_scheme": level_scheme,
    }
    out["single_pass_noise_nm"] = out["rms_flat_nm"] / np.sqrt(2)
    out["mean_uncertainty_nm"] = out["rms_nm"] / 2
    # RMS vs slope
    rows = []
    for lo, hi in zip(slope_bins_deg[:-1], slope_bins_deg[1:]):
        sel = fin & (slope_deg >= lo) & (slope_deg < hi)
        rows.append({"slope_lo_deg": lo, "slope_hi_deg": hi, "n": int(sel.sum()),
                     "rms_nm": rms(d[sel]) * UM_TO_NM if sel.sum() > 20 else None})
    out["rms_vs_slope"] = rows
    # residual lag and downhill/uphill asymmetry (trace runs +x)
    sel = fin & np.isfinite(gx)
    A = np.c_[gx[sel]]
    coef, *_ = np.linalg.lstsq(A, d[sel], rcond=None)
    out["lag_um"] = float(-coef[0] / 2)
    out["corr_d_dzdx"] = float(np.corrcoef(d[sel], gx[sel])[0, 1])
    out["corr_d_dzdy"] = float(np.corrcoef(d[sel], gy[sel])[0, 1])
    e_t = d / 2
    s_thr = np.tan(np.radians(10))
    down = sel & (gx < -s_thr)
    up = sel & (gx > s_thr)
    out["downhill_uphill"] = {
        "slope_threshold_deg": 10, "n_down": int(down.sum()), "n_up": int(up.sum()),
        "trace_error_downhill_nm": float(np.mean(e_t[down])) * UM_TO_NM if down.sum() > 20 else None,
        "trace_error_uphill_nm": float(np.mean(e_t[up])) * UM_TO_NM if up.sum() > 20 else None,
    }
    k, p_d = radial_psd(d, pixel_um)
    _, p_m = radial_psd(m, pixel_um)
    out["psd"] = {"k_per_um": k, "psd_diff": p_d, "psd_mean": p_m}
    # spatial-frequency-resolved disagreement: RMS of d in octave bands of wavelength
    bands = []
    kk = k
    edges = 0.5 / pixel_um / 2.0 ** np.arange(0, 9)[::-1]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel_k = (kk >= lo) & (kk < hi)
        if sel_k.sum() == 0:
            continue
        dk = np.gradient(kk)[sel_k]
        pw_d = float(np.sum(p_d[sel_k] * 2 * np.pi * kk[sel_k] * dk))
        pw_m = float(np.sum(p_m[sel_k] * 2 * np.pi * kk[sel_k] * dk))
        bands.append({"wavelength_um_lo": 1 / hi, "wavelength_um_hi": 1 / lo,
                      "rms_diff_nm": np.sqrt(max(pw_d, 0)) * UM_TO_NM, "rms_mean_nm": np.sqrt(max(pw_m, 0)) * UM_TO_NM,
                      "snr_amplitude": float(np.sqrt(pw_m / (pw_d / 4))) if pw_d > 0 else None})
    out["bands"] = bands
    out["maps"] = {"mean": m, "diff": d, "local_rms": _local_rms(d, local_window_px), "trace": ta, "retrace": ra,
                   "slope_deg": slope_deg}
    out["align"] = al
    return out


# --------------------------------------------------------------------------------------------
# Tip
# --------------------------------------------------------------------------------------------


def nominal_tip(pixel_um: float, half_angle_deg: float = 35.0, radius_um: float = 0.005,
                half_size_px: int = 5) -> np.ndarray:
    """Tip function P(d) <= 0 with P(0) = 0 (apex) for a cone of given half angle capped by a
    sphere of radius radius_um, sampled on the image grid. -P(d) is the height of the tip
    surface above the apex at lateral offset d; the image is I(x) = max_d [S(x + d) + P(d)]."""
    r = np.arange(-half_size_px, half_size_px + 1) * pixel_um
    X, Y = np.meshgrid(r, r)
    R = np.hypot(X, Y)
    a = np.radians(half_angle_deg)
    rt = radius_um * np.cos(a)  # tangent point of sphere and cone
    sphere = radius_um - np.sqrt(np.clip(radius_um ** 2 - R ** 2, 0, None))
    cone = (R - rt) / np.tan(a) + (radius_um - radius_um * np.sin(a))
    h = np.where(R <= rt, sphere, cone)
    return -(h - h.min())


def _shifted(z, dy, dx, fill):
    """out(y, x) = z(y + dy, x + dx), padded with fill."""
    ny, nx = z.shape
    out = np.full_like(z, fill)
    ys = slice(max(0, -dy), min(ny, ny - dy))
    xs = slice(max(0, -dx), min(nx, nx - dx))
    ys2 = slice(max(0, dy), min(ny, ny + dy))
    xs2 = slice(max(0, dx), min(nx, nx + dx))
    out[ys, xs] = z[ys2, xs2]
    return out


def dilate(surface: np.ndarray, tip: np.ndarray) -> np.ndarray:
    """Simulated AFM image: I(x) = max_d [S(x + d) + P(d)]."""
    h = tip.shape[0] // 2
    out = np.full_like(surface, -np.inf)
    for iy in range(tip.shape[0]):
        for ix in range(tip.shape[1]):
            if not np.isfinite(tip[iy, ix]):
                continue
            out = np.maximum(out, _shifted(surface, iy - h, ix - h, -np.inf) + tip[iy, ix])
    return out


def erode(image: np.ndarray, tip: np.ndarray) -> np.ndarray:
    """Certainty-bound reconstruction: S_r(x) = min_d [I(x - d) - P(d)] >= true surface."""
    h = tip.shape[0] // 2
    out = np.full_like(image, np.inf)
    for iy in range(tip.shape[0]):
        for ix in range(tip.shape[1]):
            if not np.isfinite(tip[iy, ix]):
                continue
            out = np.minimum(out, _shifted(image, -(iy - h), -(ix - h), np.inf) - tip[iy, ix])
    return out


def blind_tip(image: np.ndarray, half_size_px: int = 5, thresh: float = 0.0, n_iter: int = 30,
              max_points: int = 4000, prominence: float | None = None) -> tuple[np.ndarray, dict]:
    """Villarrubia (1997) blind tip estimation, evaluated at local maxima of the image.

    Tip function P(d) <= 0, P(0) = 0; image I = S dilated by P; reconstruction S_r = I eroded by P
    is an upper bound of the true surface. At image point x the tip touched the surface at an
    unknown offset d*; admissible offsets are those consistent with the current reconstruction,
    C(x) = {d*: S_r(x + d*) + thresh >= I(x) - P(d*)}. For every admissible contact the tip must
    fit under the image, giving P(d) <= max_{d* in C(x)} [I(x + d* - d) - I(x) + P(d*)].
    The min over points x refines P; iterate from the bluntest tip (P = 0) until stable.
    `thresh` (um) absorbs image noise (use ~3x the single-pass noise). The estimate is an outer
    bound: the real tip is at least this sharp. Feedback smoothing makes it blunter, so it is the
    *effective* probe of this image, not the physical apex.
    """
    h = half_size_px
    n = 2 * h + 1
    z = image - np.nanmedian(image)
    z = np.nan_to_num(z, nan=np.nanmin(z))
    mx = ndi.maximum_filter(z, size=n)
    mn = ndi.minimum_filter(z, size=n)
    cand = (z == mx)
    cand[: 2 * h] = cand[-2 * h:] = False
    cand[:, : 2 * h] = cand[:, -2 * h:] = False
    prom = z - mn
    if prominence is not None:
        cand &= prom > prominence
    ys, xs = np.nonzero(cand)
    if len(ys) > max_points:
        order = np.argsort(prom[ys, xs])[::-1][:max_points]
        ys, xs = ys[order], xs[order]
    # patches of size (4h+1)^2 around each point: I(x + e), e in [-2h, 2h]
    e = np.arange(-2 * h, 2 * h + 1)
    patches = z[ys[:, None, None] + e[None, :, None], xs[:, None, None] + e[None, None, :]]
    center = z[ys, xs]
    eh = np.arange(-h, h + 1)
    P = np.zeros((n, n))
    it = 0
    for it in range(n_iter):
        sr = erode(z, P)
        srp = sr[ys[:, None, None] + eh[None, :, None], xs[:, None, None] + eh[None, None, :]]
        adm = srp + thresh >= center[:, None, None] - P[None]          # (N, n, n) admissible d*
        adm[:, h, h] = True
        Pn = P.copy()
        for dy in range(-h, h + 1):
            for dx in range(-h, h + 1):
                if dy == 0 and dx == 0:
                    continue
                sub = patches[:, h - dy: h - dy + n, h - dx: h - dx + n] + P[None]   # I(x + d* - d) + P(d*)
                sub = np.where(adm, sub, -np.inf)
                bound = np.max(sub, axis=(1, 2)) - center + thresh
                Pn[dy + h, dx + h] = min(P[dy + h, dx + h], float(np.min(bound)))
        Pn[h, h] = 0.0
        if np.allclose(Pn, P, atol=1e-7):
            P = Pn
            break
        P = Pn
    return P, {"n_points": int(len(ys)), "iterations": it + 1, "thresh_um": thresh}


def tip_profile_stats(tip: np.ndarray, pixel_um: float) -> dict:
    """Effective sidewall slope and reachable depth vs trench width from a tip function."""
    h = tip.shape[0] // 2
    rows = []
    for k in range(1, h + 1):
        ring = []
        for dy in range(-k, k + 1):
            for dx in range(-k, k + 1):
                if max(abs(dy), abs(dx)) == k:
                    ring.append(-tip[dy + h, dx + h] / np.hypot(dy, dx))
        # depth reachable in a trench of width 2*k*px oriented along x or y (worst axis)
        depth = min(-tip[h, h + k], -tip[h, h - k], -tip[h + k, h], -tip[h - k, h])
        rows.append({"offset_px": k, "offset_um": k * pixel_um, "trench_width_um": 2 * k * pixel_um,
                     "reachable_depth_nm": depth * UM_TO_NM,
                     "mean_wall_slope": float(np.mean(ring)) / pixel_um})
    near = rows[0]["mean_wall_slope"]
    return {"profile": rows, "wall_angle_deg_first_px": float(np.degrees(np.arctan(near)))}


# --------------------------------------------------------------------------------------------
# Surface metrics
# --------------------------------------------------------------------------------------------


def roughness(z: np.ndarray, pixel_um: float, mask: np.ndarray | None = None) -> dict:
    """ISO 25178-style areal parameters of an already-leveled height map (um).

    Sa  mean absolute height; Sq RMS height; Sp/Sv max peak / max pit depth; Sz = Sp + Sv;
    Ssk skewness; Sku kurtosis (3 for Gaussian); Sdq RMS gradient; Sdr developed interfacial
    area ratio (%), the extra surface area relative to the projected area.
    Statistics use pixels in `mask` (default all finite); the mean over them is removed first.
    """
    use = np.isfinite(z) if mask is None else (mask & np.isfinite(z))
    v = z[use] - np.mean(z[use])
    sq = float(np.sqrt(np.mean(v ** 2)))
    out = {
        "Sa_nm": float(np.mean(np.abs(v))) * UM_TO_NM,
        "Sq_nm": sq * UM_TO_NM,
        "Sp_nm": float(v.max()) * UM_TO_NM,
        "Sv_nm": float(-v.min()) * UM_TO_NM,
        "Ssk": float(np.mean(v ** 3) / sq ** 3) if sq > 0 else float("nan"),
        "Sku": float(np.mean(v ** 4) / sq ** 4) if sq > 0 else float("nan"),
    }
    out["Sz_nm"] = out["Sp_nm"] + out["Sv_nm"]
    zz = np.where(np.isfinite(z), z, np.nanmedian(z))
    # forward differences on pixel cells, as in ISO 25178-2
    gx = np.diff(zz, axis=1)[:-1, :] / pixel_um
    gy = np.diff(zz, axis=0)[:, :-1] / pixel_um
    cell = use[:-1, :-1] & use[1:, :-1] & use[:-1, 1:]
    g2 = gx[cell] ** 2 + gy[cell] ** 2
    out["Sdq"] = float(np.sqrt(np.mean(g2)))
    out["Sdq_deg"] = float(np.degrees(np.arctan(out["Sdq"])))
    out["Sdr_pct"] = float(np.mean(np.sqrt(1 + g2) - 1) * 100)
    out["n_px"] = int(use.sum())
    return out


def hhcf_fast(z: np.ndarray, pixel_um: float, max_lag_px: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Height-height correlation function along the fast axis: H(r) = <(z(x + r) - z(x))^2>
    averaged over rows (fast-axis only, so slow-axis line offsets do not enter). um^2."""
    ny, nx = z.shape
    L = max_lag_px or nx // 2
    lags = np.unique(np.round(np.logspace(0, np.log10(L), 60)).astype(int))
    H = np.array([np.nanmean((z[:, l:] - z[:, :-l]) ** 2) for l in lags])
    return lags * pixel_um, H


def fit_hhcf(r_um: np.ndarray, H: np.ndarray) -> dict:
    """Fit H(r) = 2 sigma^2 (1 - exp(-(r / xi)^(2 alpha))). Returns sigma (nm), xi (um), alpha."""
    good = np.isfinite(H) & (H > 0)
    r, h = r_um[good], H[good]

    def model(p, r):
        s, xi, a = p
        return 2 * s ** 2 * (1 - np.exp(-(r / xi) ** (2 * a)))

    def resid(p):
        return np.log(model(p, r) + 1e-30) - np.log(h)

    s0 = np.sqrt(h[-5:].mean() / 2)
    target = h[-5:].mean() * (1 - np.exp(-1))
    xi0 = r[np.argmin(np.abs(h - target))]
    try:
        res = optimize.least_squares(resid, [s0, xi0, 0.8], bounds=([1e-6, r[0] / 10, 0.1], [10, r[-1] * 10, 1.0]))
        s, xi, a = res.x
        return {"sigma_nm": float(s) * UM_TO_NM, "xi_um": float(xi), "alpha": float(a),
                "rms_log_resid": float(np.sqrt(np.mean(res.fun ** 2)))}
    except Exception as e:  # pragma: no cover
        return {"error": str(e)}


def acf_length_fast(z: np.ndarray, pixel_um: float, level_frac: float = 1 / np.e) -> float:
    """Distance (um) at which the fast-axis autocorrelation (row-mean removed) falls to level_frac."""
    zz = np.nan_to_num(z - np.nanmean(z, axis=1, keepdims=True))
    nx = zz.shape[1]
    F = np.fft.rfft(zz, n=2 * nx, axis=1)
    acf = np.fft.irfft(np.abs(F) ** 2, axis=1)[:, :nx].mean(axis=0)
    acf = acf / np.arange(nx, 0, -1)
    acf = acf / acf[0]
    below = np.nonzero(acf < level_frac)[0]
    if not below.size:
        return float("nan")
    i = below[0]
    # linear interpolation between i-1 and i
    f = (acf[i - 1] - level_frac) / (acf[i - 1] - acf[i])
    return float((i - 1 + f) * pixel_um)


def local_roughness(height: np.ndarray, pixel_um: float, window_um: float, edge_nan: bool = True) -> np.ndarray:
    """Sq (um) in a square sliding window of side window_um after removing a best-fit plane
    within each window (local leveling). Computed in closed form with box filters:
    var_resid = var(z) - cov(z, x)^2 / var(x) - cov(z, y)^2 / var(y) (x, y orthogonal in a
    centered square window). Pixels closer than half a window to the edge are NaN if edge_nan.
    """
    w = max(3, int(round(window_um / pixel_um)) | 1)  # odd
    z = np.where(np.isfinite(height), height, np.nanmedian(height)).astype(float)
    z = z - z.mean()
    ny, nx = z.shape
    Y, X = np.mgrid[:ny, :nx].astype(float)
    f = lambda a: ndi.uniform_filter(a, w, mode="reflect")
    mz, mzz = f(z), f(z * z)
    mxz = f(X * z) - X * mz        # E[(x - xc) z] with E[x - xc] = 0 in the centered window
    myz = f(Y * z) - Y * mz
    varx = (w * w - 1) / 12.0
    var = mzz - mz ** 2 - (mxz ** 2) / varx - (myz ** 2) / varx
    out = np.sqrt(np.clip(var, 0, None))
    if edge_nan:
        h = w // 2
        out[:h] = out[-h:] = np.nan
        out[:, :h] = out[:, -h:] = np.nan
    return out


def sq_vs_window(z: np.ndarray, pixel_um: float, windows_um, local_level: str = "plane") -> list[dict]:
    """Sq of non-overlapping square tiles of each size, each tile leveled by its own plane
    (or not, local_level='none'). Shows how 'roughness' depends on the measurement window."""
    out = []
    ny, nx = z.shape
    for L in windows_um:
        w = int(round(L / pixel_um))
        if w < 4 or w > min(ny, nx):
            continue
        vals = []
        for y0 in range(0, ny - w + 1, w):
            for x0 in range(0, nx - w + 1, w):
                t = z[y0:y0 + w, x0:x0 + w]
                if np.isnan(t).mean() > 0.2:
                    continue
                t = level_plane(t) if local_level == "plane" else t - np.nanmean(t)
                vals.append(float(np.sqrt(np.nanmean(t ** 2))))
        vals = np.array(vals)
        out.append({"window_um": w * pixel_um, "n_tiles": int(vals.size),
                    "Sq_mean_nm": float(vals.mean()) * UM_TO_NM, "Sq_std_nm": float(vals.std()) * UM_TO_NM,
                    "Sq_min_nm": float(vals.min()) * UM_TO_NM, "Sq_max_nm": float(vals.max()) * UM_TO_NM,
                    "Sq_median_nm": float(np.median(vals)) * UM_TO_NM,
                    "Sq_p16_p84_nm": (np.percentile(vals, [16, 84]) * UM_TO_NM).tolist()})
    return out


def metrics_with_uncertainty(trace_lv: np.ndarray, retrace_lv: np.ndarray, pixel_um: float,
                             mask: np.ndarray | None = None, n_sub: int = 2) -> dict:
    """Roughness metrics of the trace/retrace mean, with two uncertainty estimates per metric:
    u_tr  = |metric(trace) - metric(retrace)| / 2      (measurement repeatability)
    sd_sub = std over n_sub x n_sub sub-windows of the mean (spatial heterogeneity, at the
             sub-window scale; NOT an error of the full-field value)."""
    mean = 0.5 * (trace_lv + retrace_lv)
    rm = roughness(mean, pixel_um, mask)
    rt = roughness(trace_lv, pixel_um, mask)
    rr = roughness(retrace_lv, pixel_um, mask)
    ny, nx = mean.shape
    subs = []
    for i in range(n_sub):
        for j in range(n_sub):
            sl = (slice(i * ny // n_sub, (i + 1) * ny // n_sub), slice(j * nx // n_sub, (j + 1) * nx // n_sub))
            sub = level_plane(mean[sl], None if mask is None else mask[sl])
            subs.append(roughness(sub, pixel_um, None if mask is None else mask[sl]))
    out = {}
    for k in rm:
        if k == "n_px":
            continue
        sv = np.array([s[k] for s in subs])
        out[k] = {"value": rm[k], "u_trace_retrace": abs(rt[k] - rr[k]) / 2,
                  "sd_subwindows": float(np.std(sv, ddof=1)), "subwindow_values": [float(x) for x in sv]}
    return out


# --------------------------------------------------------------------------------------------
# Segmentation helpers
# --------------------------------------------------------------------------------------------


def local_background(z: np.ndarray, pixel_um: float, scale_um: float, debias: bool = True) -> np.ndarray:
    """Rolling-ball-like background: gray opening with a disk of diameter `scale_um`, then a
    box smoothing. A gray opening follows the *lower envelope* of the noise, so on a noisy
    flat surface it sits ~1-2 sigma below the mean; with debias=True the sigma-clipped median of
    (z - opening) is added back so that the background passes through the noise mode and
    heights above it are not inflated by the noise."""
    from skimage.morphology import disk

    r = max(1, int(round(scale_um / pixel_um / 2)))
    zz = np.nan_to_num(z, nan=np.nanmedian(z))
    bg = ndi.uniform_filter(ndi.grey_opening(zz, footprint=disk(r)), 2 * r + 1)
    if debias:
        res = zz - bg
        m = np.median(res)
        for _ in range(5):
            mad = 1.4826 * np.median(np.abs(res - m)) + 1e-12
            m = np.median(res[np.abs(res - m) < 3 * mad])
        bg = bg + m
    return bg


def segment_blobs(z: np.ndarray, pixel_um: float, threshold: float, min_area_px: int = 5,
                  bg: np.ndarray | None = None, extra: dict | None = None, smooth_px: float = 0.0,
                  min_minor_px: float = 0.0) -> tuple[np.ndarray, list[dict]]:
    """Label connected regions where (z - bg) > threshold (um). The threshold is applied to
    (z - bg) smoothed with a Gaussian of `smooth_px` (0 = none); heights are measured on the
    unsmoothed difference. Objects smaller than `min_area_px` or with a minor axis below
    `min_minor_px` (e.g. one-row streaks from line noise) are dropped. Returns labels and a list
    of per-object properties: centroid (px), area (um^2), equivalent diameter (um), max / mean
    height above background (nm), volume (um^3), and median of any `extra` maps inside."""
    from skimage.measure import label, regionprops

    hz = z - (0 if bg is None else bg)
    hs = ndi.gaussian_filter(np.nan_to_num(hz), smooth_px) if smooth_px > 0 else hz
    lab = label(hs > threshold)
    props = []
    keep = np.zeros(lab.max() + 1, bool)
    for p in regionprops(lab):
        if p.area < min_area_px or p.axis_minor_length < min_minor_px:
            continue
        keep[p.label] = True
        sl = lab == p.label
        vals = hz[sl]
        d = {"label": int(p.label), "cy": float(p.centroid[0]), "cx": float(p.centroid[1]),
             "area_um2": float(p.area * pixel_um ** 2), "eq_diam_um": float(p.equivalent_diameter_area * pixel_um),
             "height_max_nm": float(np.nanmax(vals)) * UM_TO_NM, "height_mean_nm": float(np.nanmean(vals)) * UM_TO_NM,
             "volume_um3": float(np.nansum(vals) * pixel_um ** 2), "eccentricity": float(p.eccentricity),
             "orientation_deg": float(np.degrees(p.orientation)), "major_um": float(p.axis_major_length * pixel_um),
             "minor_um": float(p.axis_minor_length * pixel_um), "touches_edge": bool(
                 p.bbox[0] == 0 or p.bbox[1] == 0 or p.bbox[2] == z.shape[0] or p.bbox[3] == z.shape[1])}
        for name, arr in (extra or {}).items():
            d[name] = float(np.nanmedian(arr[sl]))
        props.append(d)
    lab = np.where(keep[lab], lab, 0)
    return lab, props


def ridge_filter(z: np.ndarray, sigmas_px=(1.0, 1.5, 2.0, 3.0), black: bool = True) -> np.ndarray:
    """Sato tubeness of the height map: highlights narrow valleys (black=True, e.g. scratches)."""
    from skimage.filters import sato

    zz = np.nan_to_num(z, nan=np.nanmedian(z))
    return sato(zz, sigmas=sigmas_px, black_ridges=black, mode="reflect")


def gmm_levels(values: np.ndarray, max_k: int = 3, seed: int = 0, n_max: int = 60000) -> dict:
    """Fit 1..max_k component Gaussian mixtures to a height distribution; BIC per k."""
    from sklearn.mixture import GaussianMixture

    v = values[np.isfinite(values)].reshape(-1, 1)
    rng = np.random.default_rng(seed)
    if len(v) > n_max:
        v = v[rng.choice(len(v), n_max, replace=False)]
    res = {}
    for k in range(1, max_k + 1):
        g = GaussianMixture(k, random_state=seed, n_init=3).fit(v)
        order = np.argsort(g.means_.ravel())
        res[k] = {"bic": float(g.bic(v)), "means": g.means_.ravel()[order].tolist(),
                  "sigmas": np.sqrt(g.covariances_.ravel()[order]).tolist(), "weights": g.weights_[order].tolist()}
    best = min(res, key=lambda k: res[k]["bic"])
    return {"by_k": res, "best_k": int(best)}


def bootstrap_ratio(a: np.ndarray, b: np.ndarray, n: int = 400, seed: int = 0, stat=np.median) -> dict:
    """stat(a) / stat(b) with a percentile bootstrap 95 % interval (resampling values)."""
    rng = np.random.default_rng(seed)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    r0 = float(stat(a) / stat(b))
    rs = []
    for _ in range(n):
        rs.append(stat(rng.choice(a, a.size)) / stat(rng.choice(b, b.size)))
    lo, hi = np.percentile(rs, [2.5, 97.5])
    return {"ratio": r0, "ci95": [float(lo), float(hi)]}


def match_points(p: np.ndarray, q: np.ndarray, max_dist: float) -> np.ndarray:
    """Greedy nearest-neighbor matching of point sets (N,2) and (M,2); returns index pairs."""
    from scipy.spatial import cKDTree

    if len(p) == 0 or len(q) == 0:
        return np.zeros((0, 2), int)
    t = cKDTree(q)
    d, j = t.query(p, distance_upper_bound=max_dist)
    pairs = []
    used = set()
    for i in np.argsort(d):
        if not np.isfinite(d[i]) or j[i] in used:
            continue
        used.add(j[i])
        pairs.append((i, j[i]))
    return np.array(pairs, int).reshape(-1, 2)


def fit_similarity(src: np.ndarray, dst: np.ndarray) -> dict:
    """Least-squares similarity transform dst ~ s R src + t (points as (y, x)). Returns
    scale, rotation (deg), translation, residual RMS."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.eye(2)
    D[1, 1] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / np.sum(a ** 2)
    t = md - s * R @ ms
    res = dst - (s * (R @ src.T).T + t)
    ang = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return {"scale": float(s), "rotation_deg": float(ang), "t_yx": t.tolist(),
            "rms_resid": float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)))), "n": int(len(src))}


# --------------------------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------------------------

REASON_BITS = {
    "edge": 1,               # within the alignment shift of the frame edge (one pass missing), or a
                             # scanner-turnaround column (measured x step < 50 % of nominal)
    "disagree": 2,           # |trace - retrace| > 4 x robust sigma of the difference
    "steep": 4,              # local slope > 45 deg: near the tip sidewall (55 deg nominal), feedback-limited
    "tip_limited": 8,        # image - erosion(image, blind-estimated tip) > 2 x single-pass noise
    "line_artifact": 16,     # row whose trace/retrace RMS is > 3 x the median row RMS, or a row of the
                             # frame-start settling transient
    "parachute_zone": 32,    # within 3 px downstream (in either scan direction) of a drop > 30 deg
    "lost_contact": 64,      # error signal of either pass at >= 90 % of its free-cantilever value
                             # (contact: error ~ +setpoint, deflection ~ 0; tapping: amplitude ~ free
                             # amplitude): the tip was off the surface or unloaded (contact/tapping only)
}


@dataclass
class GroundTruth:
    height: np.ndarray            # um, leveled mean of aligned trace and retrace
    uncertainty: np.ndarray       # um, 1-sigma per pixel
    valid: np.ndarray             # bool, no reason flag set
    reasons: np.ndarray           # uint8 bitmask, see reason_bits
    reason_bits: dict
    pixel_um: tuple               # (dx, dy)
    extent: tuple                 # (x0, x1, y0, y1) um, nominal stage coordinates
    source: str
    info: dict = field(default_factory=dict)


def _gt_inputs(sample: str, fld: str, source: str | None):
    """Return (trace_raw, retrace_raw, pixel_um, extent, source description, notes)."""
    from fimi.io import load_sample

    s = load_sample(sample)
    notes = []
    if sample == "brass" and fld == "main":
        t, r = s["main/afm_trace_raw"], s["main/afm_retrace_raw"]
        return t.data.astype(float), r.data.astype(float), t.pixel_size, t.extent, "brass main afm_trace_raw/afm_retrace_raw", notes
    if sample == "polymer" and fld == "fine":
        src = source or "fire"
        if src == "fire":
            t, r = s["fine/fire_topography_trace"], s["fine/fire_topography_retrace"]
        else:
            t, r = s["fine/afm_topography_trace"], s["fine/afm_topography_retrace"]
            notes.append("contact-mode scan: strong feedback artifacts in the lower ~20 % of the frame")
        return t.data.astype(float), r.data.astype(float), t.pixel_size, t.extent, f"polymer fine {src} topography raw", notes
    if sample == "polymer" and fld == "broad":
        t, r = s["broad/afm_topography_trace"], s["broad/afm_topography_retrace"]
        if _have_h5py():
            tr, _ = native_channel("polymer", "broad", "topography", "trace", "Raw")
            rr, _ = native_channel("polymer", "broad", "topography", "retrace", "Raw")
            return tr, rr, t.pixel_size, t.extent, "polymer broad FIRE topography raw (native container)", notes
        notes.append("h5py missing: using vendor per-line-detrended export (line leveling biases relief)")
        return t.data.astype(float), r.data.astype(float), t.pixel_size, t.extent, "polymer broad export (processed)", notes
    if sample == "wire" and fld == "20um":
        r = s["20um/afm_topography_retrace"]
        if _have_h5py():
            tr, _ = native_channel("wire", "20um", "topography", "trace", "Raw")
            rr, _ = native_channel("wire", "20um", "topography", "retrace", "Raw")
            return tr, rr, r.pixel_size, r.extent, "wire 20 um topography raw trace+retrace (native container)", notes
        notes.append("h5py missing: retrace only; uncertainty from the noise floor measured in run_afm")
        return None, r.data.astype(float), r.pixel_size, r.extent, "wire 20 um retrace export", notes
    if sample == "wire" and fld == "60um":
        raise ValueError(
            "wire '60um/afm_topography_retrace' is the 20 um AFM scan (Region 3 retrace, plane-leveled) stored in a "
            "60 um correlation frame: its 60 um extent is wrong. Use ground_truth('wire', '20um'); the 20 um scan "
            "sits at offset (24.19, 37.08) um inside the 60 um SE/EDS field at scale 1/3 (vendor correlation params).")
    raise KeyError(f"no AFM ground truth for {sample}/{fld}")


def lost_contact_maps(sample: str, native_fld: str, frac: float = 0.9) -> dict | None:
    """Pixels where the feedback error signal sits at its free-cantilever value, per pass.

    Contact mode: error = setpoint - deflection, so a tip that has left the surface (zero
    deflection) reads error ~ +setpoint. Tapping: a tip that no longer touches oscillates at the
    free amplitude, so error ~ free_amplitude - setpoint. Pixels with error >= frac x that value
    are flagged. This is the direct signature of parachuting (tip falling behind on a downhill
    edge: a straight-line z ramp while the error stays pinned). Returns None for FIRE mode, where
    the error channel has a different meaning. Arrays are on the stored (unshifted) grid."""
    et, fi = native_channel(sample, native_fld, "error signal", "trace")
    er, _ = native_channel(sample, native_fld, "error signal", "retrace")
    prm = scan_params(fi)
    mode = prm.get("afm_mode")
    sp = float(prm.get("afm_setpoint") or np.nan)
    if mode == 1:
        off = sp
    elif mode == 2 and prm.get("afm_free_amplitude"):
        off = float(prm["afm_free_amplitude"]) - sp
    else:
        return None
    thr = frac * off / UM_TO_NM
    return {"trace": et >= thr, "retrace": er >= thr, "free_value_nm": off, "threshold_nm": frac * off,
            "mode": AFM_MODE_NAMES.get(mode, str(mode))}


def _native_key(sample: str, fld: str, source: str | None):
    if sample == "polymer" and fld == "fine":
        return ("polymer", "fine_fire" if (source or "fire") == "fire" else "fine_afm")
    return {("brass", "main"): ("brass", "main"), ("polymer", "broad"): ("polymer", "broad"),
            ("wire", "20um"): ("wire", "20um")}.get((sample, fld))


def ground_truth(sample: str, fld: str, source: str | None = None, level_scheme: str = "lines_median_diff_masked",
                 use_blind_tip: bool = True) -> GroundTruth:
    """Best-estimate AFM height on the AFM grid with per-pixel uncertainty and validity.

    height       leveled mean of trace and retrace after aligning them along the fast axis
                 (each shifted by half the measured offset). Leveling: `level_scheme`
                 (default: plane fitted to the robust background with features excluded, then
                 median-of-differences row offsets computed on background pixels only; this
                 removes the frame-start z transient and line jumps but keeps features that are
                 not elongated along x). The row offsets are computed on the aligned mean and
                 applied identically to both passes, so leveling does not enter trace - retrace.
                 Median of background = 0. Rows of the frame-start transient stay flagged
                 (line_artifact) even though their offset is removed.
    uncertainty  sqrt(u_rep^2 + u_tip^2): u_rep = local RMS (5x5 px) of trace - retrace, / 2;
                 u_tip = image - erosion(image, effective tip) where the tip shape enters.
                 Does not include the z-scale calibration (see info['z_scale_note']).
    valid        no reason bit set; `reasons` holds the bitmask (REASON_BITS).
    For polymer/fine the default source is the FIRE-mode topography (source='afm' gives the
    contact-mode scan).
    """
    tr, rr, (pxx, pxy), extent, src, notes = _gt_inputs(sample, fld, source)
    px = abs(pxx)
    info = {"notes": notes, "level_scheme": level_scheme,
            "z_scale_note": "heights come from the z scanner; the probe deflection sensitivity (flagged "
                            "uncalibrated) does not enter the topography channel, only error/force channels"}
    if tr is None:  # single pass
        h, _ = level(rr, level_scheme)
        sig = np.full_like(h, np.nan)
        reasons = np.zeros(h.shape, np.uint8)
        return GroundTruth(h, sig, np.ones(h.shape, bool), reasons, REASON_BITS, (pxx, pxy), extent, src, info)
    tra = trace_retrace_agreement(tr, rr, px, level_scheme=level_scheme)
    m, d = tra["maps"]["mean"], tra["maps"]["diff"]
    reasons = np.zeros(m.shape, np.uint8)
    reasons[~np.isfinite(m)] |= REASON_BITS["edge"]
    # edge columns lost to the half shifts
    e = int(np.ceil(abs(tra["dx_px"]) / 2)) + 1
    reasons[:, :e] |= REASON_BITS["edge"]
    reasons[:, -e:] |= REASON_BITS["edge"]
    sig_d = tra["sigma_mad_nm"] / UM_TO_NM
    reasons[np.abs(np.nan_to_num(d)) > 4 * sig_d] |= REASON_BITS["disagree"]
    mm = np.where(np.isfinite(m), m, np.nanmedian(m))
    gx, gy = slope_maps(mm, px)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    reasons[slope > 45] |= REASON_BITS["steep"]
    # rows with abnormal disagreement, and the frame-start settling transient (row offsets that
    # have not yet reached the level of rows 20-60)
    row_rms = np.sqrt(np.nanmean(d ** 2, axis=1))
    bad_rows = row_rms > 3 * np.nanmedian(row_rms)
    # (detected on the plane-leveled raw trace: the line-leveled mean no longer shows the offsets)
    tpl, bgm = level(np.where(np.isfinite(tr), tr, np.nanmedian(tr)), "plane_masked")
    off = line_offsets(tpl, bgm)
    st = np.diff(off)
    sig_step = 1.4826 * np.median(np.abs(st - np.median(st)))
    settled = np.nonzero(np.abs(off - np.median(off[20:60])) < max(0.003, 10 * sig_step))[0]
    n_trans = int(settled[0]) if settled.size else 0
    bad_rows[:n_trans] = True
    reasons[bad_rows, :] |= REASON_BITS["line_artifact"]
    info["start_transient_rows"] = n_trans
    # scanner turnaround: columns where the measured x step is < 50 % of the median step
    if _have_h5py():
        nat = _native_key(sample, fld, source)
        try:
            if nat is not None:
                xpos, _ = native_channel(*nat, "x position", "trace")
                step = np.nanmedian(np.diff(xpos, axis=1), axis=0)
                slow = np.r_[step < 0.5 * np.median(step), False] | np.r_[False, step < 0.5 * np.median(step)]
                reasons[:, slow] |= REASON_BITS["edge"]
                info["turnaround_columns"] = int(slow.sum())
        except (KeyError, OSError):
            pass
        try:
            lc = lost_contact_maps(*nat) if nat is not None else None
            if lc is not None:
                dxp = tra["dx_px"]
                lt = shift_image(lc["trace"].astype(float), 0.0, dxp / 2, order=1) > 0.25
                lr = shift_image(lc["retrace"].astype(float), 0.0, -dxp / 2, order=1) > 0.25
                lost = ndi.binary_dilation(lt | lr, structure=np.ones((1, 3), bool))
                reasons[lost] |= REASON_BITS["lost_contact"]
                info["lost_contact_threshold_nm"] = lc["threshold_nm"]
        except (KeyError, OSError):
            pass
    # parachute zones: downstream of steep drops in each scan direction
    drop_t = gx < -np.tan(np.radians(30))   # trace runs +x: downhill when dz/dx < 0
    drop_r = gx > np.tan(np.radians(30))    # retrace runs -x
    zone = np.zeros_like(drop_t)
    for k in range(1, 4):
        zone |= np.roll(drop_t, k, axis=1) | np.roll(drop_r, -k, axis=1)
    reasons[zone] |= REASON_BITS["parachute_zone"]
    # tip
    noise = tra["single_pass_noise_nm"] / UM_TO_NM
    if use_blind_tip:
        tip, tinfo = blind_tip(mm, half_size_px=6, thresh=noise, n_iter=20)
        tip_kind = "blind (conservative: bluntest tip consistent with the image)"
    else:
        tip, tinfo = nominal_tip(px, half_size_px=6), {}
        tip_kind = "nominal 35 deg cone, 5 nm radius"
    sr = erode(mm, tip)
    u_tip = np.clip(mm - sr, 0, None)
    reasons[u_tip > 2 * noise] |= REASON_BITS["tip_limited"]
    u_rep = tra["maps"]["local_rms"] / 2
    unc = np.sqrt(np.nan_to_num(u_rep, nan=np.nanmax(u_rep)) ** 2 + u_tip ** 2)
    info.update({k: tra[k] for k in ("dx_px", "dx_nm", "rms_nm", "rms_flat_nm", "sigma_mad_nm", "single_pass_noise_nm",
                                     "mean_uncertainty_nm", "lag_um")})
    info["tip"] = {"kind": tip_kind, **tinfo, **tip_profile_stats(tip, px)}
    info["reason_fractions"] = {k: float(((reasons & b) > 0).mean()) for k, b in REASON_BITS.items()}
    info["valid_fraction"] = float((reasons == 0).mean())
    h = np.where(np.isfinite(m), m, np.nan)
    return GroundTruth(h, unc, reasons == 0, reasons, REASON_BITS, (pxx, pxy), extent, src, info)
