"""Shared helpers for the independent verification scripts (scripts/verify/).

Deliberately uses only fimi.io.load_sample, fimi.registration.registered (to place one channel on
another's grid) and numpy/scipy/h5py. Nothing here calls the fimi analysis modules (afm, bsd, eds,
calibrate, features, planner) whose numbers are being checked.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "verify"
OUT.mkdir(parents=True, exist_ok=True)

from fimi.io import load_sample, SAMPLE_DIRS  # noqa: E402
from fimi.registration import registered  # noqa: E402

_S = {}


def S(name):
    if name not in _S:
        _S[name] = load_sample(name)
    return _S[name]


# ----------------------------------------------------------------------------- native AFM (h5py)
NATIVE = {("brass", "main"): ("native_experiment/Hackathon 5.0.fsexp", "1_Region_1"),
          ("polymer", "broad"): ("native_experiment/Hackathon 7.0.fsexp", "4_Region_4"),
          ("polymer", "fine_afm"): ("native_experiment/Hackathon 7.0.fsexp", "5_Region_5"),
          ("polymer", "fine_fire"): ("native_experiment/Hackathon 7.0.fsexp", "6_Region_6"),
          ("wire", "20um"): ("native_experiment/SuperConductingWire10.fsexp", "3_Region_3"),
          ("wire", "20um_1000px"): ("native_experiment/SuperConductingWire10.fsexp", "2_Region_2")}


def native(sample, fld, channel="topography", direction="trace", state="Raw"):
    """Read a channel from the native .fsexp HDF5 container (container layout found by inspection)."""
    import h5py
    rel, region = NATIVE[(sample, fld)]
    di = {"trace": 0, "retrace": 1}[direction]
    with h5py.File(SAMPLE_DIRS[sample] / rel, "r") as f:
        frames = f["PipelineData"][region]["SourceFrames"]
        for fr in frames:
            g = frames[fr]
            lay = g.attrs.get("IMAGE_LAYERS_JSON_0")
            if lay is None:
                continue
            name = json.loads(lay).get("name", "").lower()
            base = name.split("(")[0].replace("afm", "").strip()
            if base == channel and state in g:
                return np.asarray(g[state][f"DataIndex_{di}"][()], float), json.loads(g.attrs["FRAME_INFO"])
    raise KeyError((sample, fld, channel))


def native_channels(sample, fld):
    import h5py
    rel, region = NATIVE[(sample, fld)]
    out = []
    with h5py.File(SAMPLE_DIRS[sample] / rel, "r") as f:
        frames = f["PipelineData"][region]["SourceFrames"]
        for fr in frames:
            lay = frames[fr].attrs.get("IMAGE_LAYERS_JSON_0")
            if lay is not None:
                out.append((json.loads(lay).get("name", ""), list(frames[fr].keys())))
    return out


# ----------------------------------------------------------------------------- leveling
def plane_fit(z, m=None):
    ny, nx = z.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    m = np.isfinite(z) if m is None else (m & np.isfinite(z))
    A = np.c_[np.ones(m.sum()), xx[m], yy[m]]
    c, *_ = np.linalg.lstsq(A, z[m], rcond=None)
    return c[0] + c[1] * xx + c[2] * yy


def masked_plane(z, n_iter=6, k=2.5):
    """Plane fitted to background pixels found by iterative k-sigma clipping of the residual."""
    m = np.isfinite(z)
    for _ in range(n_iter):
        r = z - plane_fit(z, m)
        s = 1.4826 * np.nanmedian(np.abs(r[m] - np.nanmedian(r[m])))
        m = np.isfinite(z) & (np.abs(r - np.nanmedian(r[m])) < k * s)
    return z - plane_fit(z, m), m


def median_diff_rows(z, m=None):
    """Row offsets from the median of neighboring-row differences (on mask m)."""
    ny = z.shape[0]
    off = np.zeros(ny)
    for i in range(1, ny):
        d = z[i] - z[i - 1]
        ok = np.isfinite(d) if m is None else (np.isfinite(d) & m[i] & m[i - 1])
        off[i] = off[i - 1] + (np.median(d[ok]) if ok.sum() > 10 else 0.0)
    return z - off[:, None]


def level_afm(z):
    """Masked plane, then median-of-differences row offsets on background, then masked plane again."""
    z1, m = masked_plane(z)
    z2 = median_diff_rows(z1, m)
    z3, m3 = masked_plane(z2)
    return z3


def line_linear_detrend(z):
    """The vendor's 'Detrend Mode 1, order 1': a straight line fitted to each row and subtracted."""
    out = np.empty_like(z)
    x = np.arange(z.shape[1])
    for i, row in enumerate(z):
        ok = np.isfinite(row)
        c = np.polyfit(x[ok], row[ok], 1)
        out[i] = row - np.polyval(c, x)
    return out


# ----------------------------------------------------------------------------- filtering
def sig_for_halfpower(lam_um, px_um):
    """Gaussian sigma (px) whose transfer is 0.5 at wavelength lam: exp(-2 pi^2 s^2 / lam^2) = 0.5."""
    return lam_um * np.sqrt(np.log(2) / 2) / np.pi / px_um


def nlowpass(a, m, s_px):
    num = ndi.gaussian_filter(np.where(m, a, 0.0), s_px, mode="reflect")
    den = ndi.gaussian_filter(m.astype(float), s_px, mode="reflect")
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def band(a, m, px, lo_um, hi_um):
    """Band-pass between wavelengths lo_um and hi_um (None = open) by normalized Gaussian convolution."""
    a = np.where(m, a, 0.0)
    lp_hi = nlowpass(a, m, sig_for_halfpower(lo_um, px)) if lo_um else np.where(m, a, np.nan)
    lp_lo = nlowpass(a, m, sig_for_halfpower(hi_um, px)) if hi_um else 0.0
    return lp_hi - lp_lo


def corr(a, b, m=None):
    m = np.isfinite(a) & np.isfinite(b) if m is None else (m & np.isfinite(a) & np.isfinite(b))
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def ols(y, x, m=None):
    """Slope of y on x (with intercept)."""
    m = np.isfinite(x) & np.isfinite(y) if m is None else (m & np.isfinite(x) & np.isfinite(y))
    x0, y0 = x[m] - x[m].mean(), y[m] - y[m].mean()
    return float((x0 * y0).sum() / (x0 * x0).sum())


# ----------------------------------------------------------------------------- BSD
BSD_KEYS = {("brass", "main"): ("main/bsd_{}", "main/se"),
            ("polymer", "fine"): ("fine/bsd_{}", "fine/sem_se_7p5kV"),
            ("polymer", "broad"): ("broad/bsd_{}", "broad/sem_se")}

# azimuths (deg CCW from image +x, image-up positive) claimed in docs/findings/bsd.md (data-fitted, no AFM)
CLAIMED_AZ = {("brass", "main"): dict(nw=42.5, ne=222.5, sw=132.3, se=312.3),
              ("polymer", "fine"): dict(nw=59.7, ne=239.7, sw=150.4, se=330.4),
              ("polymer", "broad"): dict(nw=62.1, ne=242.1, sw=149.0, se=329.0)}
VENDOR_AZ = dict(nw=45, ne=225, sw=135, se=315)


def quadrants(sample, fld, offset=0.048):
    pat = BSD_KEYS[(sample, fld)][0]
    q = {}
    for k in ("nw", "ne", "sw", "se"):
        a = S(sample)[pat.format(k)].data.astype(float) - offset
        q[k] = a / np.nanmedian(a)
    mean = (q["nw"] + q["ne"] + q["sw"] + q["se"]) / 4
    r = {k: q[k] / mean - 1 for k in q}
    return q, mean, r


def fill_nan(a):
    m = np.isfinite(a)
    if m.all():
        return a
    idx = ndi.distance_transform_edt(~m, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def fc_integrate(p, q):
    """Frankot-Chellappa least-squares integration of gradients p=dh/dx, q=dh/dy (px units), mirror-extended."""
    ny, nx = p.shape
    P = np.block([[p, -p[:, ::-1]], [p[::-1, :], -p[::-1, ::-1]]])
    Q = np.block([[q, q[:, ::-1]], [-q[::-1, :], -q[::-1, ::-1]]])
    NY, NX = P.shape
    wx = 2 * np.pi * np.fft.fftfreq(NX)[None, :]
    wy = 2 * np.pi * np.fft.fftfreq(NY)[:, None]
    d = wx ** 2 + wy ** 2
    d[0, 0] = 1
    H = (-1j * wx * np.fft.fft2(P) - 1j * wy * np.fft.fft2(Q)) / d
    H[0, 0] = 0
    return np.real(np.fft.ifft2(H))[:ny, :nx]


def bsd_slopes(sample, fld, az=None, smooth_px=0.0):
    """Slopes (dh/dx, dh/dy with y = image row, down) from opposite-pair differences, unit gain:
    r_A - r_B = -2 grad(h).u_A with u_A the azimuth of quadrant A (image-up positive)."""
    az = az or CLAIMED_AZ[(sample, fld)]
    _, mean, r = quadrants(sample, fld)
    d1 = fill_nan(r["nw"] - r["ne"])
    d2 = fill_nan(r["sw"] - r["se"])
    if smooth_px:
        d1, d2 = ndi.gaussian_filter(d1, smooth_px), ndi.gaussian_filter(d2, smooth_px)
    u1 = np.array([np.cos(np.radians(az["nw"])), np.sin(np.radians(az["nw"]))])
    u2 = np.array([np.cos(np.radians(az["sw"])), np.sin(np.radians(az["sw"]))])
    U = np.vstack([u1, u2])                       # rows: unit vectors in (x, y_up)
    Ui = np.linalg.inv(U)
    gx = -(Ui[0, 0] * d1 + Ui[0, 1] * d2) / 2     # dh/dx
    gyu = -(Ui[1, 0] * d1 + Ui[1, 1] * d2) / 2    # dh/dy_up
    return gx, -gyu                               # dh/dx, dh/drow (row increases downward)


def bsd_height_fc(sample, fld, az=None):
    """Own Frankot-Chellappa height in um at unit gain (slopes are dimensionless, x pixel size)."""
    ch = S(sample)[BSD_KEYS[(sample, fld)][0].format("nw")]
    px = abs(ch.pixel_size[0])
    gx, gy = bsd_slopes(sample, fld, az)
    h = fc_integrate(gx, gy) * px
    return h - np.nanmean(h), ch, px


def bsd_sum_contrast(sample, fld):
    _, mean, _ = quadrants(sample, fld, offset=0.0)
    return mean / np.nanmedian(mean) - 1


# ----------------------------------------------------------------------------- AFM truth on grid
AFM_SRC = {("brass", "main"): "main/afm_trace_raw", ("polymer", "fine"): "fine/fire_topography_trace",
           ("polymer", "fine_contact"): "fine/afm_topography_trace", ("polymer", "broad"): "broad/afm_topography_trace"}


def afm_raw(sample, fld):
    """Raw (unprocessed) AFM trace topography in um on its own grid, row 0 = first exported row."""
    if (sample, fld) == ("polymer", "broad"):
        z, _ = native("polymer", "broad", "topography", "trace", "Raw")
        exp = S("polymer")["broad/afm_topography_trace"].data.astype(float)
        # orient the native array like the export: the export is the vendor per-line detrend of the raw
        best = None
        for fl in ("none", "ud", "lr", "both"):
            zz = {"none": z, "ud": z[::-1], "lr": z[:, ::-1], "both": z[::-1, ::-1]}[fl]
            if zz.shape != exp.shape:
                continue
            c = corr(line_linear_detrend(zz), exp)
            if best is None or c > best[0]:
                best = (c, fl, zz)
        return best[2], {"orientation": best[1], "corr_detrended_vs_export": best[0]}
    return S(sample)[AFM_SRC[(sample, fld)]].data.astype(float), {}


def afm_on_bsd_grid(sample, fld, which=None, level=True):
    """AFM (leveled, um) registered onto the BSD raster with fimi.registration.registered."""
    key = which or AFM_SRC[(sample, fld)]
    z, info = afm_raw(sample, fld) if which is None else (S(sample)[key].data.astype(float), {})
    if level:
        z = level_afm(z)
    dst = S(sample)[BSD_KEYS[(sample, fld if fld != "fine_contact" else "fine")][0].format("nw")]
    src = S(sample)[key]
    out = registered(src, dst, S(sample), data=z, local=True)
    return out, info


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))


if __name__ == "__main__":
    print(native_channels(*sys.argv[1:3]))


# ----------------------------------------------------------------------------- two-pass mean
RETRACE = {("brass", "main"): "main/afm_retrace_raw", ("polymer", "fine"): "fine/fire_topography_retrace",
           ("polymer", "fine_contact"): "fine/afm_topography_retrace"}


def afm_retrace_raw(sample, fld):
    if (sample, fld) == ("polymer", "broad"):
        z, _ = native("polymer", "broad", "topography", "retrace", "Raw")
        return z
    return S(sample)[RETRACE[(sample, fld)]].data.astype(float)


def afm_mean_raw(sample, fld, search=np.arange(-12, 12.01, 0.25)):
    """Mean of trace and retrace in the trace frame: the retrace is shifted along x by the offset that
    minimizes the rms of the leveled difference. Returns (mean, offset_px)."""
    t, _ = afm_raw(sample, fld)
    r = afm_retrace_raw(sample, fld)
    tl, rl = level_afm(t), level_afm(r)
    best = None
    for s in search:
        d = (tl - ndi.shift(rl, (0, s), order=1, mode="nearest"))[:, 15:-15]
        v = np.nanstd(d - np.nanmedian(d, axis=1, keepdims=True))
        if best is None or v < best[0]:
            best = (v, s)
    s = best[1]
    return (t + ndi.shift(r, (0, s), order=1, mode="nearest")) / 2, s
