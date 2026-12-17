"""Independent check of the AFM claims (A3): vendor processing = per-line linear detrend, brass pit depth
under several levellings, polymer-broad step, trace/retrace noise floor, topography vs z-sensor scale.
Raw data from fimi.io (exported *_raw / untagged polymer-fine channels) and the native .fsexp via h5py.
Writes outputs/verify/afm.json.     .venv/bin/python -I scripts/verify/v_afm.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

sys.path.insert(0, str(Path(__file__).parent))
import vlib as V  # noqa: E402

res = {}


def shift_x(a, s):
    """Sub-pixel shift along x (columns) by s pixels (positive = content moves right)."""
    return ndi.shift(a, (0, s), order=1, mode="nearest")


def align_pair(t, r, search=np.arange(-12, 12.01, 0.25)):
    """Shift trace and retrace by +-s/2 so that RMS(t - r) on the leveled pair is minimal."""
    best = None
    tl, rl = V.level_afm(t), V.level_afm(r)
    for s in search:
        d = shift_x(tl, -s / 2) - shift_x(rl, s / 2)
        d = d[:, 15:-15]
        v = np.nanstd(d - np.nanmedian(d, axis=1, keepdims=True))
        if best is None or v < best[0]:
            best = (v, s)
    return best[1]


def pair(sample, fld):
    """(trace raw, retrace raw, pixel um)."""
    if (sample, fld) == ("brass", "main"):
        s = V.S("brass")
        return s["main/afm_trace_raw"].data.astype(float), s["main/afm_retrace_raw"].data.astype(float), 0.0481
    if (sample, fld) == ("polymer", "fine_fire"):
        s = V.S("polymer")
        return s["fine/fire_topography_trace"].data.astype(float), s["fine/fire_topography_retrace"].data.astype(float), 0.0441
    if (sample, fld) == ("polymer", "fine_afm"):
        s = V.S("polymer")
        return s["fine/afm_topography_trace"].data.astype(float), s["fine/afm_topography_retrace"].data.astype(float), 0.0441
    t, _ = V.native(sample, fld, "topography", "trace", "Raw")
    r, _ = V.native(sample, fld, "topography", "retrace", "Raw")
    return t, r, {"broad": 0.0441, "20um": 0.0401}[fld]


# ---- (a) vendor processed == per-line linear detrend of raw
P = V.S("polymer")
B = V.S("brass")
W = V.S("wire")
checks = {"brass trace": (B["main/afm_trace_raw"].data, B["main/afm_trace"].data),
          "brass retrace": (B["main/afm_retrace_raw"].data, B["main/afm_retrace"].data),
          "polymer fine FIRE trace": (P["fine/fire_topography_trace"].data, P["fine/fire_topography_trace_processed"].data),
          "polymer fine contact trace": (P["fine/afm_topography_trace"].data, P["fine/afm_topography_trace_processed"].data),
          "polymer broad trace": (V.native("polymer", "broad", "topography", "trace", "Raw")[0], P["broad/afm_topography_trace"].data),
          "wire 20um retrace": (V.native("wire", "20um", "topography", "retrace", "Raw")[0], W["20um/afm_topography_retrace"].data)}
res["vendor_processing"] = {}
for k, (raw, proc) in checks.items():
    raw, proc = np.asarray(raw, float), np.asarray(proc, float)
    best = None
    for fl in (lambda a: a, lambda a: a[::-1], lambda a: a[:, ::-1]):
        d = V.line_linear_detrend(fl(raw)) - proc
        e = float(np.nanmax(np.abs(d - np.nanmean(d))) * 1e3)
        best = e if best is None else min(best, e)
    res["vendor_processing"][k] = {"max_abs_diff_nm": best}
# wire "60um" file vs 20um raw retrace with a plane removed
w60 = W["60um/afm_topography_retrace"].data.astype(float)
w20 = V.native("wire", "20um", "topography", "retrace", "Raw")[0]
w20p = w20 - V.plane_fit(w20)
w60p = w60 - V.plane_fit(w60)
res["wire_60um_vs_20um_raw_plane"] = {"r": V.corr(w60p, w20p), "rms_diff_nm": float(np.nanstd(w60p - w20p) * 1e3),
                                      "r_60um_vs_20um_export": V.corr(w60p, W["20um/afm_topography_retrace"].data.astype(float))}
print("vendor processing", res["vendor_processing"], res["wire_60um_vs_20um_raw_plane"], flush=True)

# ---- (b) brass pit
t, r, px = pair("brass", "main")
s_tr = align_pair(t, r)
mean = (shift_x(t, -s_tr / 2) + shift_x(r, s_tr / 2)) / 2
pit = {"pass_offset_px": s_tr, "pass_offset_nm": s_tr * px * 1e3}
lev = {"lines_median_diff_masked": V.level_afm(mean), "vendor_line_linear": V.line_linear_detrend(mean),
       "plane": mean - V.plane_fit(mean), "plane_masked": V.masked_plane(mean)[0]}
for k, z in lev.items():
    zz = z[:, 10:-10]
    bg = np.nanmedian(zz)
    zz = zz - bg
    i = np.unravel_index(np.nanargmin(zz), zz.shape)
    sm = ndi.gaussian_filter(zz, 2)
    pit[k] = {"deepest_px_nm": float(zz[i] * 1e3), "row": int(i[0]),
              "deepest_excl_first38_nm": float(np.nanmin(zz[38:]) * 1e3),
              "smoothed2px_min_nm": float(sm.min() * 1e3)}
# ring-median minus smoothed minimum (task2's definition), on the line-leveled map
z = lev["lines_median_diff_masked"]
core = ndi.gaussian_filter(z, 2) < -0.15
lab, n = ndi.label(ndi.binary_dilation(z < -0.04, iterations=2))
big = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
ring = ndi.binary_dilation(big, iterations=25) & ~ndi.binary_dilation(big, iterations=10)
pit["ring_median_minus_smoothed_min_nm"] = float((np.nanmedian(z[ring]) - ndi.gaussian_filter(z, 2)[big].min()) * 1e3)
pit["per_pass_deepest_nm"] = {"trace": float((np.nanmin(V.level_afm(t)) - np.nanmedian(V.level_afm(t))) * 1e3),
                              "retrace": float((np.nanmin(V.level_afm(r)) - np.nanmedian(V.level_afm(r))) * 1e3)}
pit["pit_touches_top_edge"] = bool(big[:3].any())
res["brass_pit"] = pit
print("pit", pit, flush=True)

# ---- (c) polymer broad step
t, r, px = pair("polymer", "broad")
sb = align_pair(t, r)
mb = (shift_x(t, -sb / 2) + shift_x(r, sb / 2)) / 2
step = {}
z0 = V.level_afm(mb)                       # masked leveling keeps the raised region out of the fit
sm = ndi.gaussian_filter(z0, 3)
thr = threshold_otsu(sm[np.isfinite(sm)])
step["otsu_threshold_nm"] = float(thr * 1e3)
hi = sm > thr
lab, n = ndi.label(hi)
raised = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
raised = ndi.binary_fill_holes(raised)
step["raised_fraction"] = float(raised.mean())
inner = ndi.binary_erosion(raised, iterations=10)
outer = ~ndi.binary_dilation(raised, iterations=10)
for k, z in {"plane_on_low": None, "lines_median_diff_masked": V.level_afm(mb),
             "vendor_line_linear": V.line_linear_detrend(mb)}.items():
    if z is None:
        z = mb - V.plane_fit(mb, outer)      # plane fitted to the low region only
    step[k] = {"median_in_minus_out_nm": float((np.nanmedian(z[inner]) - np.nanmedian(z[outer])) * 1e3),
               "p90_in_minus_median_out_nm": float((np.nanpercentile(z[inner], 90) - np.nanmedian(z[outer])) * 1e3),
               "iqr_in_nm": [float((np.nanpercentile(z[inner], q) - np.nanmedian(z[outer])) * 1e3) for q in (25, 75)]}
# band across the boundary (inside band minus outside ring, like features.py): 0-1 um in vs 0-1 um out
bin_ = raised & ~ndi.binary_erosion(raised, iterations=23)
bout = ndi.binary_dilation(raised, iterations=23) & ~raised
zl = V.level_afm(mb)
step["boundary_band_1um_nm"] = float((np.nanmedian(zl[bin_]) - np.nanmedian(zl[bout])) * 1e3)
res["polymer_broad_step"] = step
print("step", step, flush=True)

# ---- (d) trace/retrace noise floor
noise = {}
for (smp, fld) in [("brass", "main"), ("polymer", "fine_afm"), ("polymer", "fine_fire"), ("polymer", "broad"), ("wire", "20um")]:
    t, r, px = pair(smp, fld)
    s_ = align_pair(t, r)
    tl, rl = V.level_afm(t), V.level_afm(r)
    tt, rr = shift_x(tl, -s_ / 2), shift_x(rl, s_ / 2)
    m_ = (tt + rr) / 2
    d = (tt - rr)[:, 20:-20]
    m_ = m_[:, 20:-20]
    gy, gx = np.gradient(ndi.gaussian_filter(m_, 1), px)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    flat = slope < 2
    flat[:40] = False
    d = d - np.nanmedian(d)
    noise[f"{smp}/{fld}"] = {"offset_nm": s_ * px * 1e3, "rms_d_all_nm": float(np.nanstd(d) * 1e3),
                             "rms_d_flat_nm": float(np.sqrt(np.nanmean(d[flat] ** 2)) * 1e3),
                             "single_pass_noise_nm": float(np.sqrt(np.nanmean(d[flat] ** 2)) / np.sqrt(2) * 1e3),
                             "robust_sigma_flat_nm": float(1.4826 * np.nanmedian(np.abs(d[flat] - np.nanmedian(d[flat]))) * 1e3),
                             "flat_fraction": float(flat.mean())}
res["trace_retrace"] = noise
print("noise", noise, flush=True)

# ---- (e) topography vs z-sensor scale
zs = {}
for (smp, fld) in [("brass", "main"), ("polymer", "fine_afm"), ("polymer", "fine_fire"), ("polymer", "broad"), ("wire", "20um")]:
    try:
        topo, _ = V.native(smp, fld, "topography", "trace", "Raw")
        zp, _ = V.native(smp, fld, "z position", "trace", "Raw")
    except KeyError as e:
        zs[f"{smp}/{fld}"] = {"error": str(e)}
        continue
    a = topo - V.plane_fit(topo)
    b = zp - V.plane_fit(zp)
    a, b = a[20:, 10:-10], b[20:, 10:-10]
    rr = V.corr(a, b)
    g = V.ols(a, b)  # topography per z-sensor unit
    zs[f"{smp}/{fld}"] = {"r": rr, "topo_per_zsensor_fwd": g, "topo_per_zsensor_rev": g / rr ** 2,
                          "ratio_bracket": sorted([abs(g), abs(g / rr ** 2)]),
                          "zsensor_rms": float(np.nanstd(b)), "topo_rms_um": float(np.nanstd(a))}
res["z_scale"] = zs
print("zscale", zs, flush=True)
V.save_json(res, V.OUT / "afm.json")
