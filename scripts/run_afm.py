"""Regenerate every AFM-side result: outputs/afm/*.png, *.npy and summary.json.

    .venv/bin/python -I scripts/run_afm.py            # everything (~3-5 min)
    .venv/bin/python -I scripts/run_afm.py --only tr  # one section (provenance, tr, repeat,
                                                      # leveling, tip, rough, seg, gt)

Sections write their part of summary.json; a partial run merges into the existing file.
Numbers quoted in docs/findings/afm.md come from summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from scipy import optimize  # noqa: E402

from fimi import afm  # noqa: E402
from fimi.io import load_sample  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "afm"
OUT.mkdir(parents=True, exist_ok=True)
NM = 1000.0
SUMMARY = OUT / "summary.json"


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return None if o.size > 64 else jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def savefig(fig, name):
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def imshow(ax, z, title, cmap="gray", pct=(1, 99), sym=False, unit="nm", scale=NM, px=None, cbar=True):
    v = z * scale
    if sym:
        m = np.nanpercentile(np.abs(v), pct[1])
        lo, hi = -m, m
    else:
        lo, hi = np.nanpercentile(v, pct)
    ext = None
    if px is not None:
        ext = (0, z.shape[1] * px, z.shape[0] * px, 0)
    im = ax.imshow(v, cmap=cmap, vmin=lo, vmax=hi, extent=ext, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    if px is not None:
        ax.set_xlabel("x (um)", fontsize=8)
        ax.set_ylabel("y (um)", fontsize=8)
    ax.tick_params(labelsize=7)
    if cbar:
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label(unit, fontsize=8)
        cb.ax.tick_params(labelsize=7)
    return im


# ------------------------------------------------------------------------------------------
# Datasets
# ------------------------------------------------------------------------------------------

def datasets():
    b = load_sample("brass")
    p = load_sample("polymer")
    w = load_sample("wire")
    ds = {}

    def add(name, sample, fld, tr, rr, ch, native, source):
        px = abs(ch.pixel_size[0])
        ds[name] = dict(sample=sample, field=fld, trace=np.asarray(tr, float), retrace=np.asarray(rr, float), px=px,
                        extent=ch.extent, native=native, source=source)

    add("brass_main", "brass", "main", b["main/afm_trace_raw"].data, b["main/afm_retrace_raw"].data, b["main/afm_trace"],
        ("brass", "main"), "export *_acquired (raw)")
    add("polymer_fine_contact", "polymer", "fine", p["fine/afm_topography_trace"].data, p["fine/afm_topography_retrace"].data,
        p["fine/afm_topography_trace"], ("polymer", "fine_afm"), "export afm_topography_trace/retrace (raw)")
    add("polymer_fine_fire", "polymer", "fine", p["fine/fire_topography_trace"].data, p["fine/fire_topography_retrace"].data,
        p["fine/fire_topography_trace"], ("polymer", "fine_fire"), "export fire_topography_trace/retrace (raw)")
    tr, _ = afm.native_channel("polymer", "broad", "topography", "trace", "Raw")
    rr, _ = afm.native_channel("polymer", "broad", "topography", "retrace", "Raw")
    add("polymer_broad", "polymer", "broad", tr, rr, p["broad/afm_topography_trace"], ("polymer", "broad"),
        "native container Region 4 raw (export has only vendor-processed)")
    tr, _ = afm.native_channel("wire", "20um", "topography", "trace", "Raw")
    rr, _ = afm.native_channel("wire", "20um", "topography", "retrace", "Raw")
    add("wire_20um", "wire", "20um", tr, rr, w["20um/afm_topography_retrace"], ("wire", "20um"),
        "native container Region 3 raw (export has retrace only, vendor-processed)")
    return ds


MAXSHIFT = {"polymer_fine_contact": 12.0}
MAIN_LEVEL = "lines_median_diff_masked"

# ------------------------------------------------------------------------------------------
# 1. Provenance, processing, scan geometry
# ------------------------------------------------------------------------------------------


def sec_provenance(ds, S):
    out = {}
    b = load_sample("brass")
    p = load_sample("polymer")
    w = load_sample("wire")
    # vendor processing identification
    pairs = [("brass main trace", b["main/afm_trace_raw"].data, b["main/afm_trace"].data),
             ("brass main retrace", b["main/afm_retrace_raw"].data, b["main/afm_retrace"].data),
             ("polymer fine contact trace", p["fine/afm_topography_trace"].data, p["fine/afm_topography_trace_processed"].data),
             ("polymer fine contact retrace", p["fine/afm_topography_retrace"].data, p["fine/afm_topography_retrace_processed"].data),
             ("polymer fine FIRE trace", p["fine/fire_topography_trace"].data, p["fine/fire_topography_trace_processed"].data),
             ("polymer fine FIRE retrace", p["fine/fire_topography_retrace"].data, p["fine/fire_topography_retrace_processed"].data),
             ("polymer broad trace (native raw vs export)", ds["polymer_broad"]["trace"], p["broad/afm_topography_trace"].data),
             ("polymer broad retrace (native raw vs export)", ds["polymer_broad"]["retrace"], p["broad/afm_topography_retrace"].data),
             ("wire 20um retrace (native raw vs export)", ds["wire_20um"]["retrace"], w["20um/afm_topography_retrace"].data)]
    vp = []
    for name, raw, proc in pairs:
        raw = np.asarray(raw, float)
        proc = np.asarray(proc, float)
        r_line = proc - afm.vendor_line_detrend(raw)
        r_plane = proc - afm.level_plane(raw)
        vp.append({"channel": name, "rms_resid_vs_per_line_linear_nm": float(np.std(r_line)) * NM,
                   "rms_resid_vs_plane_nm": float(np.std(r_plane)) * NM})
    out["vendor_processing"] = vp
    # wire 60 um identity
    a60 = w["60um/afm_topography_retrace"].data.astype(float)
    r3 = afm.level_plane(ds["wire_20um"]["retrace"])
    out["wire_60um_identity"] = {
        "corr_with_plane_leveled_native_20um_retrace": float(np.corrcoef(a60.ravel(), r3.ravel())[0, 1]),
        "rms_diff_nm": float(np.std(a60 - r3)) * NM,
        "corr_with_export_20um": float(np.corrcoef(a60.ravel(), w["20um/afm_topography_retrace"].data.ravel())[0, 1]),
        "vendor_correlation_params": {"fixedSourceScale": 1 / 3, "fixedSourceOffset_um": [24.188954, 37.078197]},
        "nominal_20um_origin_minus_60um_origin_um": [
            float(w["20um/afm_topography_retrace"].extent[0] - w["60um/afm_topography_retrace"].extent[0]),
            float(w["20um/afm_topography_retrace"].extent[2] - w["60um/afm_topography_retrace"].extent[2])],
    }
    # scan geometry from scanner position channels
    geo = {}
    for name, d in ds.items():
        smp, fld = d["native"]
        xt, fi = afm.native_channel(smp, fld, "x position", "trace")
        xr, _ = afm.native_channel(smp, fld, "x position", "retrace")
        yt, _ = afm.native_channel(smp, fld, "y position", "trace")
        yr, _ = afm.native_channel(smp, fld, "y position", "retrace")
        cols = np.arange(xt.shape[1])
        mx = np.nanmean(xt, axis=0)
        pfit = np.polyfit(cols, mx, 1)
        geo[name] = {
            "params": afm.scan_params(fi),
            "mode": afm.AFM_MODE_NAMES.get(afm.scan_params(fi).get("afm_mode")),
            "x_step_per_col_trace_um": float(np.nanmean(np.diff(xt, axis=1))),
            "x_step_per_col_retrace_um": float(np.nanmean(np.diff(xr, axis=1))),
            "y_step_per_row_um": float(np.nanmean(np.diff(yt, axis=0))),
            "x_step_per_row_um": float(np.nanmean(np.diff(xt, axis=0))),
            "x_trace_minus_retrace_nm": float(np.nanmedian(xt - xr)) * NM,
            "x_trace_minus_retrace_std_nm": float(np.nanstd(xt - xr)) * NM,
            "y_trace_minus_retrace_nm": float(np.nanmedian(yt - yr)) * NM,
            "x_nonlinearity_rms_nm": float(np.std(mx - np.polyval(pfit, cols))) * NM,
            "x_nonlinearity_peak_nm": float(np.max(np.abs(mx - np.polyval(pfit, cols)))) * NM,
            "fast_axis": "x (columns)", "trace_direction": "+x (left to right)", "retrace_direction": "-x (stored left to right)",
            "first_line": "row 0 (lowest stage y)",
        }
        # time per pass
        prm = geo[name]["params"]
        if prm.get("afm_lineFrequency"):
            geo[name]["time_per_pass_s"] = 0.5 / prm["afm_lineFrequency"]
            geo[name]["pixel_time_ms"] = 0.5 / prm["afm_lineFrequency"] / xt.shape[1] * 1000
            geo[name]["frame_time_min"] = xt.shape[0] / prm["afm_lineFrequency"] / 60
    out["scan_geometry"] = geo
    # z scale: topography vs independent z-sensor channel (where recorded)
    zs = {}
    for name, d in ds.items():
        smp, fld = d["native"]
        try:
            zt, _ = afm.native_channel(smp, fld, "z position", "trace")
        except KeyError:
            zs[name] = "no z-sensor channel"
            continue
        # drop the frame-start settling transient (same rule as fimi.afm.ground_truth: rows before the
        # line offset of the plane-leveled raw trace settles to the level of rows 20-60); the
        # transient moves topography and z-sensor differently and lowers their correlation
        tr_ = np.where(np.isfinite(d["trace"]), d["trace"], np.nanmedian(d["trace"]))
        tpl, bgm = afm.level(tr_, "plane_masked")
        off = afm.line_offsets(tpl, bgm)
        st = np.diff(off)
        sig_step = 1.4826 * np.median(np.abs(st - np.median(st)))
        settled = np.nonzero(np.abs(off - np.median(off[20:60])) < max(0.003, 10 * sig_step))[0]
        n0 = int(settled[0]) if settled.size else 0
        a = afm.level_plane(d["trace"][n0:])
        z = afm.level_plane(zt[n0:])
        sl, ic = np.polyfit(z.ravel(), a.ravel(), 1)
        ac, zc = a - a.mean(), z - z.mean()
        # same in slope space (fast-axis differences, per-row median removed, 1.5 px smoothing): insensitive
        # to the leveling plane and to slow drift; fimi.calibrate.afm_z_scale_bracket uses all four estimates
        ga = ndi.gaussian_filter(np.diff(a, axis=1) - np.median(np.diff(a, axis=1), 1, keepdims=True), 1.5)
        gz = ndi.gaussian_filter(np.diff(z, axis=1) - np.median(np.diff(z, axis=1), 1, keepdims=True), 1.5)
        rg = float(np.corrcoef(ga.ravel(), gz.ravel())[0, 1])
        gfw = float((ga * gz).sum() / (gz * gz).sum())
        zs[name] = {"slope_topography_vs_zsensor": float(sl),
                    # OLS of topography on z is biased low by noise in z; the reverse regression is
                    # biased high by noise in topography: the true scale ratio lies between them
                    "slope_reverse_regression": float((ac * ac).sum() / (ac * zc).sum()),
                    "corr": float(np.corrcoef(ac.ravel(), zc.ravel())[0, 1]),
                    "resid_rms_nm": float(np.std(a.ravel() - (sl * z.ravel() + ic))) * NM,
                    "rows_dropped_start_transient": n0,
                    "gradient_domain": {"forward": gfw, "reverse": gfw / rg ** 2, "corr": rg},
                    "meaning": "topography = slope x z-sensor; slope < 1: the topography channel reads lower than the "
                               "z-sensor; if the z-sensor is right, true height = topography / slope"}
    out["z_scale_check"] = zs
    S["provenance"] = out


# ------------------------------------------------------------------------------------------
# 2. Trace / retrace
# ------------------------------------------------------------------------------------------


def sec_tr(ds, S, cache):
    out = {}
    for name, d in ds.items():
        t0 = time.time()
        res = afm.trace_retrace_agreement(d["trace"], d["retrace"], d["px"], max_shift_px=MAXSHIFT.get(name, 6.0))
        cache[name] = res
        dmap = res["maps"]["diff"]
        dd = np.where(np.isfinite(dmap), dmap, np.nanmedian(dmap))
        fin = np.isfinite(dmap)
        bow = dd - afm.poly_surface(dd, 2)
        hp = dd - ndi.gaussian_filter(dd, 1.0 / d["px"])
        r = {k: v for k, v in res.items() if k not in ("maps", "psd", "align")}
        r["rms_after_bow_removal_nm"] = float(np.std(bow[fin])) * NM
        r["rms_highpass_lt1um_nm"] = float(np.std(hp[fin])) * NM
        r["rms_after_bow_and_row_nm"] = float(np.std((bow - np.median(bow, axis=1, keepdims=True))[fin])) * NM
        mm = res["maps"]["mean"]
        ok = np.isfinite(mm) & fin
        r["slope_diff_vs_height"] = float(np.polyfit(mm[ok], dmap[ok], 1)[0])
        # does the disagreement grow during the frame (row 0 is acquired first)? RMS per quarter
        q = np.array_split(np.arange(dmap.shape[0]), 4)
        r["rms_diff_by_frame_quarter_nm"] = [float(np.sqrt(np.nanmean(dmap[i_] ** 2))) * NM for i_ in q]
        r["sigma_mad_diff_by_frame_quarter_nm"] = [float(1.4826 * np.nanmedian(np.abs(dmap[i_] - np.nanmedian(dmap[i_])))) * NM for i_ in q]
        smp, fld = d["native"]
        xt, fi = afm.native_channel(smp, fld, "x position", "trace")
        xr, _ = afm.native_channel(smp, fld, "x position", "retrace")
        xoff = float(np.nanmedian(xt - xr)) * NM
        speed = afm.scan_params(fi).get("afm_surfaceSpeed")
        r["x_position_offset_nm"] = xoff
        r["z_feedback_lag_nm"] = (res["dx_nm"] - xoff) / 2      # per pass, beyond the lateral position offset
        r["z_feedback_lag_ms"] = abs(r["z_feedback_lag_nm"]) / 1000 / speed * 1000 if speed else None
        r["total_lag_per_pass_nm"] = res["dx_nm"] / 2
        r["shift_cost_curve"] = {"dx_px": res["align"]["grid_px"][::5].tolist(), "rms_nm": (res["align"]["cost"][::5] * NM).tolist()}
        out[name] = r
        np.save(OUT / f"tr_{name}_mean_um.npy", mm.astype(np.float32))
        np.save(OUT / f"tr_{name}_diff_um.npy", dmap.astype(np.float32))
        np.save(OUT / f"tr_{name}_localrms_um.npy", res["maps"]["local_rms"].astype(np.float32))
        # figure
        px = d["px"]
        fig, axs = plt.subplots(2, 3, figsize=(16, 9.5))
        lv, _ = afm.level(np.where(np.isfinite(mm), mm, np.nanmedian(mm)), "plane_masked")
        imshow(axs[0, 0], lv, f"{name}: mean of aligned passes (masked plane)", px=px)
        imshow(axs[0, 1], dmap, f"trace - retrace (shift {res['dx_nm']:.0f} nm removed)", cmap="RdBu_r", sym=True, pct=(1, 99), px=px)
        imshow(axs[0, 2], res["maps"]["local_rms"], "local RMS of difference (5x5 px)", cmap="magma", pct=(1, 99), px=px)
        sv = [x for x in res["rms_vs_slope"] if x["rms_nm"] is not None]
        axs[1, 0].bar(range(len(sv)), [x["rms_nm"] for x in sv], color="0.4")
        axs[1, 0].set_xticks(range(len(sv)))
        axs[1, 0].set_xticklabels([f"{x['slope_lo_deg']}-{x['slope_hi_deg']}\nn={x['n']}" for x in sv], fontsize=7)
        axs[1, 0].set_ylabel("RMS(trace - retrace) nm")
        axs[1, 0].set_xlabel("local slope of surface (deg)")
        axs[1, 0].set_title("disagreement vs local slope", fontsize=9)
        bands = res["bands"]
        wl = [np.sqrt(bb["wavelength_um_lo"] * bb["wavelength_um_hi"]) for bb in bands]
        axs[1, 1].loglog(wl, [bb["rms_diff_nm"] for bb in bands], "o-", label="trace - retrace")
        axs[1, 1].loglog(wl, [bb["rms_mean_nm"] for bb in bands], "s-", label="surface (mean)")
        axs[1, 1].set_xlabel("wavelength band center (um, octaves)")
        axs[1, 1].set_ylabel("RMS height in band (nm)")
        axs[1, 1].legend(fontsize=8)
        axs[1, 1].set_title("disagreement vs spatial scale", fontsize=9)
        axs[1, 1].grid(alpha=0.3, which="both")
        axs[1, 2].plot(res["align"]["grid_px"] * px * NM, res["align"]["cost"] * NM, "k-")
        axs[1, 2].axvline(res["dx_nm"], color="r", ls="--", label=f"min at {res['dx_nm']:.0f} nm")
        axs[1, 2].set_xlabel("fast-axis offset of retrace vs trace (nm)")
        axs[1, 2].set_ylabel("RMS difference, row offsets removed (nm)")
        axs[1, 2].legend(fontsize=8)
        axs[1, 2].set_title("trace/retrace alignment", fontsize=9)
        fig.suptitle(f"{name}: trace/retrace repeatability  RMS {res['rms_nm']:.1f} nm, flat {res['rms_flat_nm']:.1f} nm, "
                     f"robust sigma {res['sigma_mad_nm']:.1f} nm", fontsize=11)
        fig.tight_layout()
        savefig(fig, f"tr_{name}.png")
        print(f"  tr {name}: {time.time() - t0:.1f}s dx={res['dx_nm']:.0f}nm rms={res['rms_nm']:.2f} flat={res['rms_flat_nm']:.2f}")
    S["trace_retrace"] = out


# ------------------------------------------------------------------------------------------
# 2b. Independent repeatability: two scans of the same area
# ------------------------------------------------------------------------------------------


def register_2d(a, b, max_iter=200):
    """(dy, dx) with b(y + dy, x + dx) ~ a(y, x): phase correlation then RMS refinement."""
    dy0, dx0 = afm.estimate_shift_2d(a, b)

    def cost(v):
        bs = afm.shift_image(b, -v[0], -v[1])
        dd = a - bs
        c = 12 + int(max(abs(v[0]), abs(v[1])))
        dd = dd[c:-c, c:-c]
        dd = dd - np.nanmedian(dd)
        return float(np.sqrt(np.nanmean(dd ** 2)))

    res = optimize.minimize(cost, [dy0, dx0], method="Nelder-Mead", options={"xatol": 0.01, "fatol": 1e-8, "maxiter": max_iter})
    return float(res.x[0]), float(res.x[1]), float(res.fun), (dy0, dx0)


def sec_repeat(ds, S, cache):
    out = {}
    # --- wire: Region 2 (1000 px, earlier) vs Region 3 (500 px, exported) -------------------
    t2, fi2 = afm.native_channel("wire", "20um_1000px", "topography", "trace")
    r2, _ = afm.native_channel("wire", "20um_1000px", "topography", "retrace")
    tr2 = afm.trace_retrace_agreement(t2, r2, 0.02004, max_shift_px=8)
    m2 = tr2["maps"]["mean"]
    m2 = np.where(np.isfinite(m2), m2, np.nanmedian(m2))
    m2 = m2.reshape(500, 2, 500, 2).mean(axis=(1, 3))
    m3 = cache["wire_20um"]["maps"]["mean"]
    m3 = np.where(np.isfinite(m3), m3, np.nanmedian(m3))
    a, _ = afm.level(m3, "plane_masked")
    bb, _ = afm.level(m2, "plane_masked")
    dy, dx, c, pc = register_2d(a, bb)
    bs = afm.shift_image(bb, -dy, -dx)
    diff = a - bs
    fin = np.isfinite(diff)
    diff = diff - np.nanmedian(diff)
    dfit = np.where(fin, diff, 0)
    bow = diff - afm.poly_surface(dfit, 2, fin)
    px = ds["wire_20um"]["px"]
    sl = np.polyfit(bs[fin], a[fin], 1)[0]
    _, fi3 = afm.native_channel("wire", "20um", "topography", "trace")
    out["wire_region2_vs_region3"] = {
        "note": "two separate scans of the same nominal 20 um area (Region 2: 1000x1000 px, Region 3: 500x500 px, the exported one); "
                "Region 2 trace/retrace mean binned 2x2",
        "region2_trace_retrace_rms_nm": tr2["rms_nm"], "region2_dx_nm": tr2["dx_nm"],
        "region2_trace_retrace_flat_nm": tr2["rms_flat_nm"],
        "offset_px_dy_dx": [dy, dx], "offset_um_dy_dx": [dy * px, dx * px],
        "rms_diff_nm": float(np.nanstd(diff)) * NM, "rms_diff_after_bow_nm": float(np.nanstd(bow)) * NM,
        "height_scale_region3_vs_region2": float(sl),
        "region2_description": fi2.get("meta_data_raw_0", {}).get("timeStamp"),
    }
    np.save(OUT / "repeat_wire_r3_minus_r2_um.npy", diff.astype(np.float32))
    # --- polymer: contact AFM vs FIRE topography ---------------------------------------------
    mc = cache["polymer_fine_contact"]["maps"]["mean"]
    mf = cache["polymer_fine_fire"]["maps"]["mean"]
    mc = np.where(np.isfinite(mc), mc, np.nanmedian(mc))
    mf = np.where(np.isfinite(mf), mf, np.nanmedian(mf))
    lc, bgc = afm.level(mc, "lines_median_diff_masked")
    lf, bgf = afm.level(mf, "lines_median_diff_masked")
    # register on the stiffness-independent landmarks: band-passed heights
    dy, dx, c, pc = register_2d(lf, lc)
    lcs = afm.shift_image(lc, -dy, -dx)
    bgs = afm.shift_image(bgc.astype(float), -dy, -dx, order=0) > 0.5
    px = ds["polymer_fine_fire"]["px"]
    both = np.isfinite(lcs) & bgf & bgs
    d = lf - lcs
    d = d - np.nanmedian(d[both])
    out["polymer_contact_vs_fire"] = {
        "offset_px_dy_dx": [dy, dx], "offset_um_dy_dx": [dy * px, dx * px],
        "phase_corr_initial_px": list(pc),
        "nominal_stage_offset_um_dy": float(load_sample("polymer")["fine/fire_topography_trace"].extent[2]
                                           - load_sample("polymer")["fine/afm_topography_trace"].extent[2]),
        "rms_diff_all_nm": float(np.nanstd(d)) * NM,
        "rms_diff_background_nm": float(np.nanstd(d[both])) * NM,
    }
    cache["poly_reg"] = (dy, dx, lf, lcs)
    S["repeat"] = out
    # figure
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.5))
    imshow(axs[0, 0], a, "wire Region 3 (exported scan), mean", px=px)
    imshow(axs[0, 1], bs, f"wire Region 2 (earlier, 1000 px binned), shifted ({out['wire_region2_vs_region3']['offset_um_dy_dx'][1]:.2f}, {out['wire_region2_vs_region3']['offset_um_dy_dx'][0]:.2f}) um", px=px)
    imshow(axs[0, 2], diff, f"R3 - R2: RMS {out['wire_region2_vs_region3']['rms_diff_nm']:.1f} nm", cmap="RdBu_r", sym=True, px=px)
    pxp = ds["polymer_fine_fire"]["px"]
    imshow(axs[1, 0], lf, "polymer fine: FIRE topography (line-leveled)", px=pxp, pct=(2, 98))
    imshow(axs[1, 1], lcs, f"contact-mode topography, registered (dx={dx * pxp:.3f}, dy={dy * pxp:.3f} um)", px=pxp, pct=(2, 98))
    imshow(axs[1, 2], d, "FIRE - contact (domains: FIRE higher)", cmap="RdBu_r", sym=True, px=pxp, pct=(1, 98))
    fig.tight_layout()
    savefig(fig, "repeat_independent_scans.png")


# ------------------------------------------------------------------------------------------
# 3. Leveling and artifacts
# ------------------------------------------------------------------------------------------


def row_steps(z, mask):
    """Median-of-differences row steps (um) and robust z-score of each step."""
    off = afm.line_offsets(z, mask)
    st = np.diff(off)
    s = 1.4826 * np.median(np.abs(st - np.median(st)))
    return off, st, (st - np.median(st)) / s


def sec_leveling(ds, S, cache):
    out = {}
    for name, d in ds.items():
        res = cache[name]
        mm = res["maps"]["mean"]
        mm = np.where(np.isfinite(mm), mm, np.nanmedian(mm))
        lvp, bg = afm.level(mm, "plane_masked")
        off, st, zsc = row_steps(lvp, bg)
        # per-pass offsets: a tip change / jump shows in both passes at the same row
        ot, _, zt = row_steps(afm.level(d["trace"], "plane_masked")[0], bg)
        orr, _, zr = row_steps(afm.level(d["retrace"], "plane_masked")[0], bg)
        # frame-start transient: rows before the line offset settles to the level of rows 20-60
        base = np.median(off[20:60])
        sig_step = 1.4826 * np.median(np.abs(st - np.median(st)))
        settled = np.nonzero(np.abs(off - base) < max(0.003, 10 * sig_step))[0]
        n_trans = int(settled[0]) if settled.size else 0
        jumps = np.nonzero((np.abs(zt) > 8) & (np.abs(zr) > 8))[0] + 1
        jumps = jumps[jumps >= max(20, n_trans)]
        # persistence: offset level before/after over 10 rows
        jl = []
        for j in jumps:
            a0, a1 = off[max(0, j - 10):j], off[j:j + 10]
            jl.append({"row": int(j), "step_nm": float(st[j - 1]) * NM, "persistent_step_nm": float(np.median(a1) - np.median(a0)) * NM})
        # drift along slow axis: trend in the row offsets (large-scale, after plane removal it is curvature)
        rows = np.arange(len(off))
        trend = np.polyfit(rows, off, 2)
        out[name] = {
            "start_transient_rows": n_trans, "start_transient_um": n_trans * d["px"],
            "start_transient_first_row_offset_nm": float(off[0] - base) * NM,
            "line_offset_std_nm": float(np.std(off - np.polyval(trend, rows))) * NM,
            "line_offset_std_excl_first20_nm": float(np.std((off - np.polyval(trend, rows))[20:])) * NM,
            "row_step_robust_sigma_nm": float(1.4826 * np.median(np.abs(st - np.median(st)))) * NM,
            "n_rows_step_gt_5sigma_excl_first20": int(np.sum(np.abs(zsc[19:]) > 5)),
            "jumps_both_passes_gt_8sigma": jl[:20],
            "n_jumps_both_passes": int(len(jl)),
            "slow_axis_quadratic_trend_pp_nm": float(np.ptp(np.polyval(trend, rows))) * NM,
            "background_fraction": float(bg.mean()),
            "parachuting": res["downhill_uphill"],
        }
        cache[name + "_lv"] = (lvp, bg, off)
        cache[name + "_ntrans"] = n_trans
        # direct parachuting evidence: error signal pinned at its free-cantilever value, split by
        # whether the pixel is downhill or uphill *in that pass's own scan direction*
        lc = afm.lost_contact_maps(*d["native"])
        if lc is not None:
            pc = {"threshold_nm": lc["threshold_nm"], "free_value_nm": lc["free_value_nm"]}
            for pas, z_, sgn in (("trace", d["trace"], 1.0), ("retrace", d["retrace"], -1.0)):
                gx_, _ = afm.slope_maps(afm.level(z_, "plane_masked")[0], d["px"])
                down = sgn * gx_ < -np.tan(np.radians(10))     # trace runs +x, retrace -x
                up = sgn * gx_ > np.tan(np.radians(10))
                flat_ = np.abs(gx_) < np.tan(np.radians(2))
                L = lc[pas]
                pc[pas] = {"frac_all": float(L.mean()), "frac_on_downhill_gt10deg": float(L[down].mean()),
                           "frac_on_uphill_gt10deg": float(L[up].mean()), "frac_on_flat_lt2deg": float(L[flat_].mean())}
            out[name]["lost_contact"] = pc
    # damage done by per-line leveling on real relief: brass pit and polymer broad raised region
    dmg = {}
    bm = cache["brass_main"]["maps"]["mean"]
    bm = np.where(np.isfinite(bm), bm, np.nanmedian(bm))
    for sch in ("plane", "plane_masked", "poly2_masked", "lines_median_diff_masked", "vendor_line_linear"):
        lv, bg = afm.level(bm, sch)
        lv = lv - np.median(lv[cache["brass_main_lv"][1]])
        dmg.setdefault("brass_pit_min_nm", {})[sch] = float(np.nanmin(lv)) * NM
        # mean height of the band of rows through the pit, outside the pit (rows 0-140, cols 330-480)
        dmg.setdefault("brass_rows_through_pit_bg_median_nm", {})[sch] = float(np.median(lv[20:120, 360:480])) * NM
    pb = cache["polymer_broad"]["maps"]["mean"]
    pb = np.where(np.isfinite(pb), pb, np.nanmedian(pb))
    for sch in ("plane", "plane_masked", "poly2_masked", "lines_median_diff_masked", "vendor_line_linear"):
        lv, bg = afm.level(pb, sch)
        hi = lv[330:480, 10:80]
        lo = lv[100:250, 300:450]
        dmg.setdefault("polymer_broad_step_nm", {})[sch] = float(np.median(hi) - np.median(lo)) * NM
    out["leveling_damage"] = dmg
    S["leveling"] = out
    # figure: vendor vs own leveling, line offsets
    fig, axs = plt.subplots(3, 4, figsize=(20, 14))
    for i, (name, sl) in enumerate([("brass_main", None), ("polymer_fine_fire", None), ("polymer_broad", None)]):
        d = ds[name]
        mm = cache[name]["maps"]["mean"]
        mm = np.where(np.isfinite(mm), mm, np.nanmedian(mm))
        v = afm.vendor_line_detrend(mm)
        lvp, bg, off = cache[name + "_lv"]
        ll, _ = afm.level(mm, "lines_median_diff_masked")
        imshow(axs[i, 0], v, f"{name}: vendor per-line linear", px=d["px"], pct=(1, 99))
        imshow(axs[i, 1], lvp, "masked plane (this work)", px=d["px"], pct=(1, 99))
        imshow(axs[i, 2], ll, "masked plane + median-of-differences rows", px=d["px"], pct=(1, 99))
        axs[i, 3].plot(off * NM, np.arange(len(off)) * d["px"], "k-", lw=0.7)
        axs[i, 3].invert_yaxis()
        axs[i, 3].set_xlabel("row offset (nm)")
        axs[i, 3].set_ylabel("y (um)")
        axs[i, 3].set_title("median-of-differences line offsets", fontsize=9)
        bgm = np.ma.masked_where(bg, np.ones_like(lvp))
        axs[i, 1].imshow(bgm, cmap="autumn", alpha=0.25, extent=(0, lvp.shape[1] * d["px"], lvp.shape[0] * d["px"], 0))
    fig.tight_layout()
    savefig(fig, "leveling_comparison.png")
    # artifact profiles: steepest edges, trace vs retrace vs error
    fig, axs = plt.subplots(2, 3, figsize=(18, 8))
    for ax, name in zip(axs.ravel(), ds):
        d = ds[name]
        res = cache[name]
        ta, ra = res["maps"]["trace"], res["maps"]["retrace"]
        mm = res["maps"]["mean"]
        gx = np.gradient(np.nan_to_num(mm, nan=np.nanmedian(mm)), axis=1)
        gx[:, :15] = gx[:, -15:] = 0
        iy, ix = np.unravel_index(np.argmax(np.abs(gx)), gx.shape)
        lo, hi = max(0, ix - 40), min(mm.shape[1], ix + 40)
        xs = (np.arange(lo, hi) - ix) * d["px"]
        ax.plot(xs, ta[iy, lo:hi] * NM, "r-", label="trace (+x)")
        ax.plot(xs, ra[iy, lo:hi] * NM, "b-", label="retrace (-x)")
        try:
            smp, fld = d["native"]
            et, _ = afm.native_channel(smp, fld, "error signal", "trace")
            er, _ = afm.native_channel(smp, fld, "error signal", "retrace")
            ax2 = ax.twinx()
            ax2.plot(xs, et[iy, lo:hi] * NM, "r:", lw=0.8)
            ax2.plot(xs, er[iy, lo:hi] * NM, "b:", lw=0.8)
            ax2.set_ylabel("error signal (nm, dotted)", fontsize=8)
        except KeyError:
            pass
        ax.set_title(f"{name}: steepest fast-axis edge, row {iy}", fontsize=9)
        ax.set_xlabel("x from edge (um)")
        ax.set_ylabel("height (nm)")
        ax.legend(fontsize=7)
    axs.ravel()[-1].axis("off")
    fig.tight_layout()
    savefig(fig, "artifact_edge_profiles.png")


# ------------------------------------------------------------------------------------------
# 4. Tip
# ------------------------------------------------------------------------------------------


def sec_tip(ds, S, cache):
    out = {}
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for name, d in ds.items():
        res = cache[name]
        mm = res["maps"]["mean"]
        mm = np.where(np.isfinite(mm), mm, np.nanmedian(mm))
        lv, _ = afm.level(mm, "plane_masked")
        noise = res["single_pass_noise_nm"] / NM
        tip, info = afm.blind_tip(lv, half_size_px=6, thresh=noise, n_iter=25)
        st = afm.tip_profile_stats(tip, d["px"])
        sens = {}
        for f_ in (0.0, 3.0):
            t_, _ = afm.blind_tip(lv, half_size_px=6, thresh=f_ * noise, n_iter=25)
            sens[f"thresh_{f_:g}sigma"] = [round(r_["reachable_depth_nm"], 1) for r_ in afm.tip_profile_stats(t_, d["px"])["profile"]]
        nom = afm.nominal_tip(d["px"], half_size_px=6)
        sn = afm.tip_profile_stats(nom, d["px"])
        rec = afm.erode(lv, tip)
        diff = lv - rec
        frac = float(np.mean(diff > 2 * noise))
        slope = res["maps"]["slope_deg"]
        out[name] = {"blind": {**info, **st}, "nominal_cone_35deg_r5nm": sn,
                     "fraction_px_tip_limited_blind": frac,
                     "slope_p99_deg": float(np.nanpercentile(slope, 99)), "slope_p999_deg": float(np.nanpercentile(slope, 99.9)),
                     "slope_max_deg": float(np.nanmax(slope)), "thresh_nm": noise * NM,
                     "reachable_depth_sensitivity_nm": sens,
                     "frac_px_slope_gt_55deg": float(np.nanmean(slope > 55)), "frac_px_slope_gt_45deg": float(np.nanmean(slope > 45))}
        np.save(OUT / f"tip_{name}_blind_um.npy", tip.astype(np.float32))
        h = tip.shape[0] // 2
        r = (np.arange(tip.shape[0]) - h) * d["px"]
        axs[0].plot(r, -tip[h] * NM, "-o", ms=3, label=name)
    r = (np.arange(13) - 6) * 0.045
    axs[0].plot(r, -afm.nominal_tip(0.045, half_size_px=6)[6] * NM, "k--", label="nominal cone 35 deg (45 nm px)")
    axs[0].set_ylim(0, 400)
    axs[0].set_xlabel("lateral offset from apex along x (um)")
    axs[0].set_ylabel("tip surface above apex (nm)")
    axs[0].set_title("blind-estimated effective tip (x cross-section)", fontsize=9)
    axs[0].legend(fontsize=7)
    cache["tipfig"] = (fig, axs)
    # brass pit: trace vs retrace depth, profile
    b = ds["brass_main"]
    res = cache["brass_main"]
    ta, ra, mm = res["maps"]["trace"], res["maps"]["retrace"], res["maps"]["mean"]
    bgmask = cache["brass_main_lv"][1] if "brass_main_lv" in cache else afm.robust_background_mask(np.nan_to_num(mm, nan=np.nanmedian(mm)))
    _, bg2 = afm.level(np.where(np.isfinite(mm), mm, np.nanmedian(mm)), "poly2_masked")

    # same leveling as the main analysis (masked plane + background-only row offsets), so the
    # frame-start transient at the top of the brass frame is not mistaken for part of the pit;
    # one correction surface from the mean, applied to both passes
    mmf = np.where(np.isfinite(mm), mm, np.nanmedian(mm))
    corr = mmf - afm.level_with_mask(mmf, MAIN_LEVEL, bg2)
    lt, lr, lm = ta - corr, ra - corr, mmf - corr
    from skimage.filters import apply_hysteresis_threshold
    from skimage.measure import label, regionprops
    pit = apply_hysteresis_threshold(-lm, 0.040, 0.150)   # core deeper than 150 nm, grown to 40 nm
    lab = label(pit)
    big = max(regionprops(lab), key=lambda p: p.area)
    pm = lab == big.label
    iy, ix = np.unravel_index(np.argmin(np.where(pm, lm, np.inf)), lm.shape)
    # depth of trace / retrace at their own minima inside the pit
    pit_info = {"area_um2": float(big.area * b["px"] ** 2), "major_um": float(big.axis_major_length * b["px"]),
                "minor_um": float(big.axis_minor_length * b["px"]), "orientation_deg": float(np.degrees(big.orientation)),
                "min_mean_nm": float(lm[iy, ix]) * NM, "min_trace_nm": float(np.nanmin(np.where(pm, lt, np.nan))) * NM,
                "min_retrace_nm": float(np.nanmin(np.where(pm, lr, np.nan))) * NM,
                "rms_trace_minus_retrace_in_pit_nm": float(np.nanstd((lt - lr)[pm])) * NM,
                "rms_trace_minus_retrace_pit_bottom_nm": float(np.nanstd((lt - lr)[pm & (lm < 0.7 * lm[iy, ix])])) * NM,
                "deepest_px": [int(iy), int(ix)],
                "volume_um3": float(np.sum(lm[pm]) * b["px"] ** 2),
                "segmentation": f"{MAIN_LEVEL} leveling (mask from poly2 robust background); hysteresis: core < -150 nm grown to < -40 nm",
                "depth_by_leveling_nm": S.get("leveling", {}).get("leveling_damage", {}).get("brass_pit_min_nm")}
    # wall slopes and width at depth along the fast axis row through the deepest point
    row = lm[iy]
    gx = np.gradient(row, b["px"])
    seg = slice(max(0, ix - 40), min(len(row), ix + 40))
    pit_info["max_wall_slope_deg_fast_axis"] = float(np.degrees(np.arctan(np.nanmax(np.abs(gx[seg])))))
    gall = res["maps"]["slope_deg"]
    pit_info["max_slope_deg_in_pit_2d"] = float(np.nanmax(np.where(ndi.binary_dilation(pm, iterations=2), gall, np.nan)))
    pit_info["p95_slope_deg_in_pit_2d"] = float(np.nanpercentile(gall[ndi.binary_dilation(pm, iterations=2)], 95))
    # width at half depth along the minor axis direction
    ang = big.orientation  # radians, skimage: angle between row axis and major axis
    # profile along the minor axis through the deepest point
    t = np.linspace(-2.0, 2.0, 161)
    # major axis direction vector in (row, col) = (cos(ang), sin(ang)); minor is perpendicular
    vr, vc = -np.sin(ang), np.cos(ang)
    rr_ = iy + t / b["px"] * vr
    cc_ = ix + t / b["px"] * vc
    prof = {k: ndi.map_coordinates(np.nan_to_num(z, nan=0), [rr_, cc_], order=1) for k, z in (("mean", lm), ("trace", lt), ("retrace", lr))}
    half = prof["mean"] < 0.5 * lm[iy, ix]
    pit_info["width_at_half_depth_minor_um"] = float(half.sum() * (t[1] - t[0]))
    ntr = cache.get("brass_main_ntrans", 0)
    pit_info["deepest_row_in_start_transient"] = bool(iy < ntr)
    pit_info["start_transient_rows"] = int(ntr)
    pit_info["min_mean_nm_rows_after_transient"] = float(np.min(np.where(pm[ntr:], lm[ntr:], np.inf))) * NM
    pit_info["pit_rows_span"] = [int(np.nonzero(pm.any(axis=1))[0][0]), int(np.nonzero(pm.any(axis=1))[0][-1])]
    for f_ in (0.8, 0.9):
        pit_info[f"width_at_{int(f_ * 100)}pct_depth_minor_um"] = float((prof["mean"] < f_ * lm[iy, ix]).sum() * (t[1] - t[0]))
        pit_info[f"nominal_cone_width_at_{int(f_ * 100)}pct_depth_um"] = float(2 * (1 - f_) * abs(lm[iy, ix]) * np.tan(np.radians(35)))
    # pixels within 10 % of the deepest value (how flat / extended the floor is)
    pit_info["floor_area_within_10pct_of_min_um2"] = float(np.sum(pm & (lm < 0.9 * lm[iy, ix])) * b["px"] ** 2)
    # blind tip reachable depth at that half width
    tipb = np.load(OUT / "tip_brass_main_blind_um.npy")
    st = afm.tip_profile_stats(tipb, b["px"])
    pit_info["blind_tip_reachable_depth_by_trench_width"] = st["profile"]
    # erosion with the bluntest tip consistent with the image: the largest correction any
    # admissible tip implies. If it is ~0 at the floor, the floor is an apex-contact region.
    # Fit test: place a tip with its apex at the imaged floor; how far would the imaged walls hold
    # it up? hold_up = max_d [I(x+d) + P(d)] - I(x) (dilation of the image at the deepest pixel).
    # 0 means the tip fits inside the imaged pit with its apex on the floor.
    for nm_, tp in (("blind_bluntest", tipb), ("nominal_cone", afm.nominal_tip(b["px"], half_size_px=6))):
        dil = afm.dilate(lm, tp)
        pit_info[f"hold_up_at_deepest_{nm_}_nm"] = float(dil[iy, ix] - lm[iy, ix]) * NM
    # erosion with the bluntest tip: correction of the pit walls (the floor minimum cannot be corrected by erosion)
    rec = afm.erode(lm, tipb)
    pit_info["blind_erosion_correction_walls_p95_nm"] = float(np.percentile(((lm - rec) * NM)[pm], 95))
    # can the nominal cone reach the bottom? needs width >= 2 * depth * tan(35 deg)
    pit_info["nominal_cone_min_width_for_depth_um"] = float(2 * abs(lm[iy, ix]) * np.tan(np.radians(35)))
    out["brass_pit"] = pit_info
    ax = axs[1]
    for k, c in (("trace", "r"), ("retrace", "b"), ("mean", "k")):
        ax.plot(t, prof[k] * NM, c + "-", label=k, lw=1)
    # nominal tip drawn at the deepest point
    rr = np.linspace(-1, 1, 201)
    ax.plot(rr, lm[iy, ix] * NM + np.abs(rr) / np.tan(np.radians(35)) * NM, "g--", lw=0.8, label="nominal 35 deg cone at bottom")
    ax.set_ylim(lm[iy, ix] * NM - 40, 60)
    ax.set_xlabel("distance along pit minor axis (um)")
    ax.set_ylabel("height (nm)")
    ax.set_title("brass inclusion/pit: profile through deepest point", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "tip_and_pit.png")
    S["tip"] = out


# ------------------------------------------------------------------------------------------
# 5. Roughness
# ------------------------------------------------------------------------------------------


def sec_rough(ds, S, cache):
    out = {}
    windows = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    figp, axp = plt.subplots(1, 3, figsize=(18, 5))
    for name, d in ds.items():
        res = cache[name]
        ta, ra = res["maps"]["trace"], res["maps"]["retrace"]
        fin = np.isfinite(ta) & np.isfinite(ra)
        # crop the columns lost to alignment
        cols = np.nonzero(fin.all(axis=0))[0]
        sl = (slice(None), slice(cols[0], cols[-1] + 1))
        # drop the rows of the frame-start z transient (see leveling section)
        r0 = cache.get(name + "_ntrans", 0)
        ta, ra = ta[r0:, sl[1]], ra[r0:, sl[1]]
        mm = 0.5 * (ta + ra)
        r = {}
        # leveling dependence (full field, features included)
        lev = {}
        for sch in afm.LEVEL_SCHEMES:
            lv, bg = afm.level(mm, sch)
            rr_ = afm.roughness(lv, d["px"])
            lev[sch] = {k: rr_[k] for k in ("Sa_nm", "Sq_nm", "Sz_nm", "Ssk", "Sku", "Sdq_deg", "Sdr_pct")}
        r["by_leveling_full_field"] = lev
        # main metrics with uncertainty: masked plane + median-of-differences rows (same mask for
        # both passes), full field and background-only
        r["rows_dropped_start_transient"] = int(r0)
        r["main_leveling"] = MAIN_LEVEL
        # the correction surface (plane + row offsets) is computed on the mean and subtracted from
        # both passes, so the leveling's own random-walk error does not inflate u_trace_retrace
        lvm0, bg = afm.level(mm, MAIN_LEVEL)
        corr = mm - lvm0
        lvt, lvr = ta - corr, ra - corr
        r["full_field"] = afm.metrics_with_uncertainty(lvt, lvr, d["px"])
        r["background_only"] = afm.metrics_with_uncertainty(lvt, lvr, d["px"], mask=bg)
        r["background_fraction"] = float(bg.mean())
        lvm = 0.5 * (lvt + lvr)
        # window dependence
        r["sq_vs_window_plane_per_tile"] = afm.sq_vs_window(lvm, d["px"], windows)
        # PSD / HHCF / correlation length (trace and retrace separately for uncertainty)
        k, c = afm.radial_psd(lvm, d["px"])
        rhh, H = afm.hhcf_fast(lvm, d["px"])
        fit = afm.fit_hhcf(rhh, H)
        fit_t = afm.fit_hhcf(*afm.hhcf_fast(lvt, d["px"]))
        fit_r = afm.fit_hhcf(*afm.hhcf_fast(lvr, d["px"]))
        acf = afm.acf_length_fast(lvm, d["px"])
        r["hhcf_fit"] = {**fit, "u_xi_trace_retrace_um": abs(fit_t.get("xi_um", np.nan) - fit_r.get("xi_um", np.nan)) / 2,
                         "u_alpha_trace_retrace": abs(fit_t.get("alpha", np.nan) - fit_r.get("alpha", np.nan)) / 2}
        r["acf_1e_length_fast_um"] = acf
        r["acf_1e_length_trace_retrace_um"] = [afm.acf_length_fast(lvt, d["px"]), afm.acf_length_fast(lvr, d["px"])]
        np.save(OUT / f"psd_{name}.npy", np.c_[k, c].astype(np.float64))
        out[name] = r
        axp[0].loglog(k, c, label=name, lw=1)
        axp[1].loglog(rhh, np.sqrt(H) * NM, label=name, lw=1)
        sv = r["sq_vs_window_plane_per_tile"]
        med = np.array([x["Sq_median_nm"] for x in sv])
        lo_hi = np.array([x["Sq_p16_p84_nm"] for x in sv])
        axp[2].errorbar([x["window_um"] for x in sv], med, yerr=[med - lo_hi[:, 0], lo_hi[:, 1] - med],
                        marker="o", ms=3, capsize=2, label=name)
        # local roughness maps
        fig, axs = plt.subplots(1, 5, figsize=(25, 4.6))
        imshow(axs[0], lvm, f"{name}: height ({MAIN_LEVEL})", px=d["px"])
        for ax, wu in zip(axs[1:], (0.5, 1.0, 2.0, 5.0)):
            lr = afm.local_roughness(lvm, d["px"], wu)
            np.save(OUT / f"localSq_{name}_{wu:g}um.npy", lr.astype(np.float32))
            imshow(ax, lr, f"local Sq, {wu:g} um window (plane per window)", cmap="viridis", pct=(1, 99), px=d["px"])
        fig.tight_layout()
        savefig(fig, f"local_roughness_{name}.png")
    # noise floor lines
    axp[0].set_xlabel("spatial frequency k (1/um)")
    axp[0].set_ylabel("radial PSD C(k) (um^4)")
    axp[0].legend(fontsize=7)
    axp[0].set_title("radially averaged PSD (Hann window)", fontsize=9)
    axp[1].set_xlabel("lag r along fast axis (um)")
    axp[1].set_ylabel("sqrt(HHCF) (nm)")
    axp[1].set_title("height-height correlation (fast axis)", fontsize=9)
    axp[1].legend(fontsize=7)
    axp[2].set_xscale("log")
    axp[2].set_yscale("log")
    axp[2].set_xlabel("window side (um), each tile plane-leveled")
    axp[2].set_ylabel("Sq (nm), median and 16-84 % range over tiles")
    axp[2].set_title("roughness depends on the measurement window", fontsize=9)
    axp[2].legend(fontsize=7)
    for ax in axp:
        ax.grid(alpha=0.3, which="both")
    figp.tight_layout()
    savefig(figp, "roughness_scale.png")
    S["roughness"] = out


# ------------------------------------------------------------------------------------------
# 6. Segmentation
# ------------------------------------------------------------------------------------------


def summarize_props(props, keys=("eq_diam_um", "height_max_nm", "height_mean_nm", "area_um2")):
    out = {"n": len(props)}
    for k in keys:
        v = np.array([p[k] for p in props if k in p and np.isfinite(p[k])])
        if v.size:
            out[k] = {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
                      "mean": float(v.mean()), "std": float(v.std())}
    return out


def banding_test(st_t, st_r, topo, px, lo_um, hi_um, soft_thr_log10=4.43):
    """Is the periodic banding in the FIRE stiffness map reproducible and tied to the sample?
    Band-pass (difference of Gaussians lo..hi um) log10 stiffness of trace and retrace and the
    topography; correlate them on matrix pixels (soft domains dilated by 6 px excluded, first
    20 rows and 10 edge columns excluded). Also correlate the column-averaged band profile of the
    upper and lower half of the frame: ~1 would mean straight stripes locked to the scan line."""
    st = np.log10(np.clip(st_t, 1, None))
    sr = np.log10(np.clip(st_r, 1, None))

    def bp(z):
        z = np.nan_to_num(z, nan=np.nanmedian(z))
        return ndi.gaussian_filter(z, lo_um / px / 2.5) - ndi.gaussian_filter(z, hi_um / px / 2.5)
    m = np.isfinite(st) & np.isfinite(sr) & np.isfinite(topo)
    m[:20] = False
    m[:, :10] = False
    m[:, -10:] = False
    soft = ndi.binary_dilation(ndi.median_filter(0.5 * (np.nan_to_num(st) + np.nan_to_num(sr)), 3) < soft_thr_log10, iterations=6)
    m &= ~soft
    bt, br, btp = bp(st), bp(sr), bp(topo)
    n2 = m.shape[0] // 2
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ct = np.nanmean(np.where(m, 0.5 * (bt + br), np.nan)[20:n2], axis=0)
        cb = np.nanmean(np.where(m, 0.5 * (bt + br), np.nan)[n2:], axis=0)
    ok = np.isfinite(ct) & np.isfinite(cb)
    return {"band_um": [lo_um, hi_um], "corr_trace_retrace": float(np.corrcoef(bt[m], br[m])[0, 1]),
            "corr_stiffness_vs_topography": float(np.corrcoef(0.5 * (bt + br)[m], btp[m])[0, 1]),
            "corr_column_profile_top_vs_bottom_half": float(np.corrcoef(ct[ok], cb[ok])[0, 1]),
            "band_rms_log10": float(np.std(0.5 * (bt + br)[m]))}


def seg_brass(ds, S, cache):
    d = ds["brass_main"]
    px = d["px"]
    res = cache["brass_main"]
    mm = res["maps"]["mean"]
    mm = np.where(np.isfinite(mm), mm, np.nanmedian(mm))
    lv, bg = afm.level(mm, MAIN_LEVEL)   # masked plane + background-only row offsets (removes the frame-start transient)
    noise = res["single_pass_noise_nm"] / NM
    out = {"leveling": MAIN_LEVEL}
    # pit / inclusion: hysteresis, core deeper than 150 nm grown to 40 nm; other depressions > 60 nm
    from skimage.filters import apply_hysteresis_threshold
    from skimage.measure import label, regionprops
    from skimage.morphology import remove_small_objects, skeletonize
    pitm = apply_hysteresis_threshold(-lv, 0.040, 0.150)
    lab_pit, pits = afm.segment_blobs(-np.where(pitm, lv, 0), px, 0.039, min_area_px=20)
    out["pits_core_gt150nm"] = [{k: p[k] for k in ("cy", "cx", "area_um2", "eq_diam_um", "height_max_nm", "major_um", "minor_um", "orientation_deg", "volume_um3")} for p in pits]
    _, dep = afm.segment_blobs(-np.where(pitm, 0, lv), px, 0.06, min_area_px=6)
    out["other_depressions_gt60nm"] = [{k: p[k] for k in ("cy", "cx", "eq_diam_um", "height_max_nm")} for p in dep]
    # scratches: valleys relative to a local median (0.7 um), elongated
    rel = lv - ndi.median_filter(lv, size=15)
    rid = afm.ridge_filter(lv, sigmas_px=(1.0, 1.5, 2.0))
    thr_r = np.percentile(rid, 90)
    cand = (rid > thr_r) & (rel < -1.5 * noise) & (lab_pit == 0)
    cand = remove_small_objects(cand, max_size=14)
    lab = label(cand)
    scr = []
    keep = np.zeros(lab.max() + 1, bool)
    for p in regionprops(lab, intensity_image=rel):
        if p.axis_major_length * px < 0.8 or p.eccentricity < 0.97:
            continue
        keep[p.label] = True
        sk = skeletonize(lab[p.slice] == p.label)
        length = sk.sum() * px
        scr.append({"length_um": float(length), "orientation_deg": float(np.degrees(p.orientation)),
                    "depth_median_nm": float(-np.median(rel[lab == p.label])) * NM,
                    "depth_max_nm": float(-np.min(rel[lab == p.label])) * NM,
                    "width_um": float(p.area * px ** 2 / max(length, px))})
    smask = keep[lab]
    out["scratches"] = {"n_segments": len(scr), "total_length_um": float(sum(s["length_um"] for s in scr)),
                        "area_fraction": float(smask.mean()),
                        "depth_median_nm": summarize_props(scr, ("depth_median_nm", "depth_max_nm", "width_um", "length_um")),
                        "orientation_hist_deg": np.histogram([s["orientation_deg"] for s in scr], bins=12, range=(-90, 90))[0].tolist(),
                        "method": "Sato valley filter (sigma 1-2 px) top 10 %, depth below 0.7 um median > 1.5x single-pass noise, "
                                  "elongated components (eccentricity > 0.97, major axis > 0.8 um)"}
    # particles / protrusions
    bgl = afm.local_background(lv, px, 1.0)
    lab_p, parts = afm.segment_blobs(lv, px, max(0.008, 4 * noise), min_area_px=6, bg=bgl, smooth_px=1.0, min_minor_px=2.5)
    near_pit = ndi.binary_dilation(lab_pit > 0, iterations=int(0.5 / px))
    inpit = {int(v) for v in np.unique(lab_p[near_pit]) if v}
    out["protrusions_excluded_in_or_near_pit"] = len(inpit)
    parts = [q for q in parts if q["label"] not in inpit]
    lab_p = np.where(np.isin(lab_p, list(inpit)), 0, lab_p)
    out["protrusions_gt_max(8nm,4sigma)"] = summarize_props(parts)
    out["protrusions_list"] = [{k: p[k] for k in ("cy", "cx", "eq_diam_um", "height_max_nm")} for p in parts]
    # two-level test on the background (features, scratches, particles excluded)
    feat = (lab_pit > 0) | smask | (lab_p > 0)
    feat = ndi.binary_dilation(feat, iterations=2)
    sel = ~feat & np.isfinite(lv)
    sel[:cache.get("brass_main_ntrans", 0)] = False          # frame-start transient rows
    out["two_level_rows_excluded"] = int(cache.get("brass_main_ntrans", 0))
    lv3 = afm.level_poly(lv, 3, sel)
    lv3 = lv3 - np.median(lv3[sel])
    g = afm.gmm_levels(lv3[sel] * NM, max_k=3)
    sm = ndi.gaussian_filter(lv3, 0.3 / px)
    g_s = afm.gmm_levels(sm[sel] * NM, max_k=3)
    out["two_level_test"] = {"gmm_on_poly3_leveled_background_nm": g, "gmm_on_smoothed_0p3um_nm": g_s,
                             "note": "BIC always favors extra components for non-Gaussian large samples; a real two-phase "
                                     "polish step needs separated modes with spatially coherent regions"}
    # spatial coherence of the two GMM classes on smoothed heights
    if len(g_s["by_k"][2]["means"]) == 2:
        thr = np.mean(g_s["by_k"][2]["means"]) / NM
        cls = (sm > thr) & sel
        labc = label(cls)
        sizes = np.bincount(labc.ravel())[1:]
        out["two_level_test"]["upper_class_components"] = int(len(sizes))
        out["two_level_test"]["upper_class_largest_area_frac"] = float(sizes.max() / sel.sum()) if sizes.size else 0.0
        out["two_level_test"]["mode_separation_nm"] = float(np.diff(g_s["by_k"][2]["means"])[0])
    np.save(OUT / "seg_brass_labels.npy", np.stack([lab_pit > 0, smask, lab_p > 0]).astype(np.uint8))
    fig, axs = plt.subplots(1, 3, figsize=(20, 6.5))
    imshow(axs[0], lv, f"brass height ({MAIN_LEVEL})", px=px, pct=(1, 99.5))
    ov = np.zeros(lv.shape + (4,))
    ov[lab_pit > 0] = (1, 0, 0, 0.6)
    ov[smask] = (0, 0.8, 1, 0.7)
    ov[lab_p > 0] = (1, 1, 0, 0.9)
    axs[1].imshow(sm * NM, cmap="gray", extent=(0, lv.shape[1] * px, lv.shape[0] * px, 0), vmin=np.percentile(sm * NM, 1), vmax=np.percentile(sm * NM, 99))
    axs[1].imshow(ov, extent=(0, lv.shape[1] * px, lv.shape[0] * px, 0))
    axs[1].set_title(f"pit (red), {len(scr)} scratch segments (cyan), {len(parts)} protrusions (yellow)", fontsize=9)
    axs[2].hist(lv3[sel] * NM, bins=300, color="0.5", density=True, label="background, poly3")
    axs[2].hist(sm[sel] * NM, bins=300, histtype="step", color="k", density=True, label="smoothed 0.3 um")
    axs[2].set_xlabel("height (nm)")
    axs[2].set_yscale("log")
    axs[2].legend(fontsize=8)
    axs[2].set_title("height distribution of the background (two-level test)", fontsize=9)
    fig.tight_layout()
    savefig(fig, "seg_brass.png")
    return out


def seg_polymer_fine(ds, S, cache):
    p = load_sample("polymer")
    d = ds["polymer_fine_fire"]
    px = d["px"]
    res = cache["polymer_fine_fire"]
    dx = res["dx_px"]
    mm = res["maps"]["mean"]
    mm = np.where(np.isfinite(mm), mm, np.nanmedian(mm))
    lv, bg = afm.level(mm, "lines_median_diff_masked")
    noise = res["single_pass_noise_nm"] / NM
    # FIRE channels on the same mid-position grid as the topography mean (half-shifts applied)
    def mid(tr, rr):
        return afm.shift_image(tr, 0, dx / 2), afm.shift_image(rr, 0, -dx / 2)
    st_t, st_r = mid(p["fine/fire_stiffness_trace"].data.astype(float), p["fine/fire_stiffness_retrace"].data.astype(float))
    ad_t, ad_r = mid(p["fine/fire_adhesion_trace"].data.astype(float), p["fine/fire_adhesion_retrace"].data.astype(float))
    stm = np.sqrt(np.clip(st_t, 1, None) * np.clip(st_r, 1, None))   # cubic shift can overshoot below 0 at edges
    adm = 0.5 * (ad_t + ad_r)
    out = {}
    # topography objects: above a 3 um rolling background
    bgl = afm.local_background(lv, px, 3.0)
    h = lv - bgl
    hres = h[bg]
    sig_bg = 1.4826 * np.median(np.abs(hres - np.median(hres)))
    thr = max(0.006, 3 * noise, 2 * sig_bg)
    blob_kw = dict(min_area_px=8, smooth_px=1.0, min_minor_px=3.0)
    lab, objs = afm.segment_blobs(lv, px, thr, bg=bgl, extra={"log10_stiffness": np.log10(stm), "adhesion_nN": adm}, **blob_kw)
    out["background_texture_sigma_nm"] = sig_bg * NM
    out["blob_rule"] = ("height above a 3 um rolling background (gray opening, debiased to the noise mode), smoothed 1 px, "
                        "> max(6 nm, 3 x single-pass noise, 2 x background sigma); area >= 8 px; minor axis >= 3 px")
    tall = [o for o in objs if o["height_max_nm"] > 60]
    dom = [o for o in objs if o["height_max_nm"] <= 60]
    # depressions (dark round spots in FIRE topography)
    labd, deps = afm.segment_blobs(-lv, px, thr, bg=afm.local_background(-lv, px, 3.0),
                                   extra={"log10_stiffness": np.log10(stm), "adhesion_nN": adm}, **blob_kw)
    deps = [o for o in deps if o["eq_diam_um"] > 0.2]
    out["topography_objects_threshold_nm"] = thr * NM
    out["domains_protruding"] = summarize_props(dom)
    out["tall_particles_gt60nm"] = summarize_props(tall)
    out["depressions"] = summarize_props(deps)
    out["depressions"]["mechanics"] = summarize_props(deps, ("log10_stiffness", "adhesion_nN"))
    out["protruding_domains_mechanics"] = summarize_props(dom, ("log10_stiffness", "adhesion_nN"))
    out["tall_particles_mechanics"] = summarize_props(tall, ("log10_stiffness", "adhesion_nN"))
    out["domain_list"] = [{k: o[k] for k in ("cy", "cx", "eq_diam_um", "height_max_nm", "height_mean_nm", "log10_stiffness", "adhesion_nN", "touches_edge")} for o in objs]
    # stiffness segmentation (soft regions): Otsu on log10 stiffness
    from skimage.filters import threshold_otsu
    from skimage.measure import label, regionprops
    ls = np.log10(np.nan_to_num(stm, nan=np.nanmedian(stm)))
    ls_s = ndi.median_filter(ls, 3)
    t_otsu = threshold_otsu(ls_s)
    soft = ls_s < t_otsu
    from skimage.morphology import remove_small_objects
    soft = remove_small_objects(soft, max_size=7)
    labs = label(soft)
    soft_objs = [{"cy": q.centroid[0], "cx": q.centroid[1], "eq_diam_um": q.equivalent_diameter_area * px, "area_px": q.area} for q in regionprops(labs)]
    # classify every soft region by its topography (median height of its core above the debiased background)
    hb = lv - afm.local_background(lv, px, 3.0)
    cls_counts = {"raised": 0, "tall_gt60nm": 0, "depressed": 0, "flat": 0}
    for q in regionprops(labs):
        m_ = labs[q.slice] == q.label
        core_ = ndi.binary_erosion(m_, iterations=1) if m_.sum() > 12 else m_
        hv = hb[q.slice][core_]
        hmax = np.nanpercentile(hv, 95)
        hmed = np.nanmedian(hv)
        c = "tall_gt60nm" if hmax > 0.060 else "raised" if hmed > thr else "depressed" if hmed < -thr else "flat"
        cls_counts[c] += 1
        so = next(o for o in soft_objs if o["area_px"] == q.area and abs(o["cy"] - q.centroid[0]) < 1e-6)
        so.update({"topo_class": c, "height_median_nm": float(hmed) * NM, "height_p95_nm": float(hmax) * NM})
    out["stiffness_soft_regions"] = {"otsu_log10": float(t_otsu), "n": len(soft_objs),
                                     "eq_diam_um": summarize_props(soft_objs, ("eq_diam_um",)).get("eq_diam_um"),
                                     "area_fraction": float(soft.mean()), "by_topography_class": cls_counts,
                                     "raised_height_median_nm": summarize_props([o for o in soft_objs if o.get("topo_class") == "raised"],
                                                                                ("height_median_nm", "height_p95_nm", "eq_diam_um"))}
    # periodic banding in the stiffness map (matrix only): 2-D FFT peak
    zf = np.where(matrix_pre := (bg & ~ndi.binary_dilation(soft, iterations=4)), ls - np.median(ls[bg & ~soft]), 0)
    F = np.abs(np.fft.fftshift(np.fft.fft2(zf)))
    cy_, cx_ = np.array(F.shape) // 2
    F[cy_ - 3:cy_ + 4, cx_ - 3:cx_ + 4] = 0
    iy, ix = np.unravel_index(np.argmax(F), F.shape)
    ky, kx = (iy - cy_) / (F.shape[0] * px), (ix - cx_) / (F.shape[1] * px)
    out["stiffness_banding_fft_peak"] = {"period_um": float(1 / np.hypot(kx, ky)), "angle_deg_from_x": float(np.degrees(np.arctan2(ky, kx))),
                                         "period_lines": float(1 / np.hypot(kx, ky) / px)}
    out["stiffness_banding_test"] = banding_test(st_t, st_r, mm, px, 1.0, 3.0, t_otsu)
    # overlap of topography objects (domains + tall) with soft regions
    topo_mask = lab > 0
    inter = (topo_mask & soft).sum()
    out["overlap"] = {"dice": float(2 * inter / (topo_mask.sum() + soft.sum())),
                      "iou": float(inter / (topo_mask | soft).sum()),
                      "frac_topo_px_soft": float(inter / topo_mask.sum()), "frac_soft_px_raised": float(inter / soft.sum())}
    pa = np.array([[o["cy"], o["cx"]] for o in objs])
    pb = np.array([[o["cy"], o["cx"]] for o in soft_objs])
    pairs = afm.match_points(pa, pb, 0.3 / px)
    out["overlap"]["objects_matched_within_0p3um"] = int(len(pairs))
    out["overlap"]["frac_topo_objects_matched"] = float(len(pairs) / max(len(pa), 1))
    out["overlap"]["frac_soft_objects_matched"] = float(len(pairs) / max(len(pb), 1))
    if len(pairs):
        dd = (pa[pairs[:, 0]] - pb[pairs[:, 1]]) * px
        out["overlap"]["centroid_offset_um_mean_dy_dx"] = dd.mean(0).tolist()
        out["overlap"]["centroid_offset_um_std"] = dd.std(0).tolist()
    # contrast domain vs matrix (domains only, excluding tall particles), trace and retrace separately
    dom_lab = np.isin(lab, [o["label"] for o in dom])
    core = ndi.binary_erosion(dom_lab, iterations=2)
    matrix = bg & ~ndi.binary_dilation(topo_mask | soft, iterations=4)
    contrast = {}
    for nm_, (a_t, a_r) in {"stiffness": (st_t, st_r), "adhesion": (ad_t, ad_r)}.items():
        vals = []
        for arr in (a_t, a_r):
            vals.append(float(np.nanmedian(arr[core]) / np.nanmedian(arr[matrix])))
        per_dom = []
        for o in dom:
            m_ = ndi.binary_erosion(lab == o["label"], iterations=1)
            if m_.sum() < 3:
                continue
            per_dom.append(np.nanmedian(0.5 * (a_t + a_r)[m_]) / np.nanmedian(0.5 * (a_t + a_r)[matrix]))
        per_dom = np.array(per_dom)
        rng = np.random.default_rng(0)
        boots = [np.median(rng.choice(per_dom, per_dom.size)) for _ in range(500)]
        contrast[nm_] = {"ratio_domain_core_over_matrix_trace": vals[0], "ratio_retrace": vals[1],
                         "u_trace_retrace": abs(vals[0] - vals[1]) / 2,
                         "per_domain_ratio_median": float(np.median(per_dom)), "per_domain_ratio_p10_p90": np.percentile(per_dom, [10, 90]).tolist(),
                         "bootstrap95_median_ratio": np.percentile(boots, [2.5, 97.5]).tolist(), "n_domains": int(per_dom.size),
                         "matrix_median": float(np.nanmedian(0.5 * (a_t + a_r)[matrix])),
                         "domain_core_median": float(np.nanmedian(0.5 * (a_t + a_r)[core])),
                         "trace_retrace_rms_rel_matrix": float(np.nanstd((a_t - a_r)[matrix]) / np.nanmedian(0.5 * (a_t + a_r)[matrix]))}
    out["contrast"] = contrast
    out["domain_height_fire_nm"] = summarize_props(dom, ("height_max_nm", "height_mean_nm"))
    # contact-mode height of the same domains (registered)
    if "poly_reg" in cache:
        dy, dxr, lf, lcs = cache["poly_reg"]
        bgc = afm.local_background(lcs, px, 3.0)
        hc = lcs - bgc
        hf = lf - afm.local_background(lf, px, 3.0)
        dc, df = [], []
        for o in dom:
            m_ = ndi.binary_erosion(lab == o["label"], iterations=1)
            if m_.sum() < 3 or not np.isfinite(hc[m_]).all():
                continue
            dc.append(np.nanmedian(hc[m_]))
            df.append(np.nanmedian(hf[m_]))
        dc, df = np.array(dc) * NM, np.array(df) * NM
        out["domain_height_contact_vs_fire"] = {"n": int(dc.size), "fire_median_nm": float(np.median(df)), "contact_median_nm": float(np.median(dc)),
                                                "fire_minus_contact_median_nm": float(np.median(df - dc)),
                                                "fire_minus_contact_p10_p90_nm": np.percentile(df - dc, [10, 90]).tolist(),
                                                "note": "heights relative to a 3 um rolling background, domain cores; contact mode at "
                                                        "~14.5 nm deflection setpoint vs FIRE (different load), same probe model"}
        # similarity transform from matched domain centroids (contact objects found the same way on |h|)
        labc, objc = afm.segment_blobs(np.abs(hc), px, thr, **blob_kw)
        pc_ = np.array([[o["cy"], o["cx"]] for o in objc])
        pairs2 = afm.match_points(pa, pc_, 0.5 / px)
        if len(pairs2) >= 5:
            sim = afm.fit_similarity(pa[pairs2[:, 0]], pc_[pairs2[:, 1]])
            sim["rms_resid_um"] = sim["rms_resid"] * px
            out["fire_to_contact_similarity_on_registered_grid"] = sim
    np.save(OUT / "seg_polymer_fine_labels.npy", np.stack([lab, labs]).astype(np.int32))
    fig, axs = plt.subplots(1, 4, figsize=(26, 6.2))
    imshow(axs[0], lv, "FIRE topography (line-leveled)", px=px, pct=(1, 99))
    ext = (0, lv.shape[1] * px, lv.shape[0] * px, 0)
    axs[0].contour(lab > 0, levels=[0.5], colors="y", linewidths=0.6, extent=ext, origin="upper")
    im = axs[1].imshow(ls, cmap="gray", extent=ext, vmin=np.percentile(ls, 1), vmax=np.percentile(ls, 99))
    axs[1].contour(soft, levels=[0.5], colors="c", linewidths=0.6, extent=ext, origin="upper")
    axs[1].set_title("log10 FIRE stiffness (uncalibrated), soft regions cyan", fontsize=9)
    plt.colorbar(im, ax=axs[1], fraction=0.046)
    im = axs[2].imshow(adm, cmap="gray", extent=ext, vmin=np.nanpercentile(adm, 1), vmax=np.nanpercentile(adm, 99))
    axs[2].contour(lab > 0, levels=[0.5], colors="y", linewidths=0.6, extent=ext, origin="upper")
    axs[2].set_title("FIRE adhesion (nN, uncalibrated), topography objects yellow", fontsize=9)
    plt.colorbar(im, ax=axs[2], fraction=0.046)
    dd_ = np.array([o["eq_diam_um"] for o in dom])
    hh_ = np.array([o["height_max_nm"] for o in dom])
    ss_ = np.array([o["log10_stiffness"] for o in dom])
    sc = axs[3].scatter(dd_, hh_, c=ss_, cmap="viridis", s=14)
    plt.colorbar(sc, ax=axs[3], fraction=0.046, label="median log10 stiffness")
    axs[3].set_xlabel("equivalent diameter (um)")
    axs[3].set_ylabel("max height above background (nm)")
    axs[3].set_title(f"{len(dom)} protruding domains (<= 60 nm), {len(tall)} tall particles excluded", fontsize=9)
    fig.tight_layout()
    savefig(fig, "seg_polymer_fine.png")
    return out


def seg_polymer_broad(ds, S, cache):
    p = load_sample("polymer")
    d = ds["polymer_broad"]
    px = d["px"]
    res = cache["polymer_broad"]
    dx = res["dx_px"]
    mm = res["maps"]["mean"]
    mm = np.where(np.isfinite(mm), mm, np.nanmedian(mm))
    lv, bg = afm.level(mm, "plane_masked")
    st = np.sqrt(afm.shift_image(p["broad/fire_stiffness_trace"].data.astype(float), 0, dx / 2).clip(1)
                 * afm.shift_image(p["broad/fire_stiffness_retrace"].data.astype(float), 0, -dx / 2).clip(1))
    ad = 0.5 * (afm.shift_image(p["broad/fire_adhesion_trace"].data.astype(float), 0, dx / 2)
                + afm.shift_image(p["broad/fire_adhesion_retrace"].data.astype(float), 0, -dx / 2))
    out = {}
    # raised region: GMM on height -> threshold midway, keep largest component, fill holes
    g = afm.gmm_levels(lv[np.isfinite(lv)] * NM, max_k=2)
    m1, m2 = g["by_k"][2]["means"]
    thr = 0.5 * (m1 + m2) / NM
    sm = ndi.gaussian_filter(np.nan_to_num(lv, nan=np.nanmedian(lv)), 2)
    from skimage.measure import label, find_contours
    lab = label(sm > thr)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    reg = ndi.binary_fill_holes(lab == np.argmax(sizes))
    out["raised_region"] = {"area_fraction": float(reg.mean()), "gmm_means_nm": [m1, m2], "threshold_nm": thr * NM}
    # step height: median inside (eroded) minus median outside (eroded), with uncertainty
    inside = ndi.binary_erosion(reg, iterations=10)
    outside = ndi.binary_erosion(~reg, iterations=10)
    ta, ra = res["maps"]["trace"], res["maps"]["retrace"]
    steps = []
    for z in (ta, ra):
        z = np.where(np.isfinite(z), z, np.nanmedian(z))
        zl = afm.level_poly(z, 1, outside)
        steps.append(float(np.median(zl[inside]) - np.median(zl[outside])) * NM)
    zl = afm.level_poly(mm, 1, outside)
    out["step_height_nm"] = {"value": float(np.median(zl[inside]) - np.median(zl[outside])) * NM,
                             "u_trace_retrace": abs(steps[0] - steps[1]) / 2,
                             "inside_iqr_nm": (np.percentile(zl[inside], [25, 75]) * NM).tolist(),
                             "leveling": "plane fitted to the low (outside) region only"}
    # boundary length and wall slope
    cs = find_contours(reg.astype(float), 0.5)
    L = sum(np.sum(np.hypot(*np.diff(c, axis=0).T)) for c in cs) * px
    edge = ndi.binary_dilation(reg, iterations=3) & ~ndi.binary_erosion(reg, iterations=3)
    out["boundary"] = {"length_um": float(L), "slope_p50_deg_at_edge": float(np.nanmedian(res["maps"]["slope_deg"][edge])),
                       "slope_p95_deg_at_edge": float(np.nanpercentile(res["maps"]["slope_deg"][edge], 95))}
    # mechanical contrast of the raised region
    for nm_, arr in (("stiffness", st), ("adhesion", ad)):
        out[f"{nm_}_inside_over_outside"] = afm.bootstrap_ratio(arr[inside][::7], arr[outside][::7])
        out[f"{nm_}_inside_median"] = float(np.nanmedian(arr[inside]))
        out[f"{nm_}_outside_median"] = float(np.nanmedian(arr[outside]))
    # agreement of the boundary in topography with a stiffness-based boundary
    from skimage.filters import threshold_otsu
    lst = ndi.gaussian_filter(np.log10(np.nan_to_num(st, nan=np.nanmedian(st))), 4)
    adg = ndi.gaussian_filter(np.nan_to_num(ad, nan=np.nanmedian(ad)), 4)
    a_reg = adg < threshold_otsu(adg)
    lab2 = label(a_reg)
    s2 = np.bincount(lab2.ravel())
    s2[0] = 0
    a_reg = ndi.binary_fill_holes(lab2 == np.argmax(s2))
    out["adhesion_region_vs_topography_region"] = {"dice": float(2 * (a_reg & reg).sum() / (a_reg.sum() + reg.sum())),
                                                   "adhesion_region_area_fraction": float(a_reg.mean())}
    # stiffness periodic artifact: 2-D FFT peak of the outside region
    z = np.where(outside, lst - np.nanmedian(lst[outside]), 0)
    F = np.abs(np.fft.fftshift(np.fft.fft2(z)))
    cy, cx = np.array(F.shape) // 2
    F[cy - 3:cy + 4, cx - 3:cx + 4] = 0
    iy, ix = np.unravel_index(np.argmax(F), F.shape)
    ky, kx = (iy - cy) / (F.shape[0] * px), (ix - cx) / (F.shape[1] * px)
    out["stiffness_banding_fft_peak"] = {"period_um": float(1 / np.hypot(kx, ky)), "angle_deg_from_x": float(np.degrees(np.arctan2(ky, kx))),
                                         "period_lines": float(1 / np.hypot(kx, ky) / px)}
    out["stiffness_banding_test"] = banding_test(
        afm.shift_image(p["broad/fire_stiffness_trace"].data.astype(float), 0, dx / 2),
        afm.shift_image(p["broad/fire_stiffness_retrace"].data.astype(float), 0, -dx / 2), mm, px, 3.0, 8.0)
    np.save(OUT / "seg_polymer_broad_raised_region.npy", reg.astype(np.uint8))
    fig, axs = plt.subplots(1, 3, figsize=(20, 6.3))
    ext = (0, lv.shape[1] * px, lv.shape[0] * px, 0)
    imshow(axs[0], lv, f"broad: FIRE topography, step {out['step_height_nm']['value']:.0f} nm", px=px, pct=(1, 99.5))
    axs[0].contour(reg, levels=[0.5], colors="r", linewidths=0.8, extent=ext, origin="upper")
    im = axs[1].imshow(np.log10(np.clip(st, 1e3, None)), cmap="gray", extent=ext, vmin=4.3, vmax=5.0)
    axs[1].contour(reg, levels=[0.5], colors="r", linewidths=0.8, extent=ext, origin="upper")
    axs[1].set_title("log10 stiffness (uncalibrated)", fontsize=9)
    plt.colorbar(im, ax=axs[1], fraction=0.046)
    im = axs[2].imshow(ad, cmap="gray", extent=ext, vmin=np.nanpercentile(ad, 1), vmax=np.nanpercentile(ad, 99))
    axs[2].contour(reg, levels=[0.5], colors="r", linewidths=0.8, extent=ext, origin="upper")
    axs[2].contour(a_reg, levels=[0.5], colors="c", linewidths=0.8, extent=ext, origin="upper")
    axs[2].set_title("adhesion (nN, uncalibrated); red: topography region, cyan: adhesion region", fontsize=9)
    plt.colorbar(im, ax=axs[2], fraction=0.046)
    fig.tight_layout()
    savefig(fig, "seg_polymer_broad.png")
    return out


def seg_wire(ds, S, cache):
    w = load_sample("wire")
    d = ds["wire_20um"]
    px = d["px"]
    res = cache["wire_20um"]
    dx = res["dx_px"]
    mm = res["maps"]["mean"]
    mm = np.where(np.isfinite(mm), mm, np.nanmedian(mm))
    lv, bg = afm.level(mm, "plane_masked")
    out = {}
    # phase: exported retrace; unwrap the few pixels that wrapped past -pi
    ph_r = w["20um/afm_phase_retrace"].data.astype(float)
    ph_t, _ = afm.native_channel("wire", "20um", "phase", "trace", "Processed")
    wrapped = ph_r > 0
    out["phase"] = {"wrapped_px_retrace": int(wrapped.sum()), "range_rad": [float(ph_r.min()), float(ph_r.max())]}
    def unwrap(p):
        return np.where(p > 0, p - 2 * np.pi, p)
    phr = afm.shift_image(unwrap(ph_r), 0, -dx / 2)
    pht = afm.shift_image(unwrap(ph_t), 0, dx / 2)
    ph = 0.5 * (pht + phr)
    out["phase"]["unwrapped_range_rad"] = [float(np.nanmin(ph)), float(np.nanmax(ph))]
    out["phase"]["trace_retrace_rms_rad"] = float(np.nanstd(pht - phr))
    # height classes: two-component GMM on smoothed height
    sm = ndi.gaussian_filter(lv, 0.15 / px)
    g = afm.gmm_levels(sm[np.isfinite(sm)] * NM, max_k=3)
    m1, m2 = g["by_k"][2]["means"]
    thr = 0.5 * (m1 + m2) / NM
    high = sm > thr
    from skimage.morphology import remove_small_objects, remove_small_holes
    high = remove_small_holes(remove_small_objects(high, max_size=49), max_size=49)
    low = ~high
    hi_c, lo_c = ndi.binary_erosion(high, iterations=4), ndi.binary_erosion(low, iterations=4)
    steps = []
    for z in (res["maps"]["trace"], res["maps"]["retrace"]):
        z = np.where(np.isfinite(z), z, np.nanmedian(z))
        steps.append(float(np.median(z[hi_c]) - np.median(z[lo_c])) * NM)
    out["height_classes"] = {"gmm": g, "threshold_nm": thr * NM, "high_area_fraction": float(high.mean()),
                             "relief_high_minus_low_nm": float(np.median(mm[hi_c]) - np.median(mm[lo_c])) * NM,
                             "u_trace_retrace_nm": abs(steps[0] - steps[1]) / 2,
                             "low_region_Sq_nm_local1um": float(np.nanmedian(afm.local_roughness(lv, px, 1.0)[lo_c])) * NM,
                             "high_region_Sq_nm_local1um": float(np.nanmedian(afm.local_roughness(lv, px, 1.0)[hi_c])) * NM}
    # phase per class
    out["phase"]["median_high_rad"] = float(np.nanmedian(ph[hi_c]))
    out["phase"]["median_low_rad"] = float(np.nanmedian(ph[lo_c]))
    out["phase"]["iqr_high_rad"] = np.nanpercentile(ph[hi_c], [25, 75]).tolist()
    out["phase"]["iqr_low_rad"] = np.nanpercentile(ph[lo_c], [25, 75]).tolist()
    gx, gy = afm.slope_maps(lv, px)
    ok = np.isfinite(ph)
    out["phase"]["corr_with_dzdx"] = float(np.corrcoef(ph[ok], gx[ok])[0, 1])
    out["phase"]["corr_with_slope_mag"] = float(np.corrcoef(ph[ok], np.hypot(gx, gy)[ok])[0, 1])
    out["phase"]["corr_with_height"] = float(np.corrcoef(ph[ok], lv[ok])[0, 1])
    # phase on flat pixels only (slope < 5 deg): class contrast without slope crosstalk
    flat = res["maps"]["slope_deg"] < 5
    out["phase"]["flat_median_high_rad"] = float(np.nanmedian(ph[hi_c & flat]))
    out["phase"]["flat_median_low_rad"] = float(np.nanmedian(ph[lo_c & flat]))
    out["phase"]["flat_n_high_low"] = [int((hi_c & flat).sum()), int((lo_c & flat).sum())]
    colmed = np.array([np.nanmedian(ph[:, j][(hi_c & flat)[:, j]]) if (hi_c & flat)[:, j].sum() > 20 else np.nan for j in range(ph.shape[1])])
    n25 = int(2.5 / px)
    out["phase"]["high_flat_median_first_2p5um_cols_rad"] = float(np.nanmedian(colmed[:n25]))
    out["phase"]["high_flat_median_other_cols_rad"] = float(np.nanmedian(colmed[n25:]))
    for nm_, arr in (("trace", pht), ("retrace", phr)):
        out["phase"][f"{nm_}_high_flat_first_minus_rest_rad"] = float(np.nanmedian(arr[:, :n25][(hi_c & flat)[:, :n25]]) - np.nanmedian(arr[:, n25:][(hi_c & flat)[:, n25:]]))
    # filament-scale pattern: high-region blobs (grains) and PSD/ACF scale
    from skimage.measure import label, regionprops
    from skimage.segmentation import watershed
    from skimage.feature import peak_local_max
    dist = ndi.distance_transform_edt(high)
    sm2 = ndi.gaussian_filter(lv, 0.3 / px)
    pk = peak_local_max(sm2, min_distance=int(0.8 / px), labels=label(high))
    markers = np.zeros(lv.shape, int)
    markers[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    ws = watershed(-sm2, markers, mask=high)
    sizes = [r_.equivalent_diameter_area * px for r_ in regionprops(ws) if r_.area > 30]
    out["high_region_grains"] = {"n": len(sizes), "eq_diam_um": summarize_props([{"d": s} for s in sizes], ("d",)).get("d")}
    out["acf_1e_length_um"] = afm.acf_length_fast(lv, px)
    np.save(OUT / "seg_wire_high_region.npy", high.astype(np.uint8))
    fig, axs = plt.subplots(1, 4, figsize=(26, 6.2))
    ext = (0, lv.shape[1] * px, lv.shape[0] * px, 0)
    imshow(axs[0], lv, "wire 20 um: topography mean (masked plane)", px=px)
    axs[0].contour(high, levels=[0.5], colors="y", linewidths=0.5, extent=ext, origin="upper")
    im = axs[1].imshow(ph, cmap="twilight_shifted", extent=ext, vmin=np.nanpercentile(ph, 1), vmax=np.nanpercentile(ph, 99))
    axs[1].set_title("tapping phase (rad), unwrapped, trace/retrace mean", fontsize=9)
    plt.colorbar(im, ax=axs[1], fraction=0.046)
    axs[2].imshow(ws > 0, cmap="gray", extent=ext)
    axs[2].contour(ws, levels=np.arange(0.5, ws.max() + 1), colors="r", linewidths=0.3, extent=ext, origin="upper")
    axs[2].set_title(f"high-region grains (watershed): {len(sizes)}", fontsize=9)
    axs[3].hist(ph[hi_c & flat], bins=150, alpha=0.6, density=True, label="high class, slope<5 deg")
    axs[3].hist(ph[lo_c & flat], bins=150, alpha=0.6, density=True, label="low class, slope<5 deg")
    axs[3].set_xlabel("phase (rad)")
    axs[3].legend(fontsize=8)
    axs[3].set_title("phase by height class (flat pixels)", fontsize=9)
    fig.tight_layout()
    savefig(fig, "seg_wire.png")
    return out


def sec_seg(ds, S, cache):
    S["segmentation"] = {"brass": seg_brass(ds, S, cache), "polymer_fine": seg_polymer_fine(ds, S, cache),
                         "polymer_broad": seg_polymer_broad(ds, S, cache), "wire_20um": seg_wire(ds, S, cache)}


# ------------------------------------------------------------------------------------------
# 7. Ground truth product
# ------------------------------------------------------------------------------------------


def sec_gt(ds, S, cache):
    out = {}
    fig, axs = plt.subplots(4, 3, figsize=(16, 20))
    for i, (smp, fld) in enumerate([("brass", "main"), ("polymer", "fine"), ("polymer", "broad"), ("wire", "20um")]):
        t0 = time.time()
        gt = afm.ground_truth(smp, fld)
        np.save(OUT / f"gt_{smp}_{fld}_height_um.npy", gt.height.astype(np.float32))
        np.save(OUT / f"gt_{smp}_{fld}_uncertainty_um.npy", gt.uncertainty.astype(np.float32))
        np.save(OUT / f"gt_{smp}_{fld}_reasons.npy", gt.reasons)
        info = {k: v for k, v in gt.info.items() if k != "tip"}
        info["tip_wall_angle_deg_first_px"] = gt.info["tip"]["wall_angle_deg_first_px"]
        info["uncertainty_median_nm"] = float(np.nanmedian(gt.uncertainty)) * NM
        info["uncertainty_p95_nm"] = float(np.nanpercentile(gt.uncertainty, 95)) * NM
        info["source"] = gt.source
        info["shape"] = list(gt.height.shape)
        info["seconds"] = time.time() - t0
        out[f"{smp}/{fld}"] = info
        px = abs(gt.pixel_um[0])
        imshow(axs[i, 0], gt.height, f"ground_truth('{smp}', '{fld}') height", px=px)
        imshow(axs[i, 1], gt.uncertainty, "1-sigma uncertainty", cmap="magma", pct=(1, 99), px=px)
        ext = (0, gt.height.shape[1] * px, gt.height.shape[0] * px, 0)
        rgb = np.ones(gt.height.shape + (3,))
        colors = {"edge": (0.5, 0.5, 0.5), "disagree": (1, 0, 0), "steep": (1, 0.6, 0), "tip_limited": (0.6, 0, 0.8),
                  "line_artifact": (0, 0.6, 1), "parachute_zone": (0, 0.7, 0), "lost_contact": (0.55, 0.27, 0.07)}
        for k, b in gt.reason_bits.items():
            rgb[(gt.reasons & b) > 0] = colors[k]
        axs[i, 2].imshow(rgb, extent=ext, interpolation="nearest")
        axs[i, 2].set_title(f"invalid reasons (valid {gt.info['valid_fraction'] * 100:.0f} %)", fontsize=9)
        from matplotlib.patches import Patch
        axs[i, 2].legend(handles=[Patch(color=c, label=k) for k, c in colors.items()], fontsize=6, loc="lower right")
        print(f"  gt {smp}/{fld}: {time.time() - t0:.1f}s valid {gt.info['valid_fraction']:.3f}")
    fig.tight_layout()
    savefig(fig, "ground_truth.png")
    S["ground_truth"] = out


def finish_tip_fig(cache):
    pass


SECTIONS = ["provenance", "tr", "repeat", "leveling", "tip", "rough", "seg", "gt"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    todo = a.only or SECTIONS
    S = json.loads(SUMMARY.read_text()) if (SUMMARY.exists() and a.only) else {}
    t0 = time.time()
    ds = datasets()
    S["datasets"] = {k: {kk: v[kk] for kk in ("sample", "field", "px", "extent", "native", "source")} for k, v in ds.items()}
    cache = {}
    need_tr = set(todo) - {"provenance", "gt"}
    if "tr" in todo or need_tr:
        sec_tr(ds, S, cache) if "tr" in todo else sec_tr(ds, {}, cache)
    for name, fn in [("provenance", sec_provenance), ("repeat", sec_repeat), ("leveling", sec_leveling), ("tip", sec_tip),
                     ("rough", sec_rough), ("seg", sec_seg), ("gt", sec_gt)]:
        if name in todo:
            t1 = time.time()
            if name == "provenance":
                fn(ds, S)
            else:
                if name in ("seg",) and "poly_reg" not in cache:
                    sec_repeat(ds, {}, cache) if "repeat" not in todo else None
                if name in ("tip", "seg", "rough") and "brass_main_lv" not in cache:
                    sec_leveling(ds, {} if "leveling" not in todo else S, cache)
                fn(ds, S, cache)
            print(f"section {name}: {time.time() - t1:.1f}s")
    S["generated_by"] = "scripts/run_afm.py"
    SUMMARY.write_text(json.dumps(jsonable(S), indent=1))
    print(f"done in {time.time() - t0:.1f}s -> {SUMMARY}")


if __name__ == "__main__":
    sys.exit(main())
