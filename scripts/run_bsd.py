"""Regenerate every BSD figure and outputs/bsd/summary.json (Tasks 1-2, electron channels only).

    .venv/bin/python -I scripts/run_bsd.py

Fields: brass/main, polymer/fine, polymer/broad. No AFM is read here: the AFM comparison is a
later stage (fimi.bsd.fit_gain on a registered AFM map). All numbers quoted in
docs/findings/bsd.md come from summary.json written by this script.
"""
from __future__ import annotations

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from fimi import bsd  # noqa: E402
from fimi.io import ROOT  # noqa: E402

OUT = ROOT / "outputs" / "bsd"
FIELDS = [("brass", "main"), ("polymer", "fine"), ("polymer", "broad")]
COLORS = {"brass/main": "#257de0", "polymer/fine": "#f47230", "polymer/broad": "#00b894"}  # fixed order
BANDS_UM = [1e9, 8, 4, 2, 1, 0.5, 0.25, 0.12, 0.0]
# geometry-evidence crops (rows, cols): brass inclusion; strongest isolated slope features in the polymer
CROP = {"brass/main": (80, 420, 230, 570), "polymer/fine": (700, 800, 644, 744), "polymer/broad": (53, 253, 33, 233)}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.grid": False, "figure.dpi": 100})


def r3(x, n=4):
    if isinstance(x, dict):
        return {k: r3(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r3(v, n) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(np.round(x, n)) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def sym(a, p=99.5):
    v = np.nanpercentile(np.abs(a), p)
    return -v, v


def imshow(ax, a, title, cmap="viridis", vlim=None, cbar=True, label=None):
    if vlim is None:
        vlim = np.nanpercentile(a, [0.5, 99.5])
    im = ax.imshow(a, cmap=cmap, vmin=vlim[0], vmax=vlim[1], interpolation="nearest")
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    if cbar:
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        if label:
            cb.set_label(label)
    return im


def lowpass_corr(frac, mask, sigma=10.0):
    lp = np.stack([ndi.gaussian_filter(f, sigma) for f in frac])
    return np.corrcoef(lp[:, mask]).tolist(), np.corrcoef(frac[:, mask]).tolist()


def regress(y, X):
    X = np.column_stack([np.ones(len(y))] + list(X))
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ c
    return c, float(1 - res.var() / y.var())


def pick_crop(r, size):
    """Center on the strongest slope-dominated (not composition-dominated) feature."""
    md = r.model.modes
    e = ndi.gaussian_filter(md["dipole_a"] ** 2 + md["dipole_b"] ** 2 - 2 * (md["common"] - np.median(md["common"])) ** 2, 6)
    e[: size // 2 + 10] = 0; e[-size // 2 - 10:] = 0; e[:, : size // 2 + 10] = 0; e[:, -size // 2 - 10:] = 0
    e[~r.valid] = 0
    y, x = np.unravel_index(np.argmax(e), e.shape)
    return y - size // 2, y + size // 2, x - size // 2, x + size // 2


def gaussian_rolloff(tf, frac_nyq=0.25):
    """Fit |T(f)| = T0 exp(-2 pi^2 s^2 f^2) on the high-frequency, coherent part; s in um."""
    f, T, coh = tf["f_per_um"], tf["T_abs"], tf["coherence"]
    fnyq = f.max()
    mid = (f > 0.05 * fnyq) & (f < 0.15 * fnyq) & (coh > 0.95)
    T0 = float(np.nanmedian(T[mid]))
    hi = (f > frac_nyq * fnyq) & (coh > 0.8) & np.isfinite(T) & (T < T0)
    y = np.log(T[hi] / T0)
    x = -2 * np.pi ** 2 * f[hi] ** 2
    s2 = float(np.sum(x * y) / np.sum(x * x)) if hi.any() else float("nan")
    return T0, float(np.sqrt(s2)) if s2 > 0 else float("nan")


# ----------------------------------------------------------------------------- per field

def analyze(sname, fld):
    key = f"{sname}/{fld}"
    tag = f"{sname}_{fld}"
    t0 = time.time()
    fd = bsd.load_field(sname, fld)
    dx, dy = fd.pixel_size_um
    r = bsd.reconstruct(sname, fld, fd=fd)                       # data-driven geometry
    rv = bsd.reconstruct(sname, fld, fd=fd, geometry="vendor")   # vendor azimuth table
    rl = bsd.reconstruct(sname, fld, fd=fd, leak_correction=True)  # contrast-proportional leak removed
    qm = r.model
    bad = qm.bad
    gmask = r.info["geometry_mask"]
    S = {"field": key, "beam_kV": fd.beam_kv, "working_distance_mm": fd.working_distance_mm,
         "pixel_size_um": [dx, dy], "shape": list(bad.shape), "nan_fraction": float(bad.mean())}

    # --- signal model -----------------------------------------------------------------------
    q = fd.quadrants
    # raw-value range, quantization step, and the spike (frame-start transient) pixels
    fin = q[np.isfinite(q)]
    steps = np.diff(np.unique(fin[: 2_000_000]))
    spike = (r.flags & bsd.FLAG_SPIKE) > 0
    ys, xs_ = np.nonzero(spike)
    S["raw_values"] = {"min": float(fin.min()), "max": float(fin.max()),
                       "max_outside_spike_pixels": float(np.nanmax(q[:, ~spike])),
                       "smallest_value_step": float(steps[steps > 0].min()) if steps.size else None,
                       "spike_pixels_row_col_meanvalue": [[int(y), int(x), float(np.nanmean(q[:, y, x]))] for y, x in zip(ys[:20], xs_[:20])],
                       "first_valid_row": int(np.nonzero(np.isfinite(q).all(0).any(1))[0][0])}
    rowc = np.nanmedian(qm.contrast, 1)
    fv = S["raw_values"]["first_valid_row"]
    S["raw_values"]["row_median_contrast_first_40_valid_rows"] = [round(float(v), 4) for v in rowc[fv:fv + 40]]
    noise = {n: bsd.noise_sigma(q[k]) for k, n in enumerate(bsd.QUADRANTS)}
    S["quadrants"] = {n: {"median": float(qm.medians[k]), "noise_vertical": noise[n]["vertical"],
                          "noise_horizontal": noise[n]["horizontal"],
                          "snr_median_over_noise": float(qm.medians[k] / noise[n]["vertical"]),
                          "max": float(np.nanmax(q[k])), "min": float(np.nanmin(q[k]))}
                      for k, n in enumerate(bsd.QUADRANTS)}
    S["median_imbalance_rel"] = float((qm.medians.max() - qm.medians.min()) / qm.medians.mean())
    S["median_imbalance_rel_offset_corrected"] = float((qm.medians.max() - qm.medians.min()) / (qm.medians.mean() - qm.offset))
    S["mode_noise"] = qm.noise["mode"]
    # vendor composition channel vs quadrants
    comp = fd.vendor_comp
    m = ~bad & np.isfinite(comp)
    X = np.c_[q[:, m].T, np.ones(m.sum())]
    c, *_ = np.linalg.lstsq(X, comp[m], rcond=None)
    res = comp[m] - X @ c
    S["vendor_composition_fit"] = {"coef_nw_ne_sw_se_const": c.tolist(), "rms_residual": float(res.std()),
                                   "R2": float(1 - res.var() / comp[m].var()),
                                   "max_abs_diff_from_quadrant_mean": float(np.abs(comp[m] - q[:, m].mean(0)).max()),
                                   "composition_std": float(comp[m].std())}
    # gains / offsets from flat regions
    sd = ndi.gaussian_filter(qm.modes["dipole_a"], 2) ** 2 + ndi.gaussian_filter(qm.modes["dipole_b"], 2) ** 2
    flat = r.valid & (sd < np.percentile(sd[r.valid], 50))
    S["gain_offset_flat_regression"] = bsd.gain_offset_regression(q, flat)
    S["photon_transfer_offset"] = bsd.photon_transfer_offset(q, r.valid)
    # residual correlations (which quadrants are opposite)
    lpc, rawc = lowpass_corr(qm.frac, gmask)
    S["residual_corr_lowpass10px"] = lpc
    S["residual_corr_raw"] = rawc

    # --- geometry ----------------------------------------------------------------------------
    gram4 = r.info["curl_gram"]
    G = r.geometry
    S["geometry_data"] = G.as_dict()
    labels = bsd.geometry_from_azimuths(bsd.LABEL_AZIMUTH_DEG, "labels")
    vendor = bsd.geometry_from_azimuths(bsd.VENDOR_AZIMUTH_DEG, "vendor")
    S["curl_fraction_sigma4"] = {"data_fit": G.curl_fraction, "vendor_table": bsd.curl_fraction(vendor.M, gram=gram4),
                                 "literal_labels": bsd.curl_fraction(labels.M, gram=gram4)}
    rob = {}
    ny, nx = bad.shape
    blocks = {"TL": (0, ny // 2, 0, nx // 2), "TR": (0, ny // 2, nx // 2, nx),
              "BL": (ny // 2, ny, 0, nx // 2), "BR": (ny // 2, ny, nx // 2, nx)}
    by_sigma = {}
    for sg in (2.0, 4.0, 8.0):
        der = bsd._derivs(qm.frac, sg)
        gr_all = bsd.curl_gram(qm.frac, gmask, sg, der)
        ga = bsd.estimate_geometry(qm.frac, gmask, sg, gram=gr_all)
        entry = {"all": {"rotation_deg": ga.rotation_deg, "curl_fraction": ga.curl_fraction,
                         "axis_angle_deg": ga.axis_angle_deg, "pairing_curl_fraction": ga.pairing_curl_fraction,
                         "vendor_table_curl_fraction": bsd.curl_fraction(vendor.M, gram=gr_all),
                         "labels_curl_fraction": bsd.curl_fraction(labels.M, gram=gr_all)}}
        for bname, (r0, r1, c0, c1) in blocks.items():
            bm = np.zeros_like(gmask); bm[r0:r1, c0:c1] = True
            gb = bsd.estimate_geometry(qm.frac, gmask & bm, sg, gram=bsd.curl_gram(qm.frac, gmask & bm, sg, der))
            entry[bname] = {"rotation_deg": gb.rotation_deg, "curl_fraction": gb.curl_fraction}
        rots = [entry[b]["rotation_deg"] for b in blocks]
        entry["block_rotation_mean"] = float(np.mean(rots)); entry["block_rotation_std"] = float(np.std(rots, ddof=1))
        by_sigma[str(sg)] = entry
        del der
    rob["by_sigma"] = by_sigma
    for off in (0.0, bsd.VENDOR_SIGNAL_OFFSET):
        qmo = bsd.quadrant_model(q, off)
        go = bsd.estimate_geometry(qmo.frac, gmask, 4.0)
        rob[f"offset_{off}"] = {"rotation_deg": go.rotation_deg, "curl_fraction": go.curl_fraction}
        del qmo
    S["geometry_robustness"] = rob
    scan = bsd.rotation_scan(G, gram4, angles=np.arange(0, 360, 1.0))

    # --- leakage ----------------------------------------------------------------------------
    v = r.valid & gmask
    cs = ndi.gaussian_filter(qm.modes["common"], 2); cs = cs - np.median(cs[v])
    da = ndi.gaussian_filter(qm.modes["dipole_a"], 2); db = ndi.gaussian_filter(qm.modes["dipole_b"], 2)
    da0, db0 = da - np.median(da[v]), db - np.median(db[v])
    s2 = da0 ** 2 + db0 ** 2
    c_t, R2_t = regress(cs[v], [s2[v], np.sqrt(s2[v])])
    leak = {"topography_into_sum": {"model": "common ~ a + b*slope2 + c*|slope| (2px smoothed modes)", "coef": c_t.tolist(),
                                    "R2": R2_t, "corr_common_vs_absslope": float(np.corrcoef(cs[v], np.sqrt(s2[v]))[0, 1])}}
    for off in (bsd.VENDOR_SIGNAL_OFFSET, 0.0):
        qmo = qm if off == qm.offset else bsd.quadrant_model(q, off)
        cso = ndi.gaussian_filter(qmo.modes["common"], 2); cso -= np.median(cso[v])
        out = {}
        for nm in ("dipole_a", "dipole_b"):
            d = ndi.gaussian_filter(qmo.modes[nm], 2); d = d - np.median(d[v])
            cc, R2 = regress(d[v], [cso[v]])
            out[nm] = {"gamma": float(cc[1]), "R2": R2}
        leak[f"composition_into_differences_offset_{off}"] = out
    S["leakage"] = leak

    # --- reconstruction, integrability, vendor comparison -----------------------------------
    pk = bsd.vendor_prior_gain(fd)
    S["vendor_prior_gain"] = pk
    S["reconstruction"] = {"cg": r.info["cg"], "height_ls_std_uncal_um": float(np.nanstd(r.height_ls)),
                           "height_fc_std_uncal_um": float(np.nanstd(r.height_fc)),
                           "slope_noise_per_px_uncal": r.info["slope_noise_per_px_per_gain"],
                           "height_noise_floor_uncal_um": r.info["height_noise_floor_per_gain"],
                           "slope_rms_uncal": float(np.sqrt(np.nanmean(r.slope_x[r.valid] ** 2 + r.slope_y[r.valid] ** 2))),
                           "mean_slope_before_flatfield_note": "flat-field normalization removes the field-mean slope"}
    S["curl_fraction_by_band"] = bsd.curl_fraction_bands(np.nan_to_num(r.slope_x), np.nan_to_num(r.slope_y), dx, BANDS_UM, r.valid)
    away = ~ndi.binary_dilation(~r.valid, iterations=10)
    S["fc_vs_poisson_by_band"] = bsd.band_compare(r.height_fc, r.height_ls, dx, BANDS_UM, away)
    S["fc_vs_poisson_by_band_note"] = "evaluated >10 px away from hard-invalid pixels"
    # contrast-proportional slope leak (composition / offset mismatch / charging)
    S["leak"] = {"estimate_offset_0.048": r.info["leak"],
                 "estimate_offset_0": bsd.estimate_leak(*bsd.slopes_from_quadrants(bsd.quadrant_model(q, 0.0), G), bsd.quadrant_model(q, 0.0).contrast, gmask)}
    S["leak"]["curl_fraction_by_band_after_correction"] = bsd.curl_fraction_bands(np.nan_to_num(rl.slope_x), np.nan_to_num(rl.slope_y), dx, BANDS_UM, rl.valid)
    S["leak"]["height_std_uncal_raw_vs_corrected"] = [float(np.nanstd(r.height_fc)), float(np.nanstd(rl.height_fc))]
    S["leak"]["corr_raw_vs_corrected_height"] = float(np.corrcoef(np.nan_to_num(r.height_fc).ravel(), np.nan_to_num(rl.height_fc).ravel())[0, 1])
    S["leak"]["bands_raw_vs_corrected"] = bsd.band_compare(r.height_fc, rl.height_fc, dx, BANDS_UM, ~bad)
    rng = np.random.default_rng(1)
    sn = r.info["slope_noise_per_px_per_gain"]
    hn = bsd.integrate_frankot_chellappa(rng.normal(0, sn, bad.shape), rng.normal(0, sn, bad.shape), dx, dy)
    snr = bsd.band_compare(r.height_fc, hn, dx, BANDS_UM)
    S["noise_snr_by_band"] = [{"lambda_um": b["lambda_um"], "signal_rms": b["rms_a"], "noise_rms": b["rms_b"],
                               "snr": b["rms_a"] / b["rms_b"]} for b in snr]
    vh = fd.vendor_height
    mv = ~bad & np.isfinite(vh)
    vstats = {"min": float(np.nanmin(vh)), "n_pixels_at_min": int((vh == np.nanmin(vh)).sum()),
              "n_pixels_below_1e-6": int((vh[mv] < 1e-6).sum()), "max": float(np.nanmax(vh)), "std": float(np.nanstd(vh)),
              "units_claimed": "um"}
    hv_fc = rv.height_fc
    hv_q = bsd.remove_poly(hv_fc, mv, 2); vh_q = bsd.remove_poly(np.where(mv, vh, 0), mv, 2)
    vstats["quadratic_background_var_fraction_vendor"] = float(1 - np.var(vh_q[mv]) / np.var(vh[mv]))
    vstats["quadratic_background_var_fraction_ours"] = float(1 - np.var(hv_q[mv]) / np.var(hv_fc[mv]))
    vstats["corr_full"] = {"data_geometry_fc": float(np.corrcoef(r.height_fc[mv], vh[mv])[0, 1]),
                           "data_geometry_poisson": float(np.corrcoef(r.height_ls[mv], vh[mv])[0, 1]),
                           "vendor_geometry_fc": float(np.corrcoef(hv_fc[mv], vh[mv])[0, 1]),
                           "vendor_geometry_fc_after_quadratic_removal": float(np.corrcoef(hv_q[mv], vh_q[mv])[0, 1])}
    vstats["bands_vendor_geometry_fc"] = bsd.band_compare(hv_fc, vh, dx, BANDS_UM, mv)
    vstats["bands_vendor_geometry_fc_quadratic_removed"] = bsd.band_compare(hv_q, vh_q, dx, BANDS_UM, mv)
    vstats["bands_data_geometry_fc"] = bsd.band_compare(r.height_fc, vh, dx, BANDS_UM, mv)
    vstats["bands_data_geometry_poisson"] = bsd.band_compare(r.height_ls, vh, dx, BANDS_UM, mv)
    tf = bsd.transfer_function(np.where(mv, hv_q, 0), np.where(mv, vh_q, 0), dx, 40)
    T0, s_roll = gaussian_rolloff(tf)
    vstats["transfer_mid_band_gain"] = T0
    vstats["transfer_gaussian_rolloff_sigma_um"] = s_roll
    vstats["transfer_gaussian_rolloff_sigma_px"] = s_roll / dx
    emu = bsd.emulate_vendor_height(fd)
    d_emu = bsd.remove_poly(np.where(mv, vh - emu, 0), mv, 2)
    vstats["emulation"] = {"corr_full": float(np.corrcoef(emu[mv], vh[mv])[0, 1]),
                           "corr_after_quadratic_removal": float(np.corrcoef(bsd.remove_poly(np.where(mv, emu, 0), mv, 2)[mv], vh_q[mv])[0, 1]),
                           "rms_diff_after_quadratic_removal_um": float(d_emu[mv].std()),
                           "rms_vendor_after_quadratic_removal_um": float(vh_q[mv].std()),
                           "fitted_gain_mid_bands_1_4um": float(np.median([b["gain_b_on_a"] for b in vstats["bands_vendor_geometry_fc_quadratic_removed"] if 1 <= b["lambda_um"][0] <= 4])),
                           "prior_gain_1_over_K": pk["gain_1_over_K"]}
    S["vendor_height"] = vstats

    # --- validity, line noise -----------------------------------------------------------------
    S["flags"] = bsd.flag_fractions(r.flags)
    S["thresholds"] = r.thresholds
    ln = bsd.line_noise(qm.contrast, bad)
    z = ln["z"]
    S["line_noise"] = {"ratio_all": ln["ratio"], "ratio_top_half": float(bsd._robust_sigma(z[: ny // 2])),
                       "ratio_bottom_half": float(bsd._robust_sigma(z[ny // 2:])),
                       "ratio_rows_0_600": float(bsd._robust_sigma(z[:600])), "ratio_rows_700_end": float(bsd._robust_sigma(z[700:])),
                       "first_valid_row_median_contrast": float(np.nanmedian(np.where(bad, np.nan, qm.contrast)[np.argmax((~bad).any(1))]))}

    # --- attribution --------------------------------------------------------------------------
    att = r.attribution
    E = att["energy"]
    above = (E["total"] > att["floor"]) & ~bad
    S["attribution"] = {"window_sigma_px": att["sigma"], "fraction_pixels_above_noise": float(above.mean()),
                        "energy_share_above_noise": {k: float(E[k][above].sum() / E["total"][above].sum())
                                                     for k in ("composition", "slope", "residual")},
                        "pixels_composition_dominant": float((att["fractions"]["composition"][above] > 0.5).mean()),
                        "pixels_slope_dominant": float((att["fractions"]["slope"][above] > 0.5).mean())}
    smag = np.hypot(np.nan_to_num(r.slope_x), np.nan_to_num(r.slope_y))
    feats = bsd.attribute_features(att, qm, smag, dx, min_area=20, flags=r.flags)
    fdf = pd.DataFrame(feats)
    fdf.to_csv(OUT / f"{tag}_features.csv", index=False, float_format="%.5g")
    if len(fdf):
        big = fdf[fdf.area_px >= 100]
        S["attribution"]["features"] = {"n": int(len(fdf)), "n_area_ge_100px": int(len(big)),
                                        "median_f_composition": float(fdf.f_composition.median()),
                                        "median_f_slope": float(fdf.f_slope.median()),
                                        "n_composition_dominant": int((fdf.f_composition > 0.5).sum()),
                                        "n_slope_dominant": int((fdf.f_slope > 0.5).sum()),
                                        "csv": str((OUT / f"{tag}_features.csv").relative_to(ROOT))}

    # ======================================================================= figures
    fig_geometry(r, fd, scan, S, key, tag)
    fig_slopes(r, key, tag)
    fig_heights(r, rv, fd, hv_q, vh_q, tf, vstats, S, key, tag, pk)
    fig_leak(r, rl, S, key, tag, pk)
    fig_validity(r, key, tag)
    fig_attribution(r, fdf, key, tag)
    S["runtime_s"] = time.time() - t0
    summary_curves = {"scan": scan, "bands_curl": S["curl_fraction_by_band"], "bands_vendor": vstats["bands_vendor_geometry_fc_quadratic_removed"],
                      "bands_vendor_raw": vstats["bands_vendor_geometry_fc"], "az": G.azimuth_deg, "tf": tf, "prior": pk["gain_1_over_K"],
                      "snr": S["noise_snr_by_band"]}
    return S, summary_curves


# ----------------------------------------------------------------------------- figures

def fig_geometry(r, fd, scan, S, key, tag):
    qm = r.model
    size = {"brass/main": 340, "polymer/fine": 90, "polymer/broad": 200}[key]
    r0, r1, c0, c1 = CROP[key] or pick_crop(r, size)
    S["geometry_evidence_crop_rows_cols"] = [int(r0), int(r1), int(c0), int(c1)]
    fig = plt.figure(figsize=(16, 8.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05])
    crop = qm.norm[:, r0:r1, c0:c1]
    lo, hi = np.nanpercentile(crop, [1, 99])
    i = {n: k for k, n in enumerate(bsd.QUADRANTS)}
    (a1, a2), (b1, b2) = r.geometry.pairs
    panels = [("q", a1), ("q", a2), ("d", (a1, a2)), ("d", (b1, b2))]
    for j, (kind, what) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j])
        if kind == "q":
            ax.imshow(crop[i[what]], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            az = r.geometry.azimuth_deg[what]
            ax.set_title(f"quadrant labeled {what.upper()} (normalized)\nfitted azimuth {az:.0f} deg (arrow), vendor {bsd.VENDOR_AZIMUTH_DEG[what]:.0f}")
        else:
            x1, x2 = what
            d = (crop[i[x1]] - crop[i[x2]]) / (crop[i[x1]] + crop[i[x2]])
            d = ndi.gaussian_filter(d, 1.0)
            v = np.nanpercentile(np.abs(d), 99)
            ax.imshow(d, cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest")
            az = r.geometry.azimuth_deg[x1]
            ax.set_title(f"({x1.upper()} - {x2.upper()}) / sum, 1 px smoothed\nred = facet tilted toward arrow ({az:.0f} deg)")
        u = bsd._azimuth_vec(az)
        L = 0.16 * (r1 - r0)
        cx, cy = 0.82 * (c1 - c0), 0.18 * (r1 - r0)
        ax.annotate("", xy=(cx + L * u[0], cy + L * u[1]), xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="-|>", color="#f2a600", lw=2))
        ax.set_xticks([]); ax.set_yticks([])
    # residual correlation (low-pass)
    ax = fig.add_subplot(gs[1, 0])
    C = np.array(S["residual_corr_lowpass10px"])
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(4), [n.upper() for n in bsd.QUADRANTS]); ax.set_yticks(range(4), [n.upper() for n in bsd.QUADRANTS])
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("corr. of quadrant residuals r_i\n(10 px low-pass): -1 = opposite pair")
    plt.colorbar(im, ax=ax, fraction=0.046)
    # rotation scan
    ax = fig.add_subplot(gs[1, 1:3])
    ax.plot(scan["angles"], scan["proper"], color="#257de0", lw=2, label="all azimuths rotated by theta")
    ax.plot(scan["angles"], scan["mirrored"], color="#f47230", lw=2, label="mirrored (y flipped), then rotated")
    cfl = S["curl_fraction_sigma4"]["literal_labels"]
    ax.axhline(cfl, color="#666666", lw=1, ls="--")
    ax.text(5, cfl + 0.01, f"literal compass labels: {cfl:.2f}", color="#444444", fontsize=8)
    ax.axhline(0.5, color="#bbbbbb", lw=0.8)
    rv = -S["geometry_data"]["rotation_deg"] % 360
    cfv = S["curl_fraction_sigma4"]["vendor_table"]
    ax.plot([rv], [cfv], "o", color="#6a4ce2", ms=8, label=f"vendor azimuth table: {cfv:.3f}")
    ax.set_xlabel("theta (deg, CCW as displayed) relative to the data fit")
    ax.set_ylabel("curl energy fraction of slope field")
    ax.set_xlim(0, 360); ax.set_ylim(0, 1)
    ax.set_title(f"integrability test (sigma = 4 px): fit {S['geometry_data']['curl_fraction']:.3f} at theta = 0; "
                 "theta = 180 is the bump/pit twin")
    ax.legend(loc="upper center", fontsize=8, frameon=False)
    # compass
    ax = fig.add_subplot(gs[1, 3])
    ax.set_aspect("equal"); ax.axis("off")
    th = np.linspace(0, 2 * np.pi, 200); ax.plot(np.cos(th), np.sin(th), color="#cccccc", lw=0.8)
    for n in bsd.QUADRANTS:
        for az, col, lw, ls in ((bsd.LABEL_AZIMUTH_DEG[n], "#bbbbbb", 1, ":"), (bsd.VENDOR_AZIMUTH_DEG[n], "#6a4ce2", 1.5, "--"),
                                (r.geometry.azimuth_deg[n], "#257de0", 2.5, "-")):
            t = np.radians(az)
            ax.plot([0, np.cos(t)], [0, np.sin(t)], color=col, lw=lw, ls=ls)
        t = np.radians(r.geometry.azimuth_deg[n])
        ax.text(1.18 * np.cos(t), 1.18 * np.sin(t), n.upper(), ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(0, -1.45, "solid: fitted   dashed: vendor table   dotted: literal label\n(as displayed, image up = up)",
            ha="center", fontsize=8)
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.6, 1.4)
    ax.set_title(f"effective quadrant azimuths\nrotation vs vendor table {S['geometry_data']['rotation_deg']:+.1f} deg")
    fig.suptitle(f"{key}: which direction each BSD quadrant sees from (electron channels only)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"{tag}_geometry.png", dpi=110); plt.close(fig)


def fig_slopes(r, key, tag):
    qm = r.model
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.6))
    vl = sym(np.concatenate([r.slope_x[r.valid], r.slope_y[r.valid]]), 99.5)
    imshow(axs[0], r.slope_x, "slope_x = dh/dx (x right), uncalibrated", "RdBu_r", vl)
    imshow(axs[1], r.slope_y, "slope_y = dh/dy (y DOWN), uncalibrated", "RdBu_r", vl)
    imshow(axs[2], np.where(qm.bad, np.nan, qm.contrast), "composition-like contrast\n(offset-corrected mean of quadrants - 1)", "gray")
    imshow(axs[3], np.where(qm.bad, np.nan, ndi.gaussian_filter(qm.modes["quadrupole"], 1)), "quadrupole mode (NW+NE-SW-SE)/2\nzero under the 4-quadrant model", "RdBu_r",
           sym(qm.modes["quadrupole"][~qm.bad], 99.5))
    fig.suptitle(f"{key}: slope maps from quadrant asymmetry (data-fitted geometry, gain = 1)", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / f"{tag}_slopes.png", dpi=100); plt.close(fig)


def fig_heights(r, rv, fd, hv_q, vh_q, tf, vstats, S, key, tag, pk):
    g = pk["gain_1_over_K"]
    vh = fd.vendor_height
    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(2, 4)
    ax = fig.add_subplot(gs[0, 0]); imshow(ax, vh, "vendor bsd_height as saved\n('um', min shifted to 0)", "viridis", label="um")
    ax = fig.add_subplot(gs[0, 1]); imshow(ax, r.height_fc * g, f"ours: Frankot-Chellappa x prior gain {g:.2f}\n(data geometry; NOT AFM-calibrated)", "viridis", label="um (prior)")
    ax = fig.add_subplot(gs[0, 2]); imshow(ax, r.height_ls * g, f"ours: weighted Poisson x {g:.2f}\n(hard-invalid pixels membrane-filled)", "viridis", label="um (prior)")
    d = vh_q - vstats["transfer_mid_band_gain"] * hv_q
    ax = fig.add_subplot(gs[0, 3]); imshow(ax, np.where(r.model.bad, np.nan, d), "vendor - ours (vendor table geometry),\nboth quadratic-detrended", "RdBu_r", sym(d[~r.model.bad]), label="um")
    f = tf["f_per_um"]
    ax = fig.add_subplot(gs[1, 0])
    ax.semilogx(f, tf["T_abs"] / g, color="#257de0", lw=2, label="|T| vendor / ours, / prior gain")
    ax.axhline(1, color="#999999", lw=0.8)
    ax.set_xlabel("spatial frequency (cycles/um)"); ax.set_ylabel("|T(f)| / (1/K)")
    ax.set_ylim(0, 1.5)
    ax.set_title(f"transfer function (quadratic-detrended)\nmid-band gain {vstats['transfer_mid_band_gain']:.3f} vs prior 1/K {g:.3f};"
                 f" roll-off ~Gaussian {vstats['transfer_gaussian_rolloff_sigma_px']:.2f} px")
    ax = fig.add_subplot(gs[1, 1])
    ax.semilogx(f, tf["coherence"], color="#257de0", lw=2)
    ax.set_ylim(0, 1.02); ax.set_xlabel("spatial frequency (cycles/um)"); ax.set_ylabel("coherence")
    ax.set_title("coherence, vendor vs ours (quadratic-detrended)")
    # per-band correlation
    ax = fig.add_subplot(gs[1, 2])
    lab = [f"{b['lambda_um'][1]:g}-{b['lambda_um'][0]:g}" if b['lambda_um'][0] < 1e8 else f">{b['lambda_um'][1]:g}"
           for b in vstats["bands_vendor_geometry_fc"]]
    xs = np.arange(len(lab))
    series = [("vendor vs ours (as saved)", vstats["bands_vendor_geometry_fc"], "#257de0"),
              ("vendor vs ours (quadratic removed)", vstats["bands_vendor_geometry_fc_quadratic_removed"], "#f47230"),
              ("ours FC vs ours Poisson", S["fc_vs_poisson_by_band"], "#00b894")]
    for j, (nm, bands, col) in enumerate(series):
        ax.bar(xs + (j - 1) * 0.27, [b["corr"] for b in bands], 0.25, color=col, label=nm)
    ax.set_xticks(xs, lab, rotation=45, ha="right"); ax.set_xlabel("wavelength band (um)")
    ax.set_ylabel("correlation of band-passed heights"); ax.set_ylim(-0.5, 1.05); ax.axhline(0, color="#999999", lw=0.8)
    ax.legend(fontsize=7, frameon=False, loc="lower left"); ax.set_title("per-band agreement")
    ax = fig.add_subplot(gs[1, 3])
    cfb = S["curl_fraction_by_band"]; cfl = S["leak"]["curl_fraction_by_band_after_correction"]
    ax.bar(xs[:len(cfb)] - 0.2, [b["curl_fraction"] for b in cfb], 0.4, color="#6a4ce2", label="raw slopes")
    ax.bar(xs[:len(cfl)] + 0.2, [b["curl_fraction"] for b in cfl], 0.4, color="#00b894", label="leak-corrected")
    for j, b in enumerate(S["noise_snr_by_band"]):
        ax.text(xs[j], 0.56, f"{b['snr']:.0f}" if b["snr"] >= 2 else f"{b['snr']:.1f}", ha="center", fontsize=7, color="#444444")
    ax.text(xs[0] - 0.5, 0.6, "height SNR vs integrated white slope noise:", fontsize=7, color="#444444")
    ax.axhline(0.5, color="#bbbbbb", lw=0.8)
    ax.set_xticks(xs, lab, rotation=45, ha="right"); ax.set_ylim(0, 0.65); ax.set_xlabel("wavelength band (um)")
    ax.set_ylabel("curl energy fraction (0 integrable, 0.5 noise)")
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.14, 0.84)); ax.set_title("self-consistency per band")
    fig.suptitle(f"{key}: height from quadrants vs the vendor shape-from-shading product", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / f"{tag}_heights.png", dpi=100); plt.close(fig)


def fig_leak(r, rl, S, key, tag, pk):
    g = pk["gain_1_over_K"]
    L = S["leak"]["estimate_offset_0.048"]
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.6))
    imshow(axs[0], np.where(r.model.bad, np.nan, r.contrast), "composition-like contrast c", "gray")
    a = r.height_fc * g; b = rl.height_fc * g
    vl = np.nanpercentile(np.concatenate([a[np.isfinite(a)], b[np.isfinite(b)]]), [0.5, 99.5])
    imshow(axs[1], a, f"FC height x {g:.2f} (um, prior gain)", "viridis", vl)
    imshow(axs[2], b, f"same after removing slope leak w*c\nw = ({L['w'][0]:.3f}, {L['w'][1]:.3f}) (x, y-down)", "viridis", vl)
    d = a - b
    imshow(axs[3], d, "difference = integrated leak (um)", "RdBu_r", sym(d[np.isfinite(d)]))
    fig.suptitle(f"{key}: slope component proportional to composition-like contrast (curl fraction at 8 px "
                 f"{L['curl_fraction_before']:.3f} -> {L['curl_fraction_after']:.3f}); which version is right needs AFM", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / f"{tag}_leak.png", dpi=100); plt.close(fig)


FLAG_ORDER = [(bsd.FLAG_NAN, "NaN", "#191919"), (bsd.FLAG_SPIKE, "spike/transient", "#ec4647"),
              (bsd.FLAG_SATURATED, "saturated", "#ec4647"), (bsd.FLAG_LOW_SIGNAL, "low signal", "#6a4ce2"),
              (bsd.FLAG_STEEP, "steep (non-linear)", "#f47230"), (bsd.FLAG_SHADOW, "shadow halo", "#f2a600"),
              (bsd.FLAG_HIGH_CURL, "high curl (soft)", "#ee7fac"), (bsd.FLAG_MODEL, "quadrupole resid. (soft)", "#00b894"),
              (bsd.FLAG_COMP_EDGE, "sum edge (soft)", "#257de0"), (bsd.FLAG_SCANLINE, "scan line (soft)", "#008a17")]


def flag_category(flags):
    cat = np.zeros(flags.shape, int)
    for j, (bit, _, _) in reversed(list(enumerate(FLAG_ORDER))):
        cat[(flags & bit) > 0] = j + 1
    return cat


def fig_validity(r, key, tag):
    fig, axs = plt.subplots(2, 3, figsize=(16, 10))
    imshow(axs[0, 0], r.curl, "curl = dq/dx - dp/dy (1/um, uncal.)\nnon-integrable part of the slope field", "RdBu_r", sym(r.curl[r.valid], 99.5))
    imshow(axs[0, 1], np.where(r.model.bad, np.nan, r.residual), "|grad h_Poisson - slopes| (uncal.)", "magma",
           (0, np.nanpercentile(r.residual[r.valid], 99.5)))
    imshow(axs[0, 2], np.where(r.model.bad, np.nan, r.height_spread), "|h_FC - h_Poisson| after plane removal\n(um x gain): integrator dependence", "magma",
           (0, np.nanpercentile(r.height_spread, 99.5)))
    cat = flag_category(r.flags)
    cols = ["#ffffff"] + [c for _, _, c in FLAG_ORDER]
    cmap = ListedColormap(cols); norm = BoundaryNorm(np.arange(-0.5, len(cols)), len(cols))
    axs[1, 0].imshow(cat, cmap=cmap, norm=norm, interpolation="nearest"); axs[1, 0].set_xticks([]); axs[1, 0].set_yticks([])
    fr = bsd.flag_fractions(r.flags)
    names = {bsd.FLAG_NAMES[b]: lbl for b, lbl, _ in FLAG_ORDER}
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in FLAG_ORDER]
    axs[1, 0].legend(handles, [f"{lbl} {100 * fr[k]:.2f}%" for k, lbl in names.items()], fontsize=7, loc="center left",
                     bbox_to_anchor=(1.0, 0.5), frameon=False)
    axs[1, 0].set_title(f"flags (first listed wins): clean {100 * fr['clean']:.1f}%, hard-invalid {100 * fr['any_hard']:.2f}%")
    imshow(axs[1, 1], r.weights, "Poisson weights (flags x SNR)", "gray", (0, 1))
    u = r.uncertainty
    imshow(axs[1, 2], u, "height uncertainty proxy (um x gain)\nsqrt(spread^2 + noise floor^2); NaN = invalid", "magma", (0, np.nanpercentile(u, 99)))
    fig.suptitle(f"{key}: self-consistency and validity", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / f"{tag}_validity.png", dpi=100); plt.close(fig)


def fig_attribution(r, fdf, key, tag):
    att = r.attribution
    E = att["energy"]
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.8))
    imshow(axs[0], att["fractions"]["composition"], "composition-like share of local\nquadrant-signal energy (NaN = at noise)", "cividis", (0, 1))
    imshow(axs[1], att["fractions"]["slope"], "slope-like share", "cividis", (0, 1))
    rgb = np.stack([E["composition"], E["slope"], E["residual"]], -1)
    s = np.nanpercentile(E["total"], 99.5)
    rgb = np.clip(np.sqrt(rgb / s), 0, 1)
    axs[2].imshow(rgb); axs[2].set_xticks([]); axs[2].set_yticks([])
    axs[2].set_title("energy: red = composition-like, green = slope-like,\nblue = quadrupole (model residual); sqrt scale")
    ax = axs[3]
    if len(fdf):
        ax.scatter(fdf.mean_contrast, fdf.f_composition, s=np.clip(fdf.area_px / 20, 4, 200), color="#257de0", alpha=0.6,
                   edgecolors="white", linewidths=0.5)
    ax.set_xlabel("mean composition-like contrast of feature"); ax.set_ylabel("composition-like share")
    ax.set_ylim(-0.02, 1.02); ax.axhline(0.5, color="#bbbbbb", lw=0.8)
    ax.set_title(f"{len(fdf)} connected features (area >= 20 px; marker ~ area)")
    fig.suptitle(f"{key}: contrast attribution (Task 1 input). Composition-like share includes 2nd-order topographic contrast", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / f"{tag}_attribution.png", dpi=100); plt.close(fig)


def fig_summary(curves):
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    ax = axs[0]; ax.set_aspect("equal"); ax.axis("off")
    th = np.linspace(0, 2 * np.pi, 200); ax.plot(np.cos(th), np.sin(th), color="#cccccc", lw=0.8)
    for n in bsd.QUADRANTS:
        t = np.radians(bsd.VENDOR_AZIMUTH_DEG[n]); ax.plot([0, np.cos(t)], [0, np.sin(t)], color="#999999", lw=1.2, ls="--")
        tl = np.radians(bsd.LABEL_AZIMUTH_DEG[n]); ax.plot([0, 0.6 * np.cos(tl)], [0, 0.6 * np.sin(tl)], color="#cccccc", lw=1, ls=":")
    for key, c in curves.items():
        for n in bsd.QUADRANTS:
            t = np.radians(c["az"][n]); ax.plot([0, np.cos(t)], [0, np.sin(t)], color=COLORS[key], lw=2)
    for n in bsd.QUADRANTS:
        t = np.radians(np.mean([c["az"][n] for c in curves.values()]))
        ax.text(1.2 * np.cos(t), 1.2 * np.sin(t), n.upper(), ha="center", va="center", fontweight="bold")
    handles = [plt.Line2D([], [], color=COLORS[k], lw=2) for k in curves] + [plt.Line2D([], [], color="#999999", ls="--"),
                                                                            plt.Line2D([], [], color="#cccccc", ls=":")]
    ax.legend(handles, [f"{k}: {curves[k]['rot']:+.1f} deg" for k in curves] + ["vendor table", "literal label"], fontsize=8,
              loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    ax.set_title("fitted quadrant azimuths (as displayed)")
    ax = axs[1]
    for key, c in curves.items():
        b = c["bands_curl"]
        x = [np.sqrt(max(v["lambda_um"][0], 1e-9) * max(v["lambda_um"][1], 1e-3)) if v["lambda_um"][0] < 1e8 else v["lambda_um"][1] * 1.5 for v in b]
        ax.semilogx(x, [v["curl_fraction"] for v in b], "o-", color=COLORS[key], lw=2, ms=5, label=key)
    ax.axhline(0.5, color="#bbbbbb", lw=0.8); ax.set_ylim(0, 0.6)
    ax.set_xlabel("wavelength (um, band center)"); ax.set_ylabel("curl energy fraction of slopes")
    ax.set_title("integrability by scale (0 = consistent gradient, 0.5 = noise)"); ax.legend(fontsize=8, frameon=False)
    ax = axs[2]
    for key, c in curves.items():
        b = c["bands_vendor"]
        x = [np.sqrt(max(v["lambda_um"][0], 1e-9) * max(v["lambda_um"][1], 1e-3)) if v["lambda_um"][0] < 1e8 else v["lambda_um"][1] * 1.5 for v in b]
        ax.semilogx(x, [v["gain_b_on_a"] / c["prior"] for v in b], "o-", color=COLORS[key], lw=2, ms=5, label=key)
    ax.axhline(1, color="#999999", lw=0.8); ax.set_ylim(0, 1.3)
    ax.set_xlabel("wavelength (um, band center)"); ax.set_ylabel("vendor gain / prior 1/K")
    ax.set_title("vendor height vs ours (quadratic removed): gain per band"); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "summary.png", dpi=110); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"generated_by": "scripts/run_bsd.py", "conventions": bsd.__doc__.split("Main entry point")[0].strip(),
               "vendor_pipeline_parameters": None, "fields": {}}
    curves = {}
    for sname, fld in FIELDS:
        print(f"== {sname}/{fld}", flush=True)
        S, c = analyze(sname, fld)
        c["rot"] = S["geometry_data"]["rotation_deg"]
        summary["fields"][f"{sname}/{fld}"] = r3(S, 5)
        curves[f"{sname}/{fld}"] = c
        if summary["vendor_pipeline_parameters"] is None:
            summary["vendor_pipeline_parameters"] = bsd.load_field(sname, fld).vendor_params
        print(f"   done in {S['runtime_s']:.1f}s; rotation {S['geometry_data']['rotation_deg']:+.2f} deg, "
              f"curl fraction {S['geometry_data']['curl_fraction']:.4f}", flush=True)
    fig_summary(curves)
    with open(OUT / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("wrote", OUT / "summary.json")


if __name__ == "__main__":
    main()
