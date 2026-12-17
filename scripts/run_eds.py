"""Regenerate every EDS result: figures, summary.json, label/probability maps under outputs/eds/.

    .venv/bin/python -I scripts/run_eds.py            # all samples
    .venv/bin/python -I scripts/run_eds.py brass      # one sample

All numbers quoted in docs/findings/eds.md come from outputs/eds/summary.json written here.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from scipy import stats  # noqa: E402

from fimi import eds  # noqa: E402
from fimi.io import ROOT, load_sample, resample  # noqa: E402

OUT = ROOT / "outputs" / "eds"
OUT.mkdir(parents=True, exist_ok=True)
PIX_UM = 40.0 / 89.0     # EDS pixel pitch (fimi.io convention: extent spans first..last pixel centers)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(f"{float(o):.7g}")
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def savefig(fig, name):
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def imshow_stage(ax, img, extent, **kw):
    """Show an EDS-grid image with stage axes (row 0 at top = y0)."""
    x0, x1, y0, y1 = extent
    h = PIX_UM / 2
    return ax.imshow(img, extent=(x0 - h, x1 + h, y1 + h, y0 - h), interpolation="nearest", **kw)


def pix_to_stage(extent, row, col):
    x0, x1, y0, y1 = extent
    return x0 + col * PIX_UM, y0 + row * PIX_UM


def pooled_z(net, sigma, k=3):
    """z-score of the k x k mean of a net map (independent pixels assumed)."""
    m = ndi.uniform_filter(net, k, mode="nearest")
    s = np.sqrt(ndi.uniform_filter(sigma ** 2, k, mode="nearest") / k ** 2)
    return m, s


# =============================================================================================
# BRASS
# =============================================================================================
def brass_peak_table(spec, E, c, kb_cu, kb_zn):
    """Window fits of every candidate family on the summed spectrum."""
    esc = ("escape (Cu,Zn K-alpha - Si K-alpha)",
           [(f"esc {l}", e - eds.SI_KA, w * s) for fam, s in (("Cu_K_meas", 1.0), ("Zn_K_meas", 0.505))
            for l, e, w in eds.LINES[fam] if l.startswith("Ka")])
    s_ll = eds.sum_family("Cu_L3", "Cu_L3")
    s_lz = eds.sum_family("Cu_L3", "Zn_L3")
    s_zz = eds.sum_family("Zn_L3", "Zn_L3")
    s_kk = eds.sum_family("Cu_K", "Cu_K")
    s_kz = eds.sum_family("Cu_K", "Zn_K")
    s_zk = eds.sum_family("Zn_K", "Zn_K")
    W = eds.WindowModel
    wins = {
        "C K": (W(["C_K"], (180, 420), 2), ["C_K"]),
        "N/O K": (W(["N_K", "O_K"], (340, 690), 3), ["N_K", "O_K"]),
        "Cu/Zn L": (W(["Cu_L3", "Cu_L2", "Zn_L3", "Zn_L2"], (650, 1300), 1), ["Cu_L3", "Zn_L3"]),
        "Al/Si K + L-line pile-up": (W(["Al_K", "Si_K", s_ll, s_lz, s_zz], (1300, 2200), 2, (eds.EDGE_K["Si"],)),
                                     ["Al_K", "Si_K", s_ll, s_lz, s_zz]),
        "S K / Pb M": (W(["S_K", "Pb_M"], (2050, 2750), 1), ["S_K", "Pb_M"]),
        "Sn L / K / Ca": (W(["Sn_L", "K_K", "Ca_K"], (3000, 4400), 2), ["Sn_L", "K_K", "Ca_K"]),
        "Mn/Fe/Co/Ni K + escapes": (W(["Cr_K", "Mn_K", "Fe_K", "Co_K", "Ni_K", esc], (5200, 7800), 2),
                                    ["Cr_K", "Mn_K", "Fe_K", "Co_K", "Ni_K", esc[0]]),
        "Cu/Zn K": (W([("Cu_K", eds.LINES["Cu_K_meas"]), ("Zn_K", eds.LINES["Zn_K_meas"])], eds.BRASS_K_WINDOW, 2,
                      (eds.EDGE_K["Cu"], eds.EDGE_K["Zn"])), ["Cu_K", "Zn_K"]),
        "Pb L": (W(["Pb_L"], (9900, 13300), 2), ["Pb_L"]),
        "K-line pile-up": (W([s_kk, s_kz, s_zk], (15200, 18500), 1), [s_kk, s_kz, s_zk]),
    }
    rows, fits = [], {}
    for wname, (wm, report) in wins.items():
        fr, _ = eds.fit_window(spec, E, wm, c)
        fits[wname] = fr
        for f in report:
            a, s = fr.amp(f)
            e_ref = eds._family_centroid(f, alpha_only=True) if f in eds.LINES else float(np.mean([l[1] for l in esc[1]]))
            rows.append({"window": wname, "family": f, "ref_energy_eV": e_ref, "net_counts": a, "sigma": s,
                         "z": a / s if s > 0 else np.nan, "counts_per_pixel": a / 8100.0,
                         "window_chi2_red": fr.chi2_red})
    # free-centroid checks for the minor peaks (identity test)
    checks = {
        "Al K (1486.4)": ((1350, 1650), 1487, [], ()),
        "S K (2308.8) vs Pb M (2342.3)": ((2050, 2750), 2320, [], ()),
        "Sn L-alpha (3443.2)": ((3000, 4400), 3444, [("Sn_Lrest", [l for l in eds.LINES["Sn_L"] if l[0] != "La"])], ()),
        "Mn K-alpha (5896.6)": ((5600, 6150), 5900, [], ()),
        "Fe K-alpha (6400.8)": ((5950, 6700), 6400, [esc], ()),
        "Co K-alpha (6925.8) vs Zn K-alpha escape (6891)": ((6650, 7300), 6920, [], ()),
    }
    cent = {}
    for k, (win, e0, fixed, edges) in checks.items():
        ce, ces, a, s, chi = eds.fit_free_peak(spec, E, win, c, e0, bg_order=1, fixed_lines=fixed, edges=edges)
        cent[k] = {"centroid_eV": ce, "centroid_sigma_eV": ces, "amp": a, "amp_sigma": s, "chi2_red": chi}
    return rows, fits, cent, esc


def brass_overlap(p, spec, E, c):
    """Quantify Cu K-beta / Zn K-alpha overlap handling."""
    cube = p["cube"]
    fr = eds.fit_window(spec, E, eds.WindowModel([*eds.split_k("Cu_K"), *eds.split_k("Zn_K")], eds.BRASS_K_WINDOW, 2,
                                                  (eds.EDGE_K["Cu"], eds.EDGE_K["Zn"])), c)[0]
    zn_c = eds._family_centroid("Zn_K", alpha_only=True)
    hw = float(c.fwhm(zn_c)) / 2
    win = (fr.energy >= c.to_nominal(zn_c - hw)) & (fr.energy <= c.to_nominal(zn_c + hw))
    cukb = fr.components["Cu_Kb"][win].sum()
    znka = fr.components["Zn_Ka"][win].sum()
    bg = sum(v for n, v in fr.components.items() if n.startswith(("bg", "edge")))[win].sum()
    widths = {}
    for k_ in (1.0, 2.0, 3.0):     # full window width in units of FWHM
        w_ = (fr.energy >= c.to_nominal(zn_c - k_ * hw)) & (fr.energy <= c.to_nominal(zn_c + k_ * hw))
        a_, b_ = fr.components["Cu_Kb"][w_].sum(), fr.components["Zn_Ka"][w_].sum()
        widths[f"{k_:.0f}xFWHM"] = float(a_ / (a_ + b_))
    # observed (not Gaussian-model) excess in the valley between Zn Ka and Cu Kb
    valley = (fr.energy >= c.to_nominal(8740)) & (fr.energy <= c.to_nominal(8800))
    valley_excess = float((fr.data[valley] - fr.model[valley]).sum() / fr.model[valley].sum())
    # naive window maps: FWHM windows with linear background from side windows
    def naive(center, side_lo, side_hi):
        hwc = float(c.fwhm(center)) / 2
        lo, hi = c.to_nominal(center - hwc), c.to_nominal(center + hwc)
        pk = eds.window_sum(cube, E, lo, hi)
        n_pk = np.searchsorted(E, hi) - np.searchsorted(E, lo)
        b1 = eds.window_sum(cube, E, *side_lo) / (np.searchsorted(E, side_lo[1]) - np.searchsorted(E, side_lo[0]))
        b2 = eds.window_sum(cube, E, *side_hi) / (np.searchsorted(E, side_hi[1]) - np.searchsorted(E, side_hi[0]))
        return pk - 0.5 * (b1 + b2) * n_pk
    cu_naive = naive(8040.0, (7700, 7850), (8250, 8400))
    zn_naive = naive(zn_c, (8250, 8400), (9100, 9300))
    f_naive = zn_naive / (cu_naive + zn_naive)
    # sensitivity to the fixed Cu K-beta/K-alpha ratio (+-5 %)
    sens = {}
    kb = p["cal_details"]["kb_over_ka"]["Cu"][0]
    for fac in (0.95, 1.05):
        name = eds.register_k_ratio("Cu_K", kb * fac, f"Cu_K_kb{fac}")
        nm = eds.net_maps(cube, E, [("Cu_K", eds.LINES[name]), ("Zn_K", eds.LINES["Zn_K_meas"])], eds.BRASS_K_WINDOW, c,
                          bg_order=2, edges=(eds.EDGE_K["Cu"], eds.EDGE_K["Zn"]))
        r, _ = eds.ratio_map(nm, "Zn_K", ("Cu_K", "Zn_K"))
        sens[f"CuKb_ratio_x{fac}"] = {"mean_shift": float(np.mean(r - p["ratio"])),
                                      "alpha_shift": float(np.mean((r - p["ratio"])[p["phase"].posterior[..., 0] > 0.9])),
                                      "beta_shift": float(np.mean((r - p["ratio"])[p["phase"].posterior[..., 1] > 0.9]))}
    nm = p["k_nm"]
    corr = nm.covariance("Cu_K", "Zn_K") / (nm.sigma["Cu_K"] * nm.sigma["Zn_K"])
    good = p["p_anom"] < 0.5
    return {
        "zn_ka_fwhm_window_eV": [zn_c - hw, zn_c + hw],
        "fraction_of_line_counts_in_ZnKa_window_from_CuKb": float(cukb / (cukb + znka)),
        "CuKb_fraction_vs_ZnKa_window_width": widths,
        "valley_8740_8800_data_minus_model_rel": valley_excess,
        "background_fraction_in_window": float(bg / (bg + cukb + znka)),
        "naive_window_zn_fraction_mean": float(np.mean(f_naive[good])),
        "fitted_zn_fraction_mean": float(np.mean(p["ratio"][good])),
        "naive_minus_fitted_alpha": float(np.mean((f_naive - p["ratio"])[good & (p["phase"].posterior[..., 0] > 0.9)])),
        "naive_minus_fitted_beta": float(np.mean((f_naive - p["ratio"])[good & (p["phase"].posterior[..., 1] > 0.9)])),
        "kb_ratio_sensitivity": sens,
        "median_corr_coef_CuK_ZnK_amplitudes": float(np.median(corr)),
    }, f_naive, fr


def brass_minor_maps(p, c, esc):
    cube, E = p["cube"], p["energy"]
    W = [
        (["Al_K", "Si_K", eds.sum_family("Cu_L3", "Cu_L3"), eds.sum_family("Cu_L3", "Zn_L3"),
          eds.sum_family("Zn_L3", "Zn_L3")], (1300, 2200), 2, (eds.EDGE_K["Si"],)),
        (["S_K", "Pb_M"], (2050, 2750), 1, ()),
        (["Sn_L"], (3000, 4400), 2, ()),
        (["Mn_K", "Fe_K", "Co_K", "Ni_K", esc], (5200, 7800), 2, ()),
        (["O_K"], (340, 690), 3, ()),
        (["C_K"], (180, 420), 2, ()),
    ]
    out = {}
    for fams, win, bgo, edges in W:
        nm = eds.net_maps(cube, E, fams, win, c, bg_order=bgo, edges=edges)
        for f in nm.names:
            out[f] = (nm.net[f], nm.sigma[f])
    return out


def brass_figures_spectrum(spec, E, c, rows, fits, cent):
    lines_id = {"C K": 277, "O K": 525, "Cu L": 928, "Zn L": 1012, "Al K": 1486, "Si K": 1740, "Pb M": 2342,
                "Sn L": 3444, "Mn K": 5899, "Fe K": 6401, "Co K": 6926, "Cu Ka": 8041, "Cu Kb": 8904, "Zn Ka": 8631,
                "Zn Kb": 9570}
    artifacts = {"esc Cu Ka": 8041 - eds.SI_KA, "esc Zn Ka": 8631 - eds.SI_KA, "sum CuL+CuL": 1856,
                 "sum CuKa+CuKa": 16082, "sum CuKa+ZnKa": 16672, "Duane-Hunt 15 keV": 15000}
    Et = c.offset + c.gain * E
    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_axes([0.06, 0.55, 0.9, 0.4])
    ax.semilogy(Et / 1000, np.maximum(spec, 0.5), lw=0.7, color="k")
    for k, e in lines_id.items():
        ax.axvline(e / 1000, color="tab:blue", lw=0.5, alpha=0.6)
        ax.text(e / 1000, 4e6, k, rotation=90, fontsize=7, color="tab:blue", va="top", ha="right")
    for k, e in artifacts.items():
        ax.axvline(e / 1000, color="tab:red", lw=0.5, ls="--", alpha=0.7)
        ax.text(e / 1000, 30, k, rotation=90, fontsize=7, color="tab:red", va="bottom", ha="right")
    ax.set_xlim(0, 18.5)
    ax.set_ylim(0.5, 5e6)
    ax.set_xlabel("energy (keV, calibrated)")
    ax.set_ylabel("counts / 10 eV bin (sum of 8100 px)")
    ax.set_title("Brass: summed spectrum (15 kV, 4050 s). Blue: identified element lines; red dashed: detector artifacts")
    panels = ["Al/Si K + L-line pile-up", "S K / Pb M", "Sn L / K / Ca", "Mn/Fe/Co/Ni K + escapes"]
    for i, wname in enumerate(panels):
        fr = fits[wname]
        a2 = fig.add_axes([0.06 + i * 0.235, 0.08, 0.2, 0.36])
        ee = (c.offset + c.gain * fr.energy) / 1000
        a2.plot(ee, fr.data, ".", ms=2.5, color="k")
        a2.plot(ee, fr.model, color="tab:orange", lw=1)
        bg = sum(v for n, v in fr.components.items() if n.startswith(("bg", "edge")))
        a2.plot(ee, bg, "--", color="gray", lw=0.8)
        for n, comp in fr.components.items():
            if not n.startswith(("bg", "edge")) and comp.max() > 0:
                a2.plot(ee, bg + comp, lw=0.7)
                k = int(np.argmax(comp))
                a2.text(ee[k], (bg + comp)[k], n.replace("_", " ")[:18], fontsize=6)
        a2.set_title(wname, fontsize=8)
        a2.tick_params(labelsize=7)
        a2.set_xlabel("keV", fontsize=7)
    savefig(fig, "brass_spectrum_annotated.png")


def brass_figure_kfit(fr, ov, c):
    fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ee = (c.offset + c.gain * fr.energy) / 1000
    axs[0].semilogy(ee, fr.data, ".", ms=3, color="k", label="sum spectrum")
    axs[0].semilogy(ee, fr.model, color="tab:orange", label="model")
    bg = sum(v for n, v in fr.components.items() if n.startswith(("bg", "edge")))
    axs[0].semilogy(ee, bg, "--", color="gray", label="continuum (quadratic + Cu, Zn K-edge steps)")
    for n, col in (("Cu_Ka", "tab:blue"), ("Cu_Kb", "tab:cyan"), ("Zn_Ka", "tab:red"), ("Zn_Kb", "tab:pink")):
        axs[0].semilogy(ee, np.maximum(fr.components[n], 1), color=col, lw=1, label=n.replace("_", " "))
    lo, hi = ov["zn_ka_fwhm_window_eV"]
    wd = ov["CuKb_fraction_vs_ZnKa_window_width"]
    axs[0].axvspan(lo / 1000, hi / 1000, color="yellow", alpha=0.3,
                   label="Zn Ka window, Cu Kb share: " + ", ".join(f"{k} {100 * v:.2f} %" for k, v in wd.items()))
    axs[0].set_ylim(100, 5e5)
    axs[0].legend(fontsize=7, loc="upper right")
    axs[0].set_ylabel("counts / bin")
    axs[0].set_title("Cu/Zn K lines: free K-alpha and K-beta amplitudes (sum spectrum)")
    axs[1].plot(ee, (fr.data - fr.model) / np.sqrt(fr.model), lw=0.8, color="k")
    axs[1].axhline(0, color="gray", lw=0.5)
    axs[1].set_ylabel("(data-model)/sqrt(model)")
    axs[1].set_xlabel("energy (keV)")
    savefig(fig, "brass_kline_overlap.png")


def run_brass():
    t0 = time.time()
    s = load_sample("brass")
    p = eds._brass_pipeline(s)
    cube, E, c, ext = p["cube"], p["energy"], p["calib"], p["extent"]
    spec = p["cal_details"]["spec"]
    H, W = cube.shape[:2]
    res = {"calibration": c.as_dict(), "kb_over_ka_measured": p["cal_details"]["kb_over_ka"],
           "kb_over_ka_tabulated_xraydb": p["cal_details"]["kb_over_ka_tabulated"],
           "k_window_sum_fit_chi2_red": p["cal_details"]["k_fit_chi2_red"]}
    meta = json.loads((s.root / "EDS" / "eds_spectral_cube_metadata.json").read_text())
    pp = meta["per_pixel_metadata"]
    live = np.array(pp["liveTime"])
    res["acquisition"] = {"beam_kV": meta["static_metadata"]["beamVoltage"] / 1000,
                          "dwell_s": meta["static_metadata"]["dwellTime"] / 1e6,
                          "live_time_s_range": [float(live.min()), float(live.max())],
                          "input_rate_cps_median": float(np.median(pp["inputRate"])),
                          "dead_time_frac_median": float(np.median(1 - np.array(pp["outputRate"]) / np.array(pp["inputRate"]))),
                          "counts_per_pixel_mean": float(p["total"].mean()),
                          "total_counts": float(spec.sum())}

    # ---- peak identification
    rows, fits, cent, esc = brass_peak_table(spec, E, c, *[p["cal_details"]["kb_over_ka"][k][0] for k in ("Cu", "Zn")])
    res["peak_fits"] = rows
    res["free_centroid_checks"] = cent
    brass_figures_spectrum(spec, E, c, rows, fits, cent)

    # ---- K-line maps, overlap
    ov, f_naive, frk = brass_overlap(p, spec, E, c)
    res["overlap"] = ov
    brass_figure_kfit(frk, ov, c)
    nm = p["k_nm"]
    good = p["p_anom"] < 0.5
    res["k_maps"] = {
        "window_eV": list(eds.BRASS_K_WINDOW), "families": ["Cu_K (Ka1,Ka2,Kb; measured Kb/Ka)", "Zn_K (same)"],
        "cu_k_net_mean": float(nm.net["Cu_K"].mean()), "zn_k_net_mean": float(nm.net["Zn_K"].mean()),
        "cu_k_rel_sigma_median": float(np.median(nm.sigma["Cu_K"] / nm.net["Cu_K"])),
        "zn_k_rel_sigma_median": float(np.median(nm.sigma["Zn_K"] / nm.net["Zn_K"])),
        "zn_fraction_sigma_median": float(np.median(p["ratio_sigma"])),
        "pixel_fit_chi2_red_median": float(np.median(nm.chi2_red)),
        "pixel_fit_chi2_red_p5_p95": np.percentile(nm.chi2_red, [5, 95]).tolist()}
    for k, a in (("cu_k_net", nm.net["Cu_K"]), ("cu_k_sigma", nm.sigma["Cu_K"]), ("zn_k_net", nm.net["Zn_K"]),
                 ("zn_k_sigma", nm.sigma["Zn_K"]), ("zn_fraction", p["ratio"]), ("zn_fraction_sigma", p["ratio_sigma"]),
                 ("total_counts", p["total"])):
        np.save(OUT / f"brass_{k}.npy", a.astype(np.float32))

    # ---- L-line maps (for vendor comparison and absorption/topography)
    Lnm = eds.net_maps(cube, E, [("Cu_L", eds.LINES["Cu_L3"]), ("Zn_L", eds.LINES["Zn_L3"])], (650, 1300), c, bg_order=1)
    vcu, vzn = s["main/eds_Cu"].data.astype(float), s["main/eds_Zn"].data.astype(float)
    cc = lambda a, b: float(np.corrcoef(a[good].ravel(), b[good].ravel())[0, 1])
    vfrac = vzn / (vcu + vzn)
    lfrac = Lnm.net["Zn_L"] / (Lnm.net["Cu_L"] + Lnm.net["Zn_L"])
    hard = np.argmax(p["phase"].posterior, axis=-1)
    a_m, b_m = good & (p["phase"].posterior[..., 0] > 0.9), good & (p["phase"].posterior[..., 1] > 0.9)

    def contrast(m):
        return float((m[b_m].mean() - m[a_m].mean()) / np.mean([m[b_m].mean(), m[a_m].mean()]))

    def cnr(m):  # contrast-to-noise per pixel: (mean_b - mean_a) / pooled within-phase sd
        return float((m[b_m].mean() - m[a_m].mean()) / np.sqrt(0.5 * (m[b_m].var() + m[a_m].var())))

    res["vendor_comparison"] = {
        "corr_vendorCu_vs_CuK_net": cc(vcu, nm.net["Cu_K"]), "corr_vendorCu_vs_CuL_net": cc(vcu, Lnm.net["Cu_L"]),
        "corr_vendorZn_vs_ZnK_net": cc(vzn, nm.net["Zn_K"]), "corr_vendorZn_vs_ZnL_net": cc(vzn, Lnm.net["Zn_L"]),
        "corr_vendorZnfrac_vs_K_Znfrac": cc(vfrac, p["ratio"]), "corr_vendorZnfrac_vs_L_Znfrac": cc(vfrac, lfrac),
        "beta_minus_alpha_rel_contrast": {"vendor_Zn_frac": contrast(vfrac), "K_Zn_frac": contrast(p["ratio"]),
                                          "L_Zn_frac": contrast(lfrac)},
        "contrast_to_noise_per_pixel": {"vendor_Zn_frac": cnr(vfrac), "K_Zn_frac": cnr(p["ratio"]), "L_Zn_frac": cnr(lfrac)},
        "vendor_value_range": [float(min(vcu.min(), vzn.min())), float(max(vcu.max(), vzn.max()))],
    }

    # ---- phases
    pm1 = eds.phase_probability(p["ratio"], p["ratio_sigma"], 1, mask=good)
    pm2 = p["phase"]
    pm3 = eds.phase_probability(p["ratio"], p["ratio_sigma"], 3, mask=good)
    sig1 = float(np.median(p["ratio_sigma"][good]))
    sig_a = float(np.median(p["ratio_sigma"][a_m]))
    sig_b = float(np.median(p["ratio_sigma"][b_m]))
    delta = float(pm2.means[1] - pm2.means[0])
    post = pm2.posterior
    maxp = post.max(axis=-1)
    # posterior calibration check by simulation from the fitted model with the observed sigmas
    rng = np.random.default_rng(1)
    sg = p["ratio_sigma"][good]
    cls = rng.choice(2, size=sg.size, p=pm2.weights)
    xs = pm2.means[cls] + rng.normal(0, 1, sg.size) * np.sqrt(pm2.sds[cls] ** 2 + sg ** 2)
    sim = eds.phase_probability(xs, sg, 2)
    pb = sim.posterior[:, 1]
    bins = np.linspace(0, 1, 11)
    which = np.digitize(pb, bins[1:-1])
    calib_tab = [{"pred_mean": float(pb[which == i].mean()), "obs_frac_beta": float((cls[which == i] == 1).mean()),
                  "n": int((which == i).sum())} for i in range(10) if (which == i).sum() > 20]
    sim_err = float(np.mean(np.argmax(sim.posterior, axis=1) != cls))
    # pooling (block-binning counts n x n) -> fraction of confident calls
    pool = {}
    for n in (1, 2, 3):
        if n == 1:
            r_, s_ = p["ratio"], p["ratio_sigma"]
        else:
            cu = nm.net["Cu_K"][: H // n * n, : W // n * n].reshape(H // n, n, W // n, n).sum(axis=(1, 3))
            zn = nm.net["Zn_K"][: H // n * n, : W // n * n].reshape(H // n, n, W // n, n).sum(axis=(1, 3))
            cv = nm.cov[: H // n * n, : W // n * n].reshape(H // n, n, W // n, n, 2, 2).sum(axis=(1, 3))
            r_ = zn / (cu + zn)
            S = cu + zn
            g = np.stack([-zn / S ** 2, 1 / S - zn / S ** 2], axis=-1)
            s_ = np.sqrt(np.einsum("...i,...ij,...j->...", g, cv, g))
        pmn = eds.phase_probability(r_, s_, 2)
        mp = pmn.posterior.max(axis=-1)
        pool[f"{n}x{n}"] = {"block_um": n * PIX_UM, "sigma_median": float(np.median(s_)),
                            "frac_maxP_gt_0.95": float((mp > 0.95).mean()), "frac_maxP_gt_0.99": float((mp > 0.99).mean()),
                            "expected_misclass_rate": float(np.mean(1 - mp))}
    preq = {"pooled_sigma_per_pixel": sig1,
            "alpha_phase": eds.pooling_requirement(delta, sig_a, pm2.sds[0]),
            "beta_phase": eds.pooling_requirement(delta, sig_b, pm2.sds[1]),
            "no_intrinsic_spread": eds.pooling_requirement(delta, sig1, 0.0)}
    ashman = float(np.sqrt(2) * delta / np.sqrt(pm2.sds[0] ** 2 + pm2.sds[1] ** 2))
    res["phases"] = {
        "model": "1-D Gaussian mixture on per-pixel Zn K fraction with per-pixel Poisson sigma (extreme deconvolution)",
        "n_pixels_fit": pm2.n, "K1": pm1.as_dict(), "K2": pm2.as_dict(), "K3": pm3.as_dict(),
        "delta_BIC_K1_minus_K2": pm1.bic - pm2.bic, "delta_BIC_K3_minus_K2": pm3.bic - pm2.bic,
        "mean_difference": delta, "per_pixel_separation_in_sigma": delta / sig1,
        "ashman_D_intrinsic": ashman, "frac_pixels_maxP_gt_0.95": float((maxp[good] > 0.95).mean()),
        "frac_pixels_maxP_gt_0.99": float((maxp[good] > 0.99).mean()),
        "area_fraction_beta": float(post[..., 1][good].mean()),
        "posterior_calibration_sim": calib_tab, "sim_misclassification_rate": sim_err,
        "pooling_requirement_2sigma": preq, "block_pooling": pool,
        "x_ray_range_note": "Anderson-Hasler K-shell X-ray range in brass at 15 kV ~0.4 um (Cu K) - comparable to the 0.45 um pixel",
        "x_ray_range_um": {"Cu_K": float(0.064 / 8.5 * (15 ** 1.68 - 8.979 ** 1.68)),
                           "Zn_K": float(0.064 / 8.5 * (15 ** 1.68 - 9.659 ** 1.68)),
                           "Cu_L": float(0.064 / 8.5 * (15 ** 1.68 - 0.933 ** 1.68))},
    }

    # ---- standardless composition
    k_c, k_lo, k_hi, kcomp = eds.brass_sensitivity()
    comp = {}
    for nm_, f in (("alpha", pm2.means[0]), ("beta", pm2.means[1]), ("field_mean", float(np.mean(p["ratio"][good])))):
        comp[nm_] = {"zn_intensity_fraction": float(f),
                     "zn_wt_pct_central": 100 * float(eds.zn_mass_fraction(f, k_c)),
                     "zn_wt_pct_range": [100 * float(eds.zn_mass_fraction(f, k_hi)), 100 * float(eds.zn_mass_fraction(f, k_lo))]}
    comp["beta_minus_alpha_wt_pct"] = comp["beta"]["zn_wt_pct_central"] - comp["alpha"]["zn_wt_pct_central"]
    res["standardless"] = {"k_ZnCu_central": k_c, "k_range": [k_lo, k_hi], "components": kcomp, "composition": comp,
                           "caveat": "no standards; k from thick-target overvoltage models (Bethe-type and (U-1)^n, n=1.5-1.8), "
                                     "Krause/Elam fluorescence yields, atomic weights, detector efficiency 0.97-1.00; "
                                     "absorption/backscatter (~1 %) and Zn K-beta -> Cu fluorescence neglected"}

    # ---- minor elements: phase partition and hot spots
    minor = brass_minor_maps(p, c, esc)
    anom = ~good
    mtab = {}
    for f, (a, sgm) in minor.items():
        ma, mb = a[a_m].mean(), a[b_m].mean()
        sa, sb = a[a_m].std() / np.sqrt(a_m.sum()), a[b_m].std() / np.sqrt(b_m.sum())
        expect = np.where(hard == 1, mb, ma)
        disp = float(np.mean(((a - expect) / sgm)[good] ** 2))
        m3, s3 = pooled_z(a - expect, sgm, 3)
        z3 = m3 / s3
        hot = []
        zz = z3.copy()
        for _ in range(6):
            i = np.unravel_index(np.argmax(zz), zz.shape)
            if zz[i] < 5:
                break
            x, y = pix_to_stage(ext, *i)
            hot.append({"row": int(i[0]), "col": int(i[1]), "x_um": x, "y_um": y, "z_3x3": float(zz[i]),
                        "excess_counts_per_px": float(m3[i])})
            zz[max(0, i[0] - 3):i[0] + 4, max(0, i[1] - 3):i[1] + 4] = -np.inf
        name = f if isinstance(f, str) else str(f)
        mtab[name] = {"alpha_mean_per_px": ma, "alpha_se": sa, "beta_mean_per_px": mb, "beta_se": sb,
                      "beta_over_alpha": mb / ma if ma > 0 else np.nan, "diff_z": (mb - ma) / np.hypot(sa, sb),
                      "dispersion_chi2_per_px": disp, "hotspots_z3x3_gt5": hot}
        if name in ("Sn_L", "Fe_K", "Co_K", "Pb_M", "Mn_K", "S_K", "O_K", "Si_K", "Al_K", "C_K"):
            np.save(OUT / f"brass_minor_{name}_net.npy", a.astype(np.float32))
    res["minor_elements"] = mtab
    fig, axs = plt.subplots(2, 5, figsize=(20, 8.5))
    for ax, f in zip(axs.flat, ["Sn_L", "Fe_K", "Co_K", "Mn_K", "Pb_M", "S_K", "Si_K", "Al_K", "O_K", "C_K"]):
        a, sgm = minor[f]
        m3, s3 = pooled_z(a - np.where(hard == 1, mtab[f]["beta_mean_per_px"], mtab[f]["alpha_mean_per_px"]), sgm, 3)
        if f == "Sn_L":
            m3, s3 = pooled_z(a - mtab[f]["alpha_mean_per_px"], sgm, 3)
        im = imshow_stage(ax, m3 / s3, ext, cmap="RdBu_r", vmin=-6, vmax=6)
        ax.set_title(f"{f.replace('_', ' ')}: b/a = {mtab[f]['beta_over_alpha']:.2f}, z_ba = {mtab[f]['diff_z']:.1f}", fontsize=9)
        ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=axs, shrink=0.6, label="z of 3x3 mean (Sn: vs alpha level; others: vs own phase level)")
    fig.suptitle("Brass minor elements: 3x3-pooled net-count significance. Uniform = no structure; spots = particles")
    savefig(fig, "brass_minor_elements.png")

    # ---- line models used for ROI comparisons
    W_ = eds.WindowModel
    alsi = ["Al_K", "Si_K", eds.sum_family("Cu_L3", "Cu_L3"), eds.sum_family("Cu_L3", "Zn_L3"), eds.sum_family("Zn_L3", "Zn_L3")]
    kfams = [("Cu_K", eds.LINES["Cu_K_meas"]), ("Zn_K", eds.LINES["Zn_K_meas"])]
    lm_models = {
        "C K": (W_(["C_K"], (180, 420), 2), "C_K"),
        "O K": (W_(["O_K"], (340, 690), 3), "O_K"),
        "Cu L": (W_(["Cu_L3", "Cu_L2", "Zn_L3", "Zn_L2"], (650, 1300), 1), "Cu_L3"),
        "Zn L": (W_(["Cu_L3", "Cu_L2", "Zn_L3", "Zn_L2"], (650, 1300), 1), "Zn_L3"),
        "Al K": (W_(alsi, (1300, 2200), 2, (eds.EDGE_K["Si"],)), "Al_K"),
        "Si K": (W_(alsi, (1300, 2200), 2, (eds.EDGE_K["Si"],)), "Si_K"),
        "P K": (W_(["P_K", "S_K", "Pb_M"], (1900, 2750), 1), "P_K"),
        "S K": (W_(["P_K", "S_K", "Pb_M"], (1900, 2750), 1), "S_K"),
        "Pb M": (W_(["P_K", "S_K", "Pb_M"], (1900, 2750), 1), "Pb_M"),
        "Sn L": (W_(["Sn_L"], (3000, 4400), 2), "Sn_L"),
        "Mn K": (W_(["Mn_K", "Fe_K", "Co_K", "Ni_K", esc], (5200, 7800), 2), "Mn_K"),
        "Fe K": (W_(["Mn_K", "Fe_K", "Co_K", "Ni_K", esc], (5200, 7800), 2), "Fe_K"),
        "Co K": (W_(["Mn_K", "Fe_K", "Co_K", "Ni_K", esc], (5200, 7800), 2), "Co_K"),
        "Cu K": (W_(kfams, eds.BRASS_K_WINDOW, 2, (eds.EDGE_K["Cu"], eds.EDGE_K["Zn"])), "Cu_K"),
        "Zn K": (W_(kfams, eds.BRASS_K_WINDOW, 2, (eds.EDGE_K["Cu"], eds.EDGE_K["Zn"])), "Zn_K"),
    }
    line_E = {"C K": 277, "O K": 525, "Cu L": 928, "Zn L": 1012, "Al K": 1486, "Si K": 1740, "P K": 2014, "S K": 2308,
              "Pb M": 2342, "Sn L": 3444, "Mn K": 5899, "Fe K": 6401, "Co K": 6926, "Cu K": 8041, "Zn K": 8631}

    # ---- particles: every element hot spot, merged, with ROI-vs-annulus spectra
    spots = []
    for f, v in mtab.items():
        if f.startswith(("sum_", "escape")):
            continue
        for h in v["hotspots_z3x3_gt5"]:
            near = [q for q in spots if np.hypot(q["row"] - h["row"], q["col"] - h["col"]) <= 3]
            if near:
                near[0]["triggers"].append(f"{f} z={h['z_3x3']:.1f}")
            else:
                spots.append({"row": h["row"], "col": h["col"], "x_um": h["x_um"], "y_um": h["y_um"],
                              "triggers": [f"{f} z={h['z_3x3']:.1f}"]})
    rr_i, cc_i = np.indices((H, W))
    particles = []
    for q in spots:
        d = np.hypot(rr_i - q["row"], cc_i - q["col"])
        roi = d <= 1.5
        ref = (d >= 4) & (d <= 7) & good
        sa_, na_ = eds.roi_spectrum(cube, roi)
        sb_, nb_ = eds.roi_spectrum(cube, ref)
        cmp_ = eds.compare_rois(sa_, na_, sb_, nb_, E, lm_models, c)
        ce = eds.fit_free_peak(sa_, E, (1900, 2750), c, 2300, bg_order=1)
        ce2 = eds.fit_free_peak(sa_, E, (1870, 2200), c, 2010, bg_order=1, fixed_lines=["S_K", "Pb_M"])
        q["free_peak_1.87_2.2keV_(S,Pb fixed)"] = {"centroid_eV": ce2[0], "sigma_eV": ce2[1], "amp": ce2[2], "amp_sigma": ce2[3]}
        q.update({"roi_px": int(na_), "ref_px": int(nb_), "edge_of_field": bool(min(q["row"], q["col"], H - 1 - q["row"], W - 1 - q["col"]) < 2),
                  "excess_z": {r_["line"]: float(r_["diff_z"]) for r_ in cmp_},
                  "excess_per_px": {r_["line"]: float(r_["diff_per_px"]) for r_ in cmp_},
                  "zn_K_fraction_roi": float(np.mean(p["ratio"][roi])),
                  "free_peak_1.9_2.75keV": {"centroid_eV": ce[0], "sigma_eV": ce[1], "amp": ce[2], "amp_sigma": ce[3]}})
        particles.append(q)
    res["particles"] = particles

    # ---- beam/time drift (raster order = time)
    t_min = np.arange(H) * W * 0.5 / 60
    row_tot = p["total"].mean(axis=1)
    row_in = np.array(pp["inputRate"]).mean(axis=1)
    lin = stats.linregress(t_min, row_tot / row_tot.mean())
    res["drift"] = {"row_total_rel_sd": float(np.std(row_tot / row_tot.mean())),
                    "row_total_expected_poisson_rel_sd": float(1 / np.sqrt(row_tot.mean() * W)),
                    "row_total_rel_range": [float(row_tot.min() / row_tot.mean()), float(row_tot.max() / row_tot.mean())],
                    "total_trend_per_hour": float(lin.slope * 60), "total_trend_stderr_per_hour": float(lin.stderr * 60),
                    "corr_row_total_vs_row_inputRate": float(np.corrcoef(row_tot, row_in)[0, 1]),
                    "row_beta_fraction_corr_with_row_total": float(np.corrcoef(row_tot, post[..., 1].mean(axis=1))[0, 1])}
    # Duane-Hunt per 10-row block on this conductive sample = reference for the polymer charging test
    dhb = []
    for r0 in range(0, H, 10):
        m_ = np.zeros((H, W), bool)
        m_[r0:r0 + 10] = True
        sp_, _ = eds.roi_spectrum(cube, m_)
        e0_, se_ = eds.duane_hunt(sp_, c.offset + c.gain * E, float(c.sigma(15000.0)))
        dhb.append({"t_min": float(t_min[min(r0 + 4, H - 1)]), "E0_eV": e0_, "sigma_eV": se_})
    lin_dh = stats.linregress([b["t_min"] for b in dhb], [b["E0_eV"] for b in dhb])
    e0_all, se_all = eds.duane_hunt(spec, c.offset + c.gain * E, float(c.sigma(15000.0)))
    res["drift"].update({"duane_hunt_all_eV": e0_all, "duane_hunt_all_sigma_eV": se_all, "duane_hunt_blocks": dhb,
                         "duane_hunt_block_sd_eV": float(np.std([b["E0_eV"] for b in dhb], ddof=1)),
                         "duane_hunt_block_median_sigma_eV": float(np.median([b["sigma_eV"] for b in dhb])),
                         "duane_hunt_trend_eV_per_hour": float(lin_dh.slope * 60),
                         "duane_hunt_trend_stderr_eV_per_hour": float(lin_dh.stderr * 60)})

    # ---- inclusion / landmark
    reg = json.loads((s.root / "metadata" / "cross_modal_registration.json").read_text())
    lm = reg["eds6_to_sem5"]["predicted_landmark_eds_pixel_xy"]
    lab, nlab = ndi.label(anom)
    comps = []
    for i in range(1, nlab + 1):
        m = lab == i
        if m.sum() < 3:
            continue
        rr, cc_ = ndi.center_of_mass(m)
        x, y = pix_to_stage(ext, rr, cc_)
        elevated = {}
        for f in ("Pb_M", "S_K", "Mn_K", "Fe_K", "O_K", "Si_K", "Al_K", "Sn_L", "C_K"):
            a, sgm = minor[f]
            ref = mtab[f]["alpha_mean_per_px"]
            dil = ndi.binary_dilation(m, iterations=1)
            zval = (a[dil].mean() - ref) / np.sqrt((sgm[dil] ** 2).sum()) * dil.sum()
            elevated[f] = float(zval)
        comps.append({"label": i, "n_px": int(m.sum()), "row": float(rr), "col": float(cc_), "x_um": x, "y_um": y,
                      "dist_to_vendor_landmark_px": float(np.hypot(cc_ - lm["x"], rr - lm["y"])),
                      "total_counts_ratio_to_phase_median": float(p["total"][m].mean() / np.median(p["total"][good])),
                      "z_excess_in_dilated_region": elevated})
    inc_lab = min(comps, key=lambda d: d["dist_to_vendor_landmark_px"] - 0.05 * d["n_px"])["label"]
    inc = lab == inc_lab
    ring = ndi.binary_dilation(inc, iterations=5) & ~ndi.binary_dilation(inc, iterations=2) & good
    ring_alpha = ring & (post[..., 0] > 0.9)
    np.save(OUT / "brass_inclusion_mask.npy", inc)
    sa_, na_ = eds.roi_spectrum(cube, inc)
    sb_, nb_ = eds.roi_spectrum(cube, ring)
    sc_, nc_ = eds.roi_spectrum(cube, ring_alpha)
    cmp_ring = eds.compare_rois(sa_, na_, sb_, nb_, E, lm_models, c)
    cmp_alpha = eds.compare_rois(sa_, na_, sc_, nc_, E, lm_models, c)
    for r_ in cmp_ring + cmp_alpha:
        r_["energy_eV"] = line_E[r_["line"]]
    # continuum (peak-free bands) ratios vs energy
    bands = [(1150, 1400), (2500, 3300), (3800, 5600), (10300, 12000), (12000, 14500)]
    cont = []
    for lo, hi in bands:
        i0, i1 = np.searchsorted(E, [lo, hi])
        A, B = sa_[i0:i1].sum(), sb_[i0:i1].sum()
        rr_ = (A / na_) / (B / nb_)
        cont.append({"band_eV": [lo, hi], "ratio": rr_, "sigma": rr_ * np.sqrt(1 / A + 1 / B)})
    tot_ratio = (sa_.sum() / na_) / (sb_.sum() / nb_)
    inc_rows, inc_cols = np.nonzero(inc)
    x0_, y0_ = pix_to_stage(ext, inc_rows.min(), inc_cols.min())
    x1_, y1_ = pix_to_stage(ext, inc_rows.max(), inc_cols.max())
    # principal axes of the mask (size in um)
    yy, xx = np.nonzero(inc)
    cov = np.cov(np.vstack([xx, yy]) * PIX_UM)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    res["inclusion"] = {
        "vendor_landmark_stage_um": reg["eds6_to_sem5"]["feature_landmark_world_um"],
        "vendor_predicted_eds_pixel_xy": lm,
        "eds_mask_label": int(inc_lab), "n_px": int(inc.sum()), "area_um2": float(inc.sum() * PIX_UM ** 2),
        "centroid_stage_um": dict(zip(("x", "y"), pix_to_stage(ext, *ndi.center_of_mass(inc)))),
        "bbox_stage_um": {"x": [x0_, x1_], "y": [y0_, y1_]},
        "approx_length_width_um (4 sd of principal axes)": [float(4 * np.sqrt(ev[0])), float(4 * np.sqrt(ev[1]))],
        "offset_eds_minus_vendor_landmark_um": [pix_to_stage(ext, *ndi.center_of_mass(inc))[0] - reg["eds6_to_sem5"]["feature_landmark_world_um"]["x"],
                                                pix_to_stage(ext, *ndi.center_of_mass(inc))[1] - reg["eds6_to_sem5"]["feature_landmark_world_um"]["y"]],
        "ring_px": int(ring.sum()), "ring_alpha_px": int(ring_alpha.sum()),
        "ring_P_beta_mean": float(post[..., 1][ring].mean()),
        "zn_K_fraction_inclusion": float(np.mean(p["ratio"][inc])),
        "zn_K_fraction_inclusion_se": float(np.sqrt(np.sum(p["ratio_sigma"][inc] ** 2)) / inc.sum()),
        "zn_K_fraction_ring": float(np.mean(p["ratio"][ring])),
        "total_counts_ratio_incl_over_ring": tot_ratio,
        "line_ratios_vs_ring": cmp_ring, "line_ratios_vs_alpha_ring": cmp_alpha, "continuum_band_ratios": cont,
        "other_anomalies": [d for d in comps if d["label"] != inc_lab],
    }
    fig = plt.figure(figsize=(17, 10))
    r0, r1, c0, c1 = 0, 34, 18, 52
    sub_ext = (ext[0] + c0 * PIX_UM, ext[0] + (c1 - 1) * PIX_UM, ext[2] + r0 * PIX_UM, ext[2] + (r1 - 1) * PIX_UM)
    LK = Lnm.net["Cu_L"] / nm.net["Cu_K"]
    panels = [("total counts", p["total"]), ("Zn K fraction", p["ratio"]), ("Cu L / Cu K (absorption)", LK),
              ("Cu K net", nm.net["Cu_K"])]
    for i, (t, a) in enumerate(panels):
        ax = fig.add_axes([0.03 + i * 0.165, 0.55, 0.15, 0.38])
        imshow_stage(ax, a[r0:r1, c0:c1], sub_ext, cmap="viridis")
        ax.contour(np.linspace(sub_ext[0], sub_ext[1], c1 - c0), np.linspace(sub_ext[2], sub_ext[3], r1 - r0),
                   inc[r0:r1, c0:c1], [0.5], colors="r", linewidths=0.8)
        ax.contour(np.linspace(sub_ext[0], sub_ext[1], c1 - c0), np.linspace(sub_ext[2], sub_ext[3], r1 - r0),
                   ring[r0:r1, c0:c1], [0.5], colors="w", linewidths=0.5)
        ax.plot(reg["eds6_to_sem5"]["feature_landmark_world_um"]["x"], reg["eds6_to_sem5"]["feature_landmark_world_um"]["y"], "m+", ms=10)
        ax.set_title(t, fontsize=9)
        ax.tick_params(labelsize=7)
    se = s["main/se"]
    ax = fig.add_axes([0.03 + 4 * 0.165, 0.55, 0.15, 0.38])
    sx0, sx1, sy0, sy1 = se.extent
    ax.imshow(se.data, cmap="gray", extent=(sx0, sx1, sy1, sy0))
    ax.set_xlim(sub_ext[0], sub_ext[1])
    ax.set_ylim(sub_ext[3], sub_ext[2])
    ax.plot(reg["eds6_to_sem5"]["feature_landmark_world_um"]["x"], reg["eds6_to_sem5"]["feature_landmark_world_um"]["y"], "m+", ms=10)
    ax.set_title("SE, same stage window (nominal coords)", fontsize=9)
    ax.tick_params(labelsize=7)
    ax = fig.add_axes([0.05, 0.07, 0.42, 0.38])
    Et = c.offset + c.gain * E
    ax.semilogy(Et / 1000, ndi.uniform_filter1d(sa_ / na_, 3), color="tab:red", lw=0.8, label=f"inclusion ({na_} px)")
    ax.semilogy(Et / 1000, ndi.uniform_filter1d(sb_ / nb_, 3), color="k", lw=0.8, label=f"ring 1-2 um outside ({nb_} px)")
    ax.set_xlim(0.1, 11)
    ax.set_ylim(0.02, 400)
    ax.set_xlabel("energy (keV)")
    ax.set_ylabel("counts / bin / pixel")
    ax.legend(fontsize=8)
    ax.set_title("Mean pixel spectra")
    ax = fig.add_axes([0.55, 0.07, 0.42, 0.38])
    for r_ in cmp_ring:
        ax.errorbar(r_["energy_eV"] / 1000, r_["ratio"], yerr=r_["ratio_sigma"], fmt="o", color="tab:blue", ms=4)
        ax.annotate(r_["line"], (r_["energy_eV"] / 1000, r_["ratio"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    for b in cont:
        ax.errorbar(np.mean(b["band_eV"]) / 1000, b["ratio"], yerr=b["sigma"], xerr=np.ptp(b["band_eV"]) / 2000,
                    fmt="s", color="gray", ms=4)
    ax.axhline(tot_ratio, color="tab:red", ls=":", lw=0.8, label="total counts")
    ax.axhline(1, color="k", lw=0.5)
    ax.set_xscale("log")
    ax.set_ylim(0, 2.5)
    ax.set_xlabel("line / band energy (keV)")
    ax.set_ylabel("inclusion / ring (per pixel)")
    ax.set_title("Per-line ratio (blue) vs continuum bands (gray): soft X-rays lost = absorption")
    ax.legend(fontsize=8)
    savefig(fig, "brass_inclusion.png")

    # ---- topography / absorption: Cu L / Cu K within phase
    sLK = LK * np.sqrt((Lnm.sigma["Cu_L"] / Lnm.net["Cu_L"]) ** 2 + (nm.sigma["Cu_K"] / nm.net["Cu_K"]) ** 2)
    lk_med = np.array([np.median(LK[(hard == k) & good]) for k in range(2)])
    zLK = (LK - (post * lk_med).sum(axis=-1)) / sLK
    lk_disp = float(np.var(zLK[good]))
    lk_rob = float((1.4826 * np.median(np.abs(zLK[good] - np.median(zLK[good])))) ** 2)
    ztot = p["z_total"]
    poisson_sd_tot = float(np.sqrt(np.median(p["total"])))
    lk_struct = np.sqrt(max(np.var(LK[good & a_m]) - np.median(sLK[good & a_m]) ** 2, 0)) / lk_med[0]
    res["topography"] = {
        "total_counts_robust_sd": float(p["total_robust_sd"]), "total_counts_poisson_sd": poisson_sd_tot,
        "total_counts_excess_sd_rel": float(np.sqrt(max(p["total_robust_sd"] ** 2 - poisson_sd_tot ** 2, 0)) / np.median(p["total"])),
        "total_counts_phase_medians": np.atleast_1d(p["total_median"]).tolist(),
        "anomalous_pixel_fraction_eps": float(p["eps_anom"]), "n_pixels_p_anom_gt_0.5": int((~good).sum()),
        "CuL_over_CuK_phase_medians": lk_med.tolist(),
        "CuL_over_CuK_z_variance_excl_anomalies": lk_disp, "CuL_over_CuK_z_robust_variance": lk_rob,
        "CuL_over_CuK_intrinsic_rel_sd_alpha": float(lk_struct),
        "corr_zLK_ztotal_excl_anomalies": float(np.corrcoef(zLK[good], ztot[good])[0, 1]),
        "frac_pixels_zLK_lt_minus3_excl_anomalies": float((zLK[good] < -3).mean()),
        "inclusion_mean_zLK": float(zLK[inc].mean()),
    }
    fig, axs = plt.subplots(1, 4, figsize=(20, 5))
    im = imshow_stage(axs[0], ztot, ext, cmap="RdBu_r", vmin=-6, vmax=6)
    fig.colorbar(im, ax=axs[0], shrink=0.8)
    axs[0].set_title("total counts: z vs phase median")
    im = imshow_stage(axs[1], zLK, ext, cmap="RdBu_r", vmin=-5, vmax=5)
    fig.colorbar(im, ax=axs[1], shrink=0.8)
    axs[1].set_title("Cu L / Cu K: z vs phase median\n(low = soft X-rays absorbed on the way out)")
    zz = zLK[good]
    axs[2].hist(zz, 120, range=(-8, 8), density=True, color="gray", label="data (non-anomalous px)")
    xg = np.linspace(-8, 8, 300)
    axs[2].plot(xg, stats.norm.pdf(xg), "r", label="N(0,1): Poisson only")
    axs[2].set_yscale("log")
    axs[2].set_ylim(1e-4, 1)
    axs[2].legend(fontsize=8)
    axs[2].set_title(f"Cu L/K z: var {lk_disp:.2f} (robust {lk_rob:.2f})")
    sx0, sx1, sy0, sy1 = se.extent
    axs[3].imshow(se.data, cmap="gray", extent=(sx0, sx1, sy1, sy0))
    axs[3].contour(np.linspace(ext[0], ext[1], W), np.linspace(ext[2], ext[3], H), (zLK < -3).astype(float), [0.5],
                   colors="r", linewidths=0.6)
    axs[3].set_xlim(ext[0], ext[1])
    axs[3].set_ylim(ext[3], ext[2])
    axs[3].set_title("SE with Cu L/K z<-3 contours (nominal stage coords;\nEDS-SE offset ~3 um not corrected)")
    savefig(fig, "brass_topography_absorption.png")

    # ---- maps / vendor / phases figure
    fig, axs = plt.subplots(2, 4, figsize=(20, 9.5))
    for ax, (t, a, cm) in zip(axs[0], [("Cu K net counts", nm.net["Cu_K"], "viridis"), ("Zn K net counts", nm.net["Zn_K"], "viridis"),
                                       ("Zn K fraction Zn/(Cu+Zn)", p["ratio"], "viridis"),
                                       ("1-sigma of Zn fraction", p["ratio_sigma"], "magma")]):
        im = imshow_stage(ax, a, ext, cmap=cm)
        fig.colorbar(im, ax=ax, shrink=0.75)
        ax.set_title(t)
    im = imshow_stage(axs[1, 0], vfrac, ext, cmap="viridis")
    fig.colorbar(im, ax=axs[1, 0], shrink=0.75)
    axs[1, 0].set_title("vendor Zn/(Cu+Zn) (L-line based)")
    axs[1, 1].scatter(vcu[good], Lnm.net["Cu_L"][good], s=1, alpha=0.3, label=f"Cu L (r={res['vendor_comparison']['corr_vendorCu_vs_CuL_net']:.2f})")
    axs[1, 1].scatter(vcu[good], nm.net["Cu_K"][good] * 4.4, s=1, alpha=0.3, label=f"Cu K x4.4 (r={res['vendor_comparison']['corr_vendorCu_vs_CuK_net']:.2f})")
    axs[1, 1].set_xlabel("vendor Cu map value")
    axs[1, 1].set_ylabel("net counts")
    axs[1, 1].legend(fontsize=8, markerscale=8)
    axs[1, 1].set_title("vendor Cu map tracks Cu L, not Cu K")
    x = p["ratio"][good]
    axs[1, 2].hist(x, 150, density=True, color="lightgray", label="per-pixel Zn K fraction")
    xg = np.linspace(x.min(), x.max(), 400)
    s_typ = sig1
    tot = 0
    for k, col in zip(range(2), ("tab:blue", "tab:red")):
        conv = pm2.weights[k] * stats.norm.pdf(xg, pm2.means[k], np.hypot(pm2.sds[k], s_typ))
        tot = tot + conv
        axs[1, 2].plot(xg, conv, color=col, lw=1, label=f"{'alpha' if k == 0 else 'beta'}: {pm2.means[k]:.3f}, intrinsic sd {pm2.sds[k]:.3f}")
        axs[1, 2].plot(xg, pm2.weights[k] * stats.norm.pdf(xg, pm2.means[k], pm2.sds[k]) * 0.15, color=col, ls=":", lw=1)
    axs[1, 2].plot(xg, tot, "k", lw=0.8)
    axs[1, 2].legend(fontsize=7)
    axs[1, 2].set_title(f"bimodal: dBIC(1-2) = {pm1.bic - pm2.bic:.0f}; separation {delta / sig1:.1f} sigma/px")
    im = imshow_stage(axs[1, 3], post[..., 1], ext, cmap="coolwarm", vmin=0, vmax=1)
    fig.colorbar(im, ax=axs[1, 3], shrink=0.75)
    axs[1, 3].contour(np.linspace(ext[0], ext[1], W), np.linspace(ext[2], ext[3], H), (~good).astype(float), [0.5], colors="k", linewidths=0.6)
    axs[1, 3].set_title("P(beta) per pixel (black: anomalous low yield)")
    savefig(fig, "brass_maps_phases.png")

    # ---- classification output
    cl = eds._classify_brass(s)
    files = cl.save(OUT, "brass_eds_class")
    res["classification"] = {**files, "legend": cl.legend, "class_pixel_counts": [int((cl.labels == i).sum()) for i in range(len(cl.legend))],
                             "evidence": cl.evidence}
    res["runtime_s"] = time.time() - t0
    return res


# =============================================================================================
# POLYMER
# =============================================================================================
VENDOR_LINES = {"N": ("N_K", 392.4), "Ne": ("Ne_K", 848.6), "Mg": ("Mg_K", 1253.7), "Al": ("Al_K", 1486.4),
                "Si": ("Si_K", 1739.6), "Sc": ("Sc_K", 4091.7), "Fe": ("Fe_K", 6400.8), "Co": ("Co_K", 6925.8),
                "Ni": ("Ni_K", 7474.6), "Zn": ("Zn_K", 8629.4), "Rh": ("Rh_L", 2696.8), "Xe": ("Xe_L", 4109.6)}


def null_maps(mean_spec_window, P, A, n_sim, H, W, rng):
    """Pure-Poisson null: every pixel draws from the same mean spectrum; returns list of net maps (first family)."""
    out = []
    for _ in range(n_sim):
        Y = rng.poisson(mean_spec_window, size=(H * W, len(mean_spec_window))).astype(float)
        out.append((Y @ P[0]).reshape(H, W))
    return out


def run_polymer():
    t0 = time.time()
    s = load_sample("polymer")
    p = eds._polymer_pipeline(s)
    cube, E, c, ext, spec = p["cube"], p["energy"], p["calib"], p["extent"], p["spec"]
    H, W = cube.shape[:2]
    det = p["cal_details"]
    res = {"calibration": c.as_dict(), "si_kb_over_ka_measured": det["si_kb_over_ka"],
           "si_tail_over_ka": det["si_tail_over_ka"], "si_fit_chi2_red": det["si_fit_chi2_red"],
           "total_counts": float(spec.sum()), "counts_per_pixel_mean": float(spec.sum() / (H * W))}
    resp = p["si_resp"]
    Wm = eds.WindowModel
    si_fam = ("Si_K(resp)", resp)
    s_sisi = eds.sum_family("Si_K", "Si_K")
    s_sic = ("sum Si+C (2017)", [("s", 1739.6 + 277.0, 1.0)])
    s_sio = ("sum Si+O (2265)", [("s", 1739.6 + 524.9, 1.0)])
    s_sikb = ("sum SiKa+SiKb (3577)", [("s", 1739.6 + 1837.0, 1.0)])
    wins = {
        "C K": (Wm(["C_K"], (180, 420), 2), ["C_K"]),
        "N/O K": (Wm(["N_K", "O_K"], (330, 690), 3), ["N_K", "O_K"]),
        "Ne/Na/Mg K": (Wm(["Ne_K", "Na_K", "Mg_K"], (700, 1380), 2), ["Ne_K", "Na_K", "Mg_K"]),
        "Si K (+Al)": (Wm([si_fam, "Al_K"], (1250, 2150), 2, (eds.EDGE_K["Si"],)), ["Si_K(resp)", "Al_K"]),
        # P K (2013.7) and the Si+C pile-up (2017) are 3 eV apart: fitted as one line (P_K template), see below
        "P/S/Cl/Rh + Si pile-up": (Wm(["P_K", s_sio, "S_K", "Cl_K", "Rh_L"], (1950, 3200), 2),
                                   ["P_K", s_sio[0], "S_K", "Cl_K", "Rh_L"]),
        "Si sum peaks / K / Ca / Sc / Xe / Ti": (Wm([s_sisi, s_sikb, "K_K", "Ca_K", "Sc_K", "Xe_L", "Ti_K"], (3150, 5100), 2),
                                                 [s_sisi, s_sikb[0], "K_K", "Ca_K", "Sc_K", "Xe_L", "Ti_K"]),
        "Fe/Co/Ni/Cu/Zn K": (Wm(["Fe_K", "Co_K", "Ni_K", "Cu_K", "Zn_K"], (5800, 10000), 2),
                             ["Fe_K", "Co_K", "Ni_K", "Cu_K", "Zn_K"]),
    }
    rows, fits = [], {}
    for wname, (wm, rep) in wins.items():
        fr, _ = eds.fit_window(spec, E, wm, c)
        fits[wname] = fr
        for f in rep:
            a, sg = fr.amp(f)
            rows.append({"window": wname, "family": f, "net_counts": a, "sigma": sg, "z": a / sg,
                         "counts_per_pixel": a / (H * W), "window_chi2_red": fr.chi2_red})
    res["peak_fits"] = rows
    # P K vs Si+C pile-up degeneracy: fit each alone
    alt = {}
    for lab_, fams in (("P_K only", ["P_K"]), ("Si+C sum only", [s_sic])):
        fr, _ = eds.fit_window(spec, E, Wm(fams + [s_sio, "S_K", "Cl_K", "Rh_L"], (1950, 3200), 2), c)
        alt[lab_] = {"amp": fr.amp(fams[0] if isinstance(fams[0], str) else fams[0][0]), "chi2_red": fr.chi2_red}
    fc = []
    for win_, bo_ in (((1950, 2300), 2), ((1960, 2250), 1), ((1950, 2600), 2), ((1950, 3200), 3)):
        ce = eds.fit_free_peak(spec, E, win_, c, 2013, bg_order=bo_, fixed_lines=[s_sio, "S_K"])
        fc.append({"window_eV": list(win_), "bg_order": bo_, "centroid_eV": ce[0], "sigma_eV": ce[1],
                   "amp": ce[2], "amp_sigma": ce[3], "chi2_red": ce[4]})
    alt["free_centroid_fits"] = fc
    alt["reference_eV"] = {"P_Ka": eds.LINES["P_K"][0][1], "Si_Ka+C_K pile-up": 1739.6 + 277.0}
    # expected Si+C pile-up from the measured Si+Si sum peak: N(A+B) / N(A+A) = 2 R_B / R_A (same rejection)
    n_sisi = [r for r in rows if r["family"] == s_sisi][0]["net_counts"]
    n_si = [r for r in rows if r["family"] == "Si_K(resp)"][0]["net_counts"]
    n_c = [r for r in rows if r["family"] == "C_K"][0]["net_counts"]
    alt["expected_SiC_pileup_counts_from_SiSi"] = float(n_sisi * 2 * n_c / n_si)
    alt["P_only_over_Si_counts"] = float(alt["P_K only"]["amp"][0] / n_si)
    res["peak_2keV_identity"] = alt
    # Al under the Si tail: model dependence
    al = {}
    for beta in (30.0, 60.0, 100.0):
        fr, _ = eds.fit_window(spec, E, Wm(eds._si_families(beta) + ["Al_K"], (1250, 2150), 2, (eds.EDGE_K["Si"],)), c)
        al[f"tail_beta_{beta:.0f}eV"] = {"Al_net": fr.amp("Al_K")[0], "Al_sigma": fr.amp("Al_K")[1], "chi2_red": fr.chi2_red}
    res["Al_model_dependence"] = al
    si_total = [r for r in rows if r["family"] == "Si_K(resp)"][0]["net_counts"]
    sisi = [r for r in rows if r["family"] == s_sisi][0]["net_counts"]
    res["si_pileup_fraction"] = sisi / si_total

    # ---- vendor maps verdict
    vend = {}
    si_net = p["si"].net["Si_K"]
    tot = eds.total_counts(cube)
    for el, (fam, e_l) in VENDOR_LINES.items():
        v = s[f"fine/eds_{el}"].data.astype(float)
        z_det = [r["z"] for r in rows if r["family"] in (fam, "Si_K(resp)" if el == "Si" else fam)]
        vend[el] = {"line": fam, "line_eV": e_l, "cube_detection_z": z_det[0] if z_det else None,
                    "corr_with_Si_net": float(np.corrcoef(v.ravel(), si_net.ravel())[0, 1]),
                    "corr_with_total_counts": float(np.corrcoef(v.ravel(), tot.ravel())[0, 1]),
                    "corr_with_raw_counts_own_line_pm60eV": float(np.corrcoef(v.ravel(), eds.window_sum(cube, E, e_l - 60, e_l + 60).ravel())[0, 1]),
                    "vendor_mean_over_Al_map_mean": None,
                    "vendor_mean": f"{v.mean():.3e}", "vendor_mean_f": float(v.mean()), "vendor_cv": float(v.std() / v.mean()) if v.mean() > 0 else None,
                    "frac_zero": float((v == 0).mean())}
    for el in vend:
        vend[el]["vendor_mean_over_Al_map_mean"] = vend[el]["vendor_mean_f"] / vend["Al"]["vendor_mean_f"]
    for el in vend:
        vend[el].pop("vendor_mean_f")
    res["vendor_maps"] = vend

    # ---- maps, SNR, ratio
    C, sC = p["c"].net["C_K"], p["c"].sigma["C_K"]
    O, sO = p["o"].net["O_K"], p["o"].sigma["O_K"]
    Si, sSi = si_net, p["si"].sigma["Si_K"]
    ratio = C / Si
    sratio = np.abs(ratio) * np.sqrt((sC / np.where(C == 0, np.nan, C)) ** 2 + (sSi / Si) ** 2)
    sratio_abs = np.sqrt((sC / Si) ** 2 + (C * sSi / Si ** 2) ** 2)
    pool = {}
    for n in (1, 3, 5, 9):
        Cn = ndi.uniform_filter(C, n) * n * n
        sCn = np.sqrt(ndi.uniform_filter(sC ** 2, n) * n * n)
        Sin = ndi.uniform_filter(Si, n) * n * n
        sSin = np.sqrt(ndi.uniform_filter(sSi ** 2, n) * n * n)
        pool[f"{n}x{n} ({n * PIX_UM:.1f} um)"] = {"C_snr_median": float(np.median(Cn / sCn)),
                                                  "Si_rel_sigma_median": float(np.median(sSin / Sin)),
                                                  "C_over_Si_rel_sigma_median": float(np.median(np.sqrt((sCn / Cn) ** 2 + (sSin / Sin) ** 2)))}
    res["maps"] = {"C_K_net_mean_per_px": float(C.mean()), "C_K_sigma_median": float(np.median(sC)),
                   "C_K_snr_per_px_median": float(np.median(C / sC)), "O_K_net_mean_per_px": float(O.mean()),
                   "O_K_sigma_median": float(np.median(sO)), "Si_K_net_mean_per_px": float(Si.mean()),
                   "Si_K_rel_sigma_median": float(np.median(sSi / Si)),
                   "C_over_Si_mean": float(C.sum() / Si.sum()), "C_over_Si_abs_sigma_per_px_median": float(np.median(sratio_abs)),
                   "pooling": pool}
    for k, a in (("si_k_net", Si), ("si_k_sigma", sSi), ("c_k_net", C), ("c_k_sigma", sC), ("o_k_net", O), ("o_k_sigma", sO),
                 ("c_over_si", ratio), ("c_over_si_sigma", sratio_abs)):
        np.save(OUT / f"polymer_{k}.npy", a.astype(np.float32))

    # ---- drift / charging
    d = s.root / "fine_area" / "EDS"
    meta = {k: np.load(d / f"eds_{k}.npy") for k in ("inputRate", "outputRate", "liveTime", "realTime")}
    dead = 1 - meta["outputRate"] / meta["inputRate"]
    hi = p["cont_hi"]
    rowSi, rowHi, rowC = Si.mean(axis=1), hi.mean(axis=1), C.mean(axis=1)
    rowIn = meta["inputRate"].mean(axis=1)
    rs = Si / hi
    t_min = np.arange(H) * W * 0.5 / 60
    dh = []
    for r in range(0, H, 10):
        sp, _ = eds.roi_spectrum(cube, np.pad(np.ones((min(10, H - r), W), bool), ((r, H - r - min(10, H - r)), (0, 0))))
        e0, se0 = eds.duane_hunt(sp, c.offset + c.gain * E, float(c.sigma(15000.0)))
        dh.append({"rows": [r, r + 9], "t_min": float(t_min[r + 4] if r + 4 < H else t_min[-1]), "E0_eV": e0, "sigma_eV": se0})
    e0_all, se0_all = eds.duane_hunt(spec, c.offset + c.gain * E, float(c.sigma(15000.0)))
    lin_dh = stats.linregress([b["t_min"] for b in dh], [b["E0_eV"] for b in dh])
    lin = stats.linregress(t_min, rowSi / rowSi.mean())
    lin_r = stats.linregress(t_min, (rowSi / rowHi) / (rowSi / rowHi).mean())
    rowSi_sigma = float(np.sqrt((sSi ** 2).sum(axis=1)).mean() / W / rowSi.mean())
    res["drift"] = {
        "acquisition_min": float(H * W * 0.5 / 60),
        "input_rate_cps": {"median": float(np.median(meta["inputRate"])), "p1_p99": np.percentile(meta["inputRate"], [1, 99]).tolist()},
        "dead_time_frac": {"median": float(np.median(dead)), "range": [float(dead.min()), float(dead.max())]},
        "live_time_s": {"min": float(meta["liveTime"].min()), "max": float(meta["liveTime"].max())},
        "row_mean_Si_rel_range": [float(rowSi.min() / rowSi.mean()), float(rowSi.max() / rowSi.mean())],
        "row_mean_Si_rel_sd": float(np.std(rowSi / rowSi.mean())), "row_mean_Si_expected_poisson_rel_sd": rowSi_sigma,
        "row_mean_Si_over_cont_rel_sd": float(np.std((rowSi / rowHi) / (rowSi / rowHi).mean())),
        "row_mean_cont_rel_sd": float(np.std(rowHi / rowHi.mean())),
        "row_mean_cont_expected_poisson_rel_sd": float(1 / np.sqrt(rowHi.mean() * W)),
        "corr_rowSi_rowCont": float(np.corrcoef(rowSi, rowHi)[0, 1]),
        "corr_rowSi_rowInputRate": float(np.corrcoef(rowSi, rowIn)[0, 1]),
        "Si_trend_per_hour": float(lin.slope * 60), "Si_trend_stderr_per_hour": float(lin.stderr * 60),
        "Si_over_cont_trend_per_hour": float(lin_r.slope * 60), "Si_over_cont_trend_stderr_per_hour": float(lin_r.stderr * 60),
        "duane_hunt_all_eV": e0_all, "duane_hunt_all_sigma_eV": se0_all, "duane_hunt_blocks": dh,
        "duane_hunt_block_spread_eV": float(np.std([b["E0_eV"] for b in dh], ddof=1)),
        "duane_hunt_block_median_sigma_eV": float(np.median([b["sigma_eV"] for b in dh])),
        "duane_hunt_trend_eV_per_hour": float(lin_dh.slope * 60), "duane_hunt_trend_stderr_eV_per_hour": float(lin_dh.stderr * 60),
        "duane_hunt_note": "resolution-convolved Kramers fit 12.5-15.7 keV; polymer gain fixed at 1 (Si-only calibration) so the absolute value is uncertain; block-to-block change is the charging test",
    }
    fig, axs = plt.subplots(2, 2, figsize=(15, 8))
    axs[0, 0].plot(np.arange(H * W) * 0.5 / 60, meta["inputRate"].ravel(), lw=0.2, color="gray")
    axs[0, 0].plot(t_min, rowIn, color="k", lw=1.2, label="row mean")
    axs[0, 0].set_xlabel("time (min, raster order)")
    axs[0, 0].set_ylabel("input rate (cps)")
    ax2 = axs[0, 0].twinx()
    ax2.plot(t_min, dead.mean(axis=1) * 100, color="tab:red", lw=1)
    ax2.set_ylabel("dead time %", color="tab:red")
    axs[0, 0].legend(fontsize=8)
    axs[0, 1].plot(t_min, rowSi / rowSi.mean(), label="Si K net (row mean)")
    axs[0, 1].plot(t_min, rowHi / rowHi.mean(), label="continuum 4-12 keV")
    axs[0, 1].plot(t_min, (rowSi / rowHi) / (rowSi / rowHi).mean(), label="Si K / continuum")
    axs[0, 1].fill_between(t_min, 1 - rowSi_sigma, 1 + rowSi_sigma, color="tab:blue", alpha=0.2, label="Si row Poisson 1 sd")
    axs[0, 1].set_xlabel("time (min)")
    axs[0, 1].set_ylabel("relative to mean")
    axs[0, 1].legend(fontsize=8)
    axs[1, 0].errorbar([b["t_min"] for b in dh], [b["E0_eV"] / 1000 for b in dh], yerr=[b["sigma_eV"] / 1000 for b in dh], fmt="o")
    axs[1, 0].set_xlabel("time (min)")
    axs[1, 0].set_ylabel("Duane-Hunt limit (keV)")
    axs[1, 0].set_title(f"Duane-Hunt per 10-row block: trend {lin_dh.slope * 60:+.0f} +- {lin_dh.stderr * 60:.0f} eV/h (charging would lower it)", fontsize=10)
    axs[1, 1].plot(t_min, rowC / rowC.mean(), label="C K row mean")
    axs[1, 1].set_xlabel("time (min)")
    axs[1, 1].legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "polymer_drift_charging.png")

    # ---- spatial structure vs Poisson null
    rng = np.random.default_rng(0)
    struct = {}
    sp_maps = {"Si_K": (p["si"], "Si_K"), "C_K": (p["c"], "C_K"), "O_K": (p["o"], "O_K")}
    acf_plot = {}
    for key, (nmo, fam) in sp_maps.items():
        net, sg = nmo.net[fam], nmo.sigma[fam]
        A_, sel, _ = eds.design(E, nmo.model, c)
        i0 = np.flatnonzero(sel)[0]
        i1 = np.flatnonzero(sel)[-1] + 1
        mean_win = spec[i0:i1] / (H * W)
        nulls = null_maps(mean_win, nmo.P, A_, 20, H, W, rng)
        z_raw = (net - net.mean()) / sg
        z_det = eds.standardized(net, sg, detrend_rows=True)
        stats_ = {"variance_ratio_raw": float(np.var(net) / np.mean(sg ** 2)),
                  "variance_ratio_row_detrended": float(np.var(net - net.mean(axis=1, keepdims=True)) / np.mean(sg ** 2)),
                  "morans_I_raw": eds.morans_i(z_raw), "morans_I_row_detrended": eds.morans_i(z_det)}
        nI = [eds.morans_i((m - m.mean()) / sg) for m in nulls]
        nV = [float(np.var(m) / np.mean(sg ** 2)) for m in nulls]
        stats_["null_morans_I_mean_sd"] = [float(np.mean(nI)), float(np.std(nI))]
        stats_["null_variance_ratio_mean_sd"] = [float(np.mean(nV)), float(np.std(nV))]
        lags, acf = eds.autocorrelation(z_det, 10)
        nacf = np.array([eds.autocorrelation((m - m.mean(axis=1, keepdims=True)) / sg, 10)[1] for m in nulls[:10]])
        stats_["acf_row_detrended_lags1_5"] = acf[1:6].tolist()
        stats_["null_acf_sd_lag1"] = float(nacf[:, 1].std())
        stats_["null_acf_95pct_band_lags1_5"] = np.percentile(np.abs(nacf[:, 1:6]), 95, axis=0).tolist()
        # direction: x = fast scan (neighbors 0.5 s apart: beam-current flicker), y = 45 s apart
        def lag1(z):
            return (float(np.corrcoef(z[:, :-1].ravel(), z[:, 1:].ravel())[0, 1]),
                    float(np.corrcoef(z[:-1].ravel(), z[1:].ravel())[0, 1]))
        keep = np.abs(z_det) < 4
        zc = np.where(keep, z_det, 0.0)
        stats_["lag1_corr_x_fast_scan"], stats_["lag1_corr_y_slow_scan"] = lag1(zc)
        nl = np.array([lag1((m - m.mean(axis=1, keepdims=True)) / sg) for m in nulls])
        stats_["null_lag1_corr_x_y_sd"] = nl.std(axis=0).tolist()
        netd = net - np.median(net, axis=1, keepdims=True)
        stats_["variance_ratio_row_detrended_excl_abs_z_gt4"] = float(np.var(netd[keep]) / np.mean(sg[keep] ** 2))
        stats_["n_excluded_abs_z_gt4"] = int((~keep).sum())
        struct[key] = stats_
        acf_plot[key] = (lags, acf, nacf)
    res["spatial_structure"] = struct
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (key, (lags, acf, nacf)) in zip(axs, acf_plot.items()):
        ax.plot(lags[1:], acf[1:], "o-", label="data (row-detrended z)")
        ax.fill_between(lags[1:], np.percentile(nacf[:, 1:], 2.5, axis=0), np.percentile(nacf[:, 1:], 97.5, axis=0),
                        color="gray", alpha=0.4, label="pure Poisson null, 95 %")
        ax.axhline(0, color="k", lw=0.5)
        st_ = struct[key]
        ax.set_title(f"{key}: Moran I {st_['morans_I_row_detrended']:.3f} (null {st_['null_morans_I_mean_sd'][0]:.3f}+-{st_['null_morans_I_mean_sd'][1]:.3f})\n"
                     f"var ratio {st_['variance_ratio_row_detrended']:.3f} (null {st_['null_variance_ratio_mean_sd'][0]:.3f}+-{st_['null_variance_ratio_mean_sd'][1]:.3f})",
                     fontsize=10)
        ax.set_xlabel("lag (pixels of 0.45 um)")
        ax.legend(fontsize=8)
    savefig(fig, "polymer_autocorrelation.png")

    # ---- physics: thickness sensitivity and PS/LDPE carbon contrast
    rel_si = float(np.median(sSi / Si))
    toa = 35.0
    sin_t = np.sin(np.radians(toa))
    # linear attenuation (1/cm) from xraydb.material_mu: PS C8H8 1.05 g/cm3, LDPE C2H4 0.92 g/cm3
    mu = {"PS": {"SiKa": 441.6, "CK": 2596.3}, "LDPE": {"SiKa": 359.2, "CK": 2141.6}}
    # Bethe stopping (keV/cm) at 15 keV; Z/A and mean excitation energy J (PS 68.7 eV, polyethylene 57.4 eV)
    stop = {"PS": 7.85e4 * (56 / 104.15) * 1.05 / 15.0 * np.log(1.166 * 15.0 / 0.0687),
            "LDPE": 7.85e4 * (16 / 28.05) * 0.92 / 15.0 * np.log(1.166 * 15.0 / 0.0574)}
    dlnI_dE = 1.67 / (15.0 - 1.839)          # Si K generation ~ (U-1)^1.67
    dln = {k: mu[k]["SiKa"] * 1e-4 / sin_t + dlnI_dE * stop[k] * 1e-4 for k in mu}   # d ln(Si K) / d t, per um
    rho_c = {"PS": 1.05 * 0.923, "LDPE": 0.92 * 0.856}
    c_thin = rho_c["PS"] / rho_c["LDPE"] - 1                                         # C areal density, equal thickness
    c_thick = (rho_c["PS"] / mu["PS"]["CK"]) / (rho_c["LDPE"] / mu["LDPE"]["CK"]) - 1  # absorption-limited (thick film)
    c_rel_sigma = float(np.median(sC) / C.mean())
    st_si = struct["Si_K"]
    excess = st_si["variance_ratio_row_detrended_excl_abs_z_gt4"] - st_si["null_variance_ratio_mean_sd"][0]
    excess_ub = excess + 2 * st_si["null_variance_ratio_mean_sd"][1]
    a_mod = 0.5 * abs(dln["PS"] - dln["LDPE"])    # +- modulation per um of film for a 50/50 binary pattern
    ko = lambda A, Z, rho, E0=15.0: 0.0276 * A * E0 ** 1.67 / (Z ** 0.89 * rho)
    res["physics"] = {
        "kanaya_okayama_range_um": {"PS": ko(0.923 * 12.011 + 0.077 * 1.008, 0.923 * 6 + 0.077 * 1, 1.05),
                                    "LDPE": ko(0.856 * 12.011 + 0.144 * 1.008, 0.856 * 6 + 0.144 * 1, 0.92),
                                    "Si": ko(28.086, 14, 2.33)},
        "mu_per_cm": mu, "stopping_keV_per_um": {k: v * 1e-4 for k, v in stop.items()},
        "carbon_mass_per_volume_g_cm3": rho_c,
        "C_K_contrast_PS_vs_LDPE_thin_film_equal_thickness": c_thin,
        "C_K_contrast_PS_vs_LDPE_thick_absorption_limited": c_thick,
        "C_K_rel_sigma_per_px": c_rel_sigma,
        "pixels_to_pool_for_2sigma_C_contrast_thin": float((2 * c_rel_sigma / c_thin) ** 2),
        "pixels_to_pool_for_2sigma_C_contrast_thick": float((2 * c_rel_sigma / abs(c_thick)) ** 2),
        "si_rel_sigma_per_px": rel_si,
        "assumed_take_off_angle_deg": toa,
        "dlnSi_dt_per_um": dln,
        "thickness_1sigma_per_px_nm_PS": float(rel_si / dln["PS"] * 1000),
        "SiK_PS_vs_LDPE_difference_per_um_film": float(dln["PS"] - dln["LDPE"]),
        "Si_excess_variance_ratio_obs": float(excess), "Si_excess_variance_ratio_2sigma_upper": float(excess_ub),
        "Si_excess_rms_rel": float(np.sqrt(max(excess, 0)) * rel_si),
        "Si_excess_rms_equiv_PS_nm": float(np.sqrt(max(excess, 0)) * rel_si / dln["PS"] * 1000),
        "max_film_thickness_um_for_hidden_5050_domains": float(np.sqrt(max(excess_ub, 0)) * rel_si / a_mod),
        "note": "thin-film estimate: Si K loss = film absorption of Si Ka on an assumed 35 deg take-off path + "
                "overvoltage loss from Bethe stopping; ignores beam spread, BSE re-entry and the real take-off angle. "
                "The thickness bound assumes PS and LDPE domains of equal thickness, 50/50, larger than the Si-K "
                "generation footprint (~KO range in Si) - order-of-magnitude only",
    }

    # ---- classification
    cl = eds._classify_polymer(s)
    files = cl.save(OUT, "polymer_eds_class")
    res["classification"] = {**files, "legend": cl.legend, "class_pixel_counts": [int((cl.labels == i).sum()) for i in range(len(cl.legend))],
                             "evidence": cl.evidence}
    zr = cl.maps["si_z_rowdetrended"]
    lab, nl = ndi.label(cl.labels == 1)
    spots = []
    for i in range(1, nl + 1):
        m = lab == i
        rr, cc_ = ndi.center_of_mass(m)
        x, y = pix_to_stage(ext, rr, cc_)
        spots.append({"n_px": int(m.sum()), "row": float(rr), "col": float(cc_), "x_um": x, "y_um": y, "min_z": float(zr[m].min()),
                      "Si_deficit_rel": float(1 - Si[m].mean() / np.median(Si)),
                      "equiv_extra_PS_um_approx": float((1 - Si[m].mean() / np.median(Si)) / dln["PS"])})
    res["classification"]["si_deficit_spots"] = sorted(spots, key=lambda d: d["min_z"])[:15]

    # ---- do Si-K deficits sit on SE-visible features? scan an SE->EDS shift (stage um)
    se15 = s["fine/sem_se_15kV"]
    se_px = abs(se15.extent[1] - se15.extent[0]) / (se15.shape[1] - 1)
    se_s = ndi.gaussian_filter(se15.data.astype(float), PIX_UM / se_px / 2.355)   # ~ EDS pixel footprint
    dst = cl.to_channel("si_z", zr)
    zc_ = np.clip(np.nan_to_num(zr), -6, 6)
    shifts = np.arange(-6.0, 6.01, 0.5)
    cm_ = np.full((len(shifts), len(shifts)), np.nan)
    for iy, dy in enumerate(shifts):
        for ix, dx in enumerate(shifts):
            se_on = resample(se15, dst, shift_um=(dx, dy), order=1, data=se_s)
            ok = np.isfinite(se_on)
            if ok.mean() > 0.6:
                cm_[iy, ix] = np.corrcoef(se_on[ok], zc_[ok])[0, 1]
    iy, ix = np.unravel_index(np.nanargmin(cm_), cm_.shape)
    far = np.hypot(*np.meshgrid(shifts - shifts[ix], shifts - shifts[iy])) > 3
    res["si_deficit_vs_SE"] = {
        "best_shift_um_dx_dy": [float(shifts[ix]), float(shifts[iy])], "corr_at_best": float(cm_[iy, ix]),
        "corr_at_zero_shift": float(cm_[len(shifts) // 2, len(shifts) // 2]),
        "corr_sd_far_from_best": float(np.nanstd(cm_[far])), "corr_min_far_from_best": float(np.nanmin(cm_[far])),
        "note": "Pearson r between SE 15 kV (smoothed to the EDS pixel) and row-detrended Si-K z; negative = bright SE where Si K is low; "
                "shift = amount added to the SE stage position",
    }
    se_best = resample(se15, dst, shift_um=(float(shifts[ix]), float(shifts[iy])), order=1, data=se_s)

    # ---- figures: spectrum + maps
    Et = c.offset + c.gain * E
    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_axes([0.06, 0.55, 0.9, 0.4])
    ax.semilogy(Et / 1000, np.maximum(spec, 0.5), lw=0.7, color="k")
    real = {"C K": 277, "O K": 525, "Si Ka": 1740, "Si Kb": 1836}
    art = {"Si+C sum": 2017, "Si+Si sum": 3479, "SiKa+SiKb sum": 3577}
    for k, e in real.items():
        ax.axvline(e / 1000, color="tab:blue", lw=0.6)
        ax.text(e / 1000, 3e7, k, rotation=90, fontsize=8, color="tab:blue", va="top", ha="right")
    for k, e in art.items():
        ax.axvline(e / 1000, color="tab:red", lw=0.6, ls="--")
        ax.text(e / 1000, 3e7, k, rotation=90, fontsize=8, color="tab:red", va="top", ha="right")
    for el, (fam, e) in VENDOR_LINES.items():
        if el in ("Si",):
            continue
        ax.plot(e / 1000, 3, "v", color="tab:purple")
        ax.text(e / 1000, 1.5, f"{el}\nz={vend[el]['cube_detection_z']:.1f}", fontsize=6.5, color="tab:purple", ha="center", va="top")
    ax.set_xlim(0, 16)
    ax.set_ylim(0.3, 4e7)
    ax.set_xlabel("energy (keV)")
    ax.set_ylabel("counts / 10 eV (sum of 8100 px)")
    ax.set_title("Polymer: summed spectrum. Blue: real lines; red: pile-up artifacts; purple: vendor auto-ID elements with fitted z in the cube")
    for i, wname in enumerate(["C K", "N/O K", "Si K (+Al)", "P/S/Cl/Rh + Si pile-up"]):
        fr = fits[wname]
        a2 = fig.add_axes([0.06 + i * 0.235, 0.08, 0.2, 0.36])
        ee = (c.offset + c.gain * fr.energy) / 1000
        a2.plot(ee, fr.data, ".", ms=2.5, color="k")
        a2.plot(ee, fr.model, color="tab:orange", lw=1)
        bg = sum(v for n, v in fr.components.items() if n.startswith(("bg", "edge")))
        a2.plot(ee, bg, "--", color="gray", lw=0.8)
        if wname.startswith("Si"):
            a2.set_yscale("log")
        a2.set_title(wname, fontsize=8)
        a2.tick_params(labelsize=7)
    savefig(fig, "polymer_spectrum_annotated.png")

    fig, axs = plt.subplots(2, 4, figsize=(20, 9.5))
    items = [("Si K net (counts/px)", Si, "viridis"), ("Si K: row-detrended robust z", zr, "RdBu_r"),
             ("C K net (counts/px)", C, "viridis"), ("C K net, 5x5 mean", ndi.uniform_filter(C, 5), "viridis"),
             ("O K net, 5x5 mean", ndi.uniform_filter(O, 5), "viridis"), ("C/Si, 5x5 pooled", ndi.uniform_filter(C, 5) / ndi.uniform_filter(Si, 5), "viridis")]
    for ax, (t, a, cm) in zip(axs.flat, items):
        kw = dict(vmin=-5, vmax=5) if cm == "RdBu_r" else {}
        im = imshow_stage(ax, a, ext, cmap=cm, **kw)
        fig.colorbar(im, ax=ax, shrink=0.75)
        ax.set_title(t, fontsize=10)
    imshow_stage(axs[1, 2], se_best, ext, cmap="gray")
    axs[1, 2].contour(np.linspace(ext[0], ext[1], W), np.linspace(ext[2], ext[3], H), (cl.labels == 1).astype(float), [0.5],
                      colors="r", linewidths=0.7)
    sv = res["si_deficit_vs_SE"]
    axs[1, 2].set_title(f"SE 15 kV shifted by ({sv['best_shift_um_dx_dy'][0]:+.1f}, {sv['best_shift_um_dx_dy'][1]:+.1f}) um onto EDS grid\n"
                        f"red: Si-deficit pixels; r(SE, Si z) = {sv['corr_at_best']:.2f} (0 shift {sv['corr_at_zero_shift']:.2f})", fontsize=9)
    im = imshow_stage(axs[1, 3], cl.labels, ext, cmap="tab10", vmin=0, vmax=9)
    axs[1, 3].set_title("classes: 0 film, 1 Si deficit, 2 Si excess", fontsize=10)
    savefig(fig, "polymer_maps.png")
    res["runtime_s"] = time.time() - t0
    return res


# =============================================================================================
# WIRE
# =============================================================================================
def run_wire():
    t0 = time.time()
    s = load_sample("wire")
    res = {}
    # ---- 60 um
    raw = {el: s[f"60um/eds_{el}"].data.astype(float) for el in eds.WIRE_60_CHANNELS}
    res["60um_saturation"] = {el: {"frac_zero": float((a == 0).mean()), "frac_one": float((a == 1).mean()),
                                   "p50": float(np.median(a)), "p99": float(np.percentile(a, 99))} for el, a in raw.items()}
    cl = eds._classify_wire(s, "60um")
    files = cl.save(OUT, "wire60_eds_class")
    feats = cl.maps
    lab = cl.labels
    means = {cl.legend[k]: {el: float(feats[el][lab == k].mean()) for el in feats} for k in range(len(cl.legend))}
    maxp = cl.prob.max(axis=0)
    # Sn / Nb co-location
    nb_mask = feats["Nb"] > 0.5
    cu_mask = feats["Cu"] > 0.5
    dist_in = ndi.distance_transform_edt(nb_mask) * 0.06      # um (60 nm px)
    dist_out = ndi.distance_transform_edt(~nb_mask) * 0.06
    dsigned = np.where(nb_mask, -dist_in, dist_out)           # negative inside filaments
    bins = np.arange(-1.5, 1.6, 0.15)
    prof = {el: [float(feats[el][(dsigned >= a) & (dsigned < b)].mean()) for a, b in zip(bins[:-1], bins[1:])] for el in ("Cu", "Nb", "Sn", "Ta")}
    sn_nb_r = float(np.corrcoef(feats["Sn"].ravel(), feats["Nb"].ravel())[0, 1])
    sn_cu_r = float(np.corrcoef(feats["Sn"].ravel(), feats["Cu"].ravel())[0, 1])
    # subelement-scale: Cu between subelements vs Cu inside subelements (distance from Nb > 1.5 um -> inter-subelement)
    inter = cu_mask & (dist_out > 1.5)
    intra = cu_mask & (dist_out <= 0.6) & (dist_out > 0.2)
    res["60um"] = {**files, "legend": cl.legend, "class_area_fraction": [float((lab == k).mean()) for k in range(len(cl.legend))],
                   "class_mean_signals": means, "evidence": cl.evidence,
                   "max_posterior_median": float(np.median(maxp)), "frac_maxP_lt_0.9": float((maxp < 0.9).mean()),
                   "corr_Sn_Nb": sn_nb_r, "corr_Sn_Cu": sn_cu_r,
                   "Sn_mean_in_Nb_gt_0.5": float(feats["Sn"][nb_mask].mean()), "Sn_mean_in_Cu_gt_0.5": float(feats["Sn"][cu_mask].mean()),
                   "Sn_in_inter_subelement_Cu": float(feats["Sn"][inter].mean()), "Sn_in_intra_subelement_Cu": float(feats["Sn"][intra].mean()),
                   "Ta_frac_gt_0.3": float((feats["Ta"] > 0.3).mean()), "Ta_mean_by_class": {k: v["Ta"] for k, v in means.items()},
                   "profile_vs_signed_distance_to_Nb_edge_um": {"bin_edges": bins.tolist(), **prof}}
    fig, axs = plt.subplots(2, 4, figsize=(20, 10))
    ext = cl.extent
    for ax, el in zip(axs[0], ("Cu", "Nb", "Sn", "Ta")):
        ax.imshow(raw[el], cmap="viridis", extent=(ext[0], ext[1], ext[3], ext[2]))
        ax.set_title(f"{el} (vendor 0-1 normalized; {100 * res['60um_saturation'][el]['frac_zero']:.0f} % =0, "
                     f"{100 * res['60um_saturation'][el]['frac_one']:.0f} % =1)", fontsize=9)
    rgb = np.dstack([feats["Sn"] / max(np.percentile(feats["Sn"], 99), 1e-6), feats["Nb"], feats["Cu"]]).clip(0, 1)
    axs[1, 0].imshow(rgb, extent=(ext[0], ext[1], ext[3], ext[2]))
    axs[1, 0].set_title("R = Sn (stretched), G = Nb, B = Cu")
    axs[1, 1].imshow(lab, cmap="tab10", vmin=0, vmax=9, extent=(ext[0], ext[1], ext[3], ext[2]), interpolation="nearest")
    axs[1, 1].set_title("classes: " + "; ".join(f"{i}={l}" for i, l in enumerate(cl.legend)), fontsize=7)
    im = axs[1, 2].imshow(maxp, vmin=0.5, vmax=1, extent=(ext[0], ext[1], ext[3], ext[2]))
    fig.colorbar(im, ax=axs[1, 2], shrink=0.75)
    axs[1, 2].set_title("max class posterior (GMM, model-based)", fontsize=9)
    cen = 0.5 * (bins[1:] + bins[:-1])
    for el, col in (("Cu", "tab:blue"), ("Nb", "tab:green"), ("Sn", "tab:red"), ("Ta", "tab:purple")):
        axs[1, 3].plot(cen, prof[el], "o-", color=col, label=el, ms=3)
    axs[1, 3].axvline(0, color="k", lw=0.5)
    axs[1, 3].set_xlabel("signed distance to Nb>0.5 edge (um; <0 inside filament)")
    axs[1, 3].set_ylabel("mean normalized signal")
    axs[1, 3].legend(fontsize=8)
    axs[1, 3].set_title("Sn follows Nb across the filament edge")
    savefig(fig, "wire_60um_segmentation.png")

    # ---- 700 um
    raw7 = {el: s[f"700um/eds_{el}"].data.astype(float) for el in eds.WIRE_700_CHANNELS}
    cl7 = eds._classify_wire(s, "700um")
    files7 = cl7.save(OUT, "wire700_eds_class")
    f7 = cl7.maps
    H7, W7 = raw7["Cu"].shape
    px7 = abs(cl7.extent[1] - cl7.extent[0]) / (W7 - 1)
    wire = ndi.binary_fill_holes(ndi.binary_opening(ndi.gaussian_filter(raw7["Cu"], 3) > 0.3, iterations=3))
    lw_, nw = ndi.label(wire)
    wire = lw_ == (1 + np.argmax(ndi.sum(wire, lw_, range(1, nw + 1))))
    core = eds.core_region(f7["Nb"])                         # filament pack + Nb barrier
    cy, cx = ndi.center_of_mass(wire)
    ccy, ccx = ndi.center_of_mass(core)
    r_eq = float(np.sqrt(wire.sum() / np.pi) * px7)
    r_core = float(np.sqrt(core.sum() / np.pi) * px7)
    # profiles against signed distance to the core edge (negative = inside the core): robust to the
    # core being neither circular nor concentric with the wire
    dcore = np.where(core, -ndi.distance_transform_edt(core), ndi.distance_transform_edt(~core)) * px7
    db = np.arange(-40.0, 40.01, px7)
    dc = 0.5 * (db[1:] + db[:-1])
    idx = np.digitize(dcore, db)
    profd = {el: np.array([raw7[el][idx == i].mean() if (idx == i).any() else np.nan for i in range(1, len(db))]) for el in raw7}
    inner = dc < 0
    ipk = int(np.nanargmax(np.where(inner, profd["Nb"], -1)))
    nb_pk = profd["Nb"][ipk]
    nb_base = float(np.nanmedian(profd["Nb"][dc < -25]))
    half = nb_base + 0.5 * (nb_pk - nb_base)
    above = np.flatnonzero(inner & (profd["Nb"] >= half))
    fwhm = float((above.max() - above.min() + 1) * px7) if len(above) else float("nan")
    lo_i, hi_i = above.min(), above.max()
    barrier_inner_half = slice(lo_i, (lo_i + hi_i) // 2 + 1)
    barrier_outer_half = slice((lo_i + hi_i) // 2 + 1, hi_i + 1)
    # stabilizer thickness along rays from the core center
    ang = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    thick = []
    for a in ang:
        rs = np.arange(0, 600, 0.5) / px7
        yy_ = np.clip(np.round(ccy + rs * np.sin(a)).astype(int), 0, H7 - 1)
        xx_ = np.clip(np.round(ccx + rs * np.cos(a)).astype(int), 0, W7 - 1)
        inb = (ccy + rs * np.sin(a) >= 0) & (ccy + rs * np.sin(a) < H7) & (ccx + rs * np.cos(a) >= 0) & (ccx + rs * np.cos(a) < W7)
        c_ = core[yy_, xx_] & inb
        w_ = wire[yy_, xx_] & inb
        if not c_.any() or not w_.any() or w_[inb][-1]:
            continue
        thick.append((np.flatnonzero(w_).max() - np.flatnonzero(c_).max()) * 0.5)
    thick = np.array(thick)
    stab = wire & ~ndi.binary_dilation(core, iterations=int(round(8 / px7)))
    stab = stab & (ndi.distance_transform_edt(wire) * px7 > 8)
    mount = ~ndi.binary_dilation(wire, iterations=int(round(20 / px7)))
    pack = core & (-dcore > 25)
    region_means = {}
    for nm_, m in (("mount (> 20 um outside wire)", mount), ("Cu stabilizer (> 8 um from edges)", stab),
                   ("barrier, inner half of Nb peak", (idx >= lo_i + 1) & (idx <= (lo_i + hi_i) // 2 + 1)),
                   ("barrier, outer half of Nb peak", (idx >= (lo_i + hi_i) // 2 + 2) & (idx <= hi_i + 1)),
                   ("filament pack (> 25 um inside core edge)", pack)):
        region_means[nm_] = {el: float(raw7[el][m].mean()) for el in raw7}
        region_means[nm_]["n_px"] = int(m.sum())
    al_mount = {f"corr_Al_{el}_in_mount": float(np.corrcoef(f7["Al"][mount].ravel(), f7[el][mount].ravel())[0, 1]) for el in ("O", "Si", "Cu")}
    al_tot = raw7["Al"].sum()
    res["700um"] = {**files7, "legend": cl7.legend, "class_area_fraction": [float((cl7.labels == k).mean()) for k in range(len(cl7.legend))],
                    "evidence": cl7.evidence, "pixel_um": px7, "wire_center_px": [float(cx), float(cy)], "core_center_px": [float(ccx), float(ccy)],
                    "core_offset_from_wire_center_um": float(np.hypot(ccx - cx, ccy - cy) * px7),
                    "wire_equivalent_radius_um": r_eq, "core_equivalent_radius_um": r_core,
                    "outer_Cu_area_fraction_of_wire": float(1 - core.sum() / wire.sum()),
                    "stabilizer_thickness_um": {"median": float(np.median(thick)), "min": float(thick.min()), "max": float(thick.max()), "n_rays": int(len(thick))},
                    "barrier": {"Nb_peak_signal": float(nb_pk), "Nb_pack_baseline": nb_base, "fwhm_um": fwhm,
                                "peak_depth_inside_core_edge_um": float(-dc[ipk]),
                                "Sn_inner_half": float(np.nanmean(profd["Sn"][barrier_inner_half])), "Sn_outer_half": float(np.nanmean(profd["Sn"][barrier_outer_half])),
                                "O_at_peak": float(profd["O"][ipk]), "O_in_pack": float(np.nanmedian(profd["O"][dc < -25])),
                                "Cu_at_peak": float(profd["Cu"][ipk])},
                    "profile_vs_core_edge_distance_um": {"centers": dc.tolist(), **{el: v.tolist() for el, v in profd.items() if el in ("Cu", "Nb", "Sn", "O", "Al", "Si")}},
                    "region_mean_signals": region_means,
                    "Al_fraction_of_total_signal_in_mount": float(raw7["Al"][mount].sum() / al_tot), "mount_area_fraction": float(mount.mean()),
                    **al_mount,
                    "frac_zero": {el: float((a == 0).mean()) for el, a in raw7.items()}}
    fig, axs = plt.subplots(2, 5, figsize=(24, 10))
    e7 = cl7.extent
    for ax, el in zip(axs.flat[:8], eds.WIRE_700_CHANNELS):
        ax.imshow(raw7[el], cmap="viridis", extent=(e7[0], e7[1], e7[3], e7[2]))
        ax.set_title(f"{el}: {100 * res['700um']['frac_zero'][el]:.0f} % zero", fontsize=9)
    axs.flat[8].imshow(cl7.labels, cmap="tab10", vmin=0, vmax=9, extent=(e7[0], e7[1], e7[3], e7[2]), interpolation="nearest")
    axs.flat[8].set_title("\n".join(f"{i}={l}" for i, l in enumerate(cl7.legend)), fontsize=7)
    for el, col in (("Cu", "tab:blue"), ("Nb", "tab:green"), ("Sn", "tab:red"), ("O", "tab:cyan"), ("Al", "tab:orange")):
        axs.flat[9].plot(dc, profd[el], color=col, label=el)
    axs.flat[9].axvline(0, color="k", ls=":", lw=0.8)
    axs.flat[9].set_xlabel("signed distance to Nb-core edge (um; <0 inside)")
    axs.flat[9].set_ylabel("mean normalized signal")
    axs.flat[9].set_title(f"Nb barrier: FWHM {fwhm:.1f} um; Sn inner/outer half {res['700um']['barrier']['Sn_inner_half']:.2f}/"
                          f"{res['700um']['barrier']['Sn_outer_half']:.2f}", fontsize=9)
    axs.flat[9].legend(fontsize=7)
    savefig(fig, "wire_700um_architecture.png")
    res["runtime_s"] = time.time() - t0
    return res


def main(which=("brass", "polymer", "wire")):
    path = OUT / "summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    for name in which:
        print(f"== {name}", flush=True)
        summary[name] = {"brass": run_brass, "polymer": run_polymer, "wire": run_wire}[name]()
        path.write_text(json.dumps(jsonable(summary), indent=1))
    summary["line_table_source"] = "xraydb 4.6 (Elam, Ravel & Sieber 2002); see fimi.eds.LINES"
    path.write_text(json.dumps(jsonable(summary), indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("brass", "polymer", "wire"))
