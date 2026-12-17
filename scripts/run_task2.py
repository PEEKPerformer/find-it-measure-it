"""Task 2: surface geometry from the four BSD quadrants, scored against AFM.

Regenerates outputs/task2/ (figures, summary.json, error_model.json, .npy maps):

    .venv/bin/python -I scripts/run_task2.py                 # everything (~15 min)
    .venv/bin/python -I scripts/run_task2.py --only q2 q3    # a subset; other parts are read from outputs/task2/parts/

Sections: q2 (agreement + polarity), q3 (gain, per band, per material, transfer), q4 (features),
q5 (error model, trust maps, structure functions), q6 (sparse-AFM fusion curves), fig (figures from
the saved parts). Every number in docs/findings/task2_geometry.md comes from summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy import ndimage as ndi

from fimi import calibrate as C
from fimi.bsd import HARD_FLAGS, load_field, vendor_prior_gain

OUT = C.OUT
PARTS = OUT / "parts"
TARGETS = [("brass", "main", "afm"), ("polymer", "fine", "afm"), ("polymer", "fine", "contact"), ("polymer", "broad", "afm")]
TLABEL = {("brass", "main", "afm"): "brass main (contact AFM)", ("polymer", "fine", "afm"): "polymer fine (FIRE)",
          ("polymer", "fine", "contact"): "polymer fine (contact AFM)", ("polymer", "broad", "afm"): "polymer broad (FIRE)"}
METHODS = ["bsd_poisson", "bsd_poisson_leak", "bsd_fc", "vendor", "zero", "se", "bsd_sum", "bsd_poisson+sum", "bsd_poisson_leak+sum"]
MLABEL = {"bsd_poisson": "BSD Poisson", "bsd_poisson_leak": "BSD Poisson + leak corr.", "bsd_fc": "BSD Frankot-Chellappa",
          "vendor": "vendor saved height", "zero": "zero (flat)", "se": "SE intensity", "bsd_sum": "BSD sum (composition)",
          "bsd_poisson+sum": "BSD Poisson + sum (2 gains)", "bsd_poisson_leak+sum": "BSD Poisson leak-corr. + sum (2 gains)"}
SE_KEY = {("brass", "main"): "main/se", ("polymer", "fine"): "fine/sem_se_7p5kV", ("polymer", "broad"): "broad/sem_se"}
N_DRAWS = 12
NM = 1e3
EXCL_METHODS = ["bsd_poisson", "bsd_fc", "vendor", "zero"]      # re-scored without the dominant feature


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (tuple, set)):
            return list(o)
        raise TypeError(type(o))
    import os
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")      # atomic: readers never see a partial file
    tmp.write_text(json.dumps(obj, indent=1, default=conv))
    os.replace(tmp, path)


def load_part(name):
    p = PARTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def tkey(t):
    return f"{t[0]}/{t[1]}/{t[2]}"


def fkey(s, f):
    return f"{s}/{f}"


def preds_for(sample, field):
    from fimi.registration import registered
    r0 = C._reconstruct(sample, field, False)
    r1 = C._reconstruct(sample, field, True)
    s = C._sample(sample)
    se = registered(s[SE_KEY[(sample, field)]], C.grid_channel(sample, field), s, transforms=C._transforms())
    contrast = np.where(r0.model.bad, np.nan, r0.contrast)
    return {"bsd_poisson": r0.height_ls, "bsd_poisson_leak": r1.height_ls, "bsd_fc": r0.height_fc,
            "vendor": r0.vendor_height, "zero": np.zeros_like(r0.height_ls), "se": se, "bsd_sum": r0.composition,
            "bsd_poisson+sum": [r0.height_ls, contrast], "bsd_poisson_leak+sum": [r1.height_ls, contrast]}


def prior_gain(sample, field):
    return float(vendor_prior_gain(load_field(sample, field))["gain_1_over_K"])


def crop_box(mask, pad=10):
    return C._bbox(mask, pad)


# ============================================================================ Q2 + Q1
def run_q2():
    out = {}
    for t in TARGETS:
        s, f, w = t
        t0 = time.time()
        P = preds_for(s, f)
        res = C.score_heights(P, s, f, which=w, n_registration_draws=N_DRAWS, seed=1)
        out[tkey(t)] = res
        print(f"[q2] {tkey(t)}: {time.time() - t0:.0f} s, n = {res['n_pixels']}", flush=True)
        for m in METHODS:
            h = res["methods"][m]["holdout"]
            print(f"     {m:20s} r {h['r']:+.3f} rmse {h['rmse_nm']:6.1f} nm (datum-free r {h['r_datum_free']:+.3f} rmse {h['rmse_nm_datum_free']:5.1f}) "
                  f"gains {np.round(h['gains'], 3)} | " +
                  " ".join(f"{b}: {h['band'][b]['r']:+.2f}/{h['band'][b]['rmse_nm']:.1f}" for b in res["bands"]), flush=True)
    # polarity (Q1) from the fold and in-sample gains of the BSD reconstructions
    pol = {}
    for t in TARGETS:
        res = out[tkey(t)]
        d = {}
        for m in ("bsd_poisson", "bsd_poisson_leak", "bsd_fc", "vendor"):
            gs = [fo["gain"] for fo in res["methods"][m]["folds"]] + [res["methods"][m]["in_sample"]["gain"]]
            reg = res["methods"][m]["registration"]["gain"]
            d[m] = {"fold_gains": gs[:4], "in_sample_gain": gs[4], "all_positive": bool(all(g > 0 for g in gs)),
                    "registration_gain_p16_p84": [reg["p16"], reg["p84"]],
                    "band_r_in_sample": {b: v["r"] for b, v in res["methods"][m]["in_sample"]["band"].items()}}
        pol[tkey(t)] = d
    # the same scores with the field's single dominant feature removed from the AFM (C.DOMINANT_FEATURE)
    excl = {}
    for s, f in C.FIELDS:
        t0 = time.time()
        P = preds_for(s, f)
        ex = C.dominant_feature_mask(s, f)
        res = C.score_heights({k: P[k] for k in EXCL_METHODS}, s, f, which="afm", n_registration_draws=N_DRAWS, seed=1,
                              mask=~ex)
        _, _, valid = C.afm_on_grid(s, f)
        res["dominant_feature"] = {"name": C.DOMINANT_FEATURE[(s, f)][0], "mask_definition": C.DOMINANT_FEATURE[(s, f)][1],
                                   "excluded_valid_pixels": int((valid & ex).sum()),
                                   "excluded_fraction_of_valid_overlap": float((valid & ex).sum() / max(valid.sum(), 1))}
        excl[f"{s}/{f}/afm"] = res
        print(f"[q2] {s}/{f} without {res['dominant_feature']['name']}: {time.time() - t0:.0f} s, n = {res['n_pixels']}", flush=True)
        for m in EXCL_METHODS:
            h = res["methods"][m]["holdout"]
            print(f"     {m:20s} r {h['r']:+.3f} rmse {h['rmse_nm']:6.1f} nm (datum-free r {h['r_datum_free']:+.3f} rmse "
                  f"{h['rmse_nm_datum_free']:5.1f}) | " + " ".join(f"{b}: {h['band'][b]['r']:+.2f}/{h['band'][b]['rmse_nm']:.1f}"
                                                              for b in res["bands"]), flush=True)
        C._reconstruct.cache_clear()
    jdump({"scores": out, "polarity": pol, "scores_without_dominant_feature": excl}, PARTS / "q2.json")
    # leak-correction setting per field: the AFM-free rule (C.LEAK_CORRECTION_RULE). The held-out AFM
    # preference is recorded for information only; it does not set anything.
    calib = {}
    for s, f in C.FIELDS:
        res = out[f"{s}/{f}/afm"]["methods"]
        a, b = res["bsd_poisson"]["holdout"]["rmse_nm"], res["bsd_poisson_leak"]["holdout"]["rmse_nm"]
        diag = C.leak_rule_diagnostics(s, f)
        calib[fkey(s, f)] = {"leak_correction": C.default_leak_correction(s, f), "set_by": "fimi.calibrate.LEAK_CORRECTION_RULE (no AFM)",
                             "rule_diagnostics": {k: v for k, v in diag.items() if k != "rule"},
                             "afm_holdout_would_prefer_leak_correction": bool(b < a),
                             "holdout_rmse_nm_no_leak": a, "holdout_rmse_nm_leak": b}
        if diag["rule_applies_correction"] != C.default_leak_correction(s, f):
            raise RuntimeError(f"leak rule diagnostics for {s}/{f} ({diag}) disagree with default_leak_correction: update the rule")
    jdump({"rule": C.LEAK_CORRECTION_RULE, **calib}, PARTS / "leak_choice.json")


# ============================================================================ Q3
def material_labels(sample, field, r, valid):
    """Integer class map on the grid (0 = ignore) and legend."""
    px = float(r.pixel_size_um[0])
    from fimi.registration import registered
    s = C._sample(sample)
    grid = C.grid_channel(sample, field)
    lab = np.zeros(valid.shape, np.int16)
    if sample == "brass":
        from fimi import eds
        cl = eds.classify("brass")
        pa = registered(cl.to_channel("pa", cl.prob[0]), grid, s, min_grade="usable", transforms=C._transforms())
        pb = registered(cl.to_channel("pb", cl.prob[1]), grid, s, min_grade="usable", transforms=C._transforms())
        er = int(round(0.6 / px))      # EDS registration 1-sigma 0.58 um: stay one sigma inside each phase
        A = ndi.binary_erosion(np.nan_to_num(pa) > 0.9, iterations=er)
        B = ndi.binary_erosion(np.nan_to_num(pb) > 0.9, iterations=er)
        lab[A] = 1; lab[B] = 2
        return lab, {1: "alpha (Cu-rich, EDS P>0.9)", 2: "beta (Zn-rich, EDS P>0.9)"}
    if field == "fine":
        seg = np.load(C.AFM_OUT / "seg_polymer_fine_labels.npy")[1]          # FIRE stiffness soft regions
        soft = C.afm_array_to_grid((seg > 0).astype(float), sample, field) > 0.5
        dom = ndi.binary_dilation(soft, iterations=max(1, int(round(0.15 / px))))
        mat = ~ndi.binary_dilation(soft, iterations=int(round(0.4 / px)))
        lab[mat & valid] = 1; lab[dom & valid] = 2
        return lab, {1: "matrix (>0.4 um from a soft domain)", 2: "soft domains (FIRE stiffness) + 0.15 um rim"}
    # broad: BSD-dark region (composition-like contrast smoothed over 1 um, Otsu)
    from skimage.filters import threshold_otsu
    c = ndi.gaussian_filter(np.nan_to_num(r.contrast), 1.0 / px)
    th = threshold_otsu(c[np.isfinite(r.height)])
    dark = c < th
    lab[(~ndi.binary_dilation(dark, iterations=int(0.5 / px))) & valid] = 1
    lab[ndi.binary_erosion(dark, iterations=int(0.5 / px)) & valid] = 2
    return lab, {1: "BSD-bright film", 2: "BSD-dark region (lower left)"}


def thickness_gauge(s, f, r, afm, m, px):
    """Polymer film on Si: AFM height (nm) per 1 % of BSD sum contrast, both band-passed to the
    0.5-8 um calibration band (Gaussian low-pass definition of fimi.calibrate), hard BSD flags excluded.
    The 95 % interval uses the Clifford effective sample size of the two smooth maps
    (fimi.spatial_stats), not the pixel count.

    The contrast is offset-corrected as everywhere in fimi.bsd: (S - 0.048) / (median - 0.048), with
    0.048 the vendor signal offset. The gauge holds only for that definition: without the offset
    (S / median) the coefficient changes (reported as without_dark_offset)."""
    from fimi import spatial_stats as SS
    from fimi.bsd import quadrant_model
    ok0 = m & ~r.model.bad
    lo, hi = C.CALIBRATION_BAND_UM
    nm_ = f"{lo:g}-{hi:g}"

    def bp(a, mm):
        return C.band_split(np.where(mm, a, 0.0), mm, px, (lo, hi))[nm_]

    def gauge(contrast, mm):
        sl = C._bbox(mm, 2)
        A = bp(afm[sl], mm[sl]) * NM
        P = bp(contrast[sl], mm[sl]) * 100
        sel = mm[sl] & np.isfinite(A) & np.isfinite(P)
        neff = SS.effective_n(P, A, sel, stride=2)               # n_eff does not depend on the sampling once it is finer than the correlation length
        neff = min(neff, float(sel.sum()))
        fit = SS.slope_ci_neff(P[sel], A[sel], neff)
        rev = float((A[sel] @ A[sel]) / (A[sel] @ P[sel]))
        return {"nm_per_percent": fit["slope"], "ci95_nm_per_percent": fit["ci"], "nm_per_percent_reverse": rev,
                "r": fit["r"], "n_pixels": fit["n"], "n_eff": neff, "r_ci95": SS.pearson_ci_neff(fit["r"], neff)}
    out = gauge(r.contrast, ok0)
    raw = load_field(s, f).quadrants
    c0 = quadrant_model(raw, offset=0.0).contrast
    out["without_dark_offset"] = gauge(c0, ok0)
    ex = C.dominant_feature_mask(s, f)
    out["without_dominant_feature"] = gauge(r.contrast, ok0 & ~ex)
    out["band_um"] = [lo, hi]
    out["contrast_definition"] = ("BSD sum contrast with the vendor signal offset 0.048 removed: mean_i (S_i - 0.048) / "
                                  "(median_i - 0.048) - 1 (fimi.bsd.quadrant_model)")
    out["ci_method"] = "OLS of AFM on contrast; t-interval on the Clifford effective n of the two band-passed maps"
    return out


def run_q3():
    q2 = load_part("q2")["scores"]
    leak = load_part("leak_choice")
    out = {"fields": {}, "transfer": {}}
    gains = {}
    for s, f in C.FIELDS:
        lk = leak[fkey(s, f)]["leak_correction"]
        r = C._reconstruct(s, f, lk)
        px = float(r.pixel_size_um[0])
        afm, _, valid = C.afm_on_grid(s, f)
        m = valid & np.isfinite(r.height) & np.isfinite(r.vendor_height)
        mname = "bsd_poisson_leak" if lk else "bsd_poisson"
        sc = q2[f"{s}/{f}/afm"]["methods"][mname]
        g_bb = sc["in_sample"]["gain"]                      # broadband gain + plane, in-sample
        bg = C.band_gains(r.height, afm, m, px)
        cb = f"{C.CALIBRATION_BAND_UM[0]:g}-{C.CALIBRATION_BAND_UM[1]:g}"
        g_in, g_rev = bg[cb]["gain"], bg[cb]["gain_reverse"]
        g_folds = [C.band_gains(r.height, afm, A, px)[cb]["gain"] for _, A, _, _ in C._folds(m)]
        g_reg = sc["registration"]["gain"]
        pg = prior_gain(s, f)
        zb = C.afm_z_scale_bracket(s, f)
        u_fold = float(np.std(g_folds) / abs(g_in))
        u_reg = float(g_reg["std"] / abs(sc["holdout"]["gain"]))   # relative spread of the broadband gain over registration draws
        u_eiv = float(abs(g_rev - g_in) / 2 / abs(g_in))
        u_z = float((zb[1] - zb[0]) / 2)
        d = {"leak_correction": lk, "method": mname, "calibration_band_um": list(C.CALIBRATION_BAND_UM),
             "gain": g_in, "gain_reverse": g_rev, "gain_band_r": bg[cb]["r"], "gain_halves": g_folds,
             "gain_broadband_in_sample": g_bb, "gain_broadband_folds": [fo["gain"] for fo in sc["folds"]],
             "prior_1_over_K": pg, "gain_over_prior": g_in / pg, "gain_reverse_over_prior": g_rev / pg,
             "gain_rel_sigma_halves": u_fold, "gain_rel_sigma_registration": u_reg, "gain_rel_sigma_eiv": u_eiv,
             "gain_rel_sigma_stat": float(np.hypot(u_fold, u_reg)), "gain_rel_sigma_z_scale": u_z,
             "gain_rel_sigma_total": float(np.sqrt(u_fold ** 2 + u_reg ** 2 + u_eiv ** 2 + u_z ** 2)),
             "afm_z_scale_factor_bracket": list(zb), "gain_range_with_z_scale": [g_in * zb[0], g_in * zb[1]],
             "band_gains": bg,
             "vendor_factor_in_sample_broadband": q2[f"{s}/{f}/afm"]["methods"]["vendor"]["in_sample"]["gain"],
             "vendor_band_gains": C.band_gains(r.vendor_height, afm, m, px)}
        d["vendor_factor"] = d["vendor_band_gains"][cb]["gain"]
        d["vendor_factor_reverse"] = d["vendor_band_gains"][cb]["gain_reverse"]
        # the same calibration-band gain with the field's single dominant feature removed (C.DOMINANT_FEATURE)
        ex = C.dominant_feature_mask(s, f)
        mx = m & ~ex
        bgx = C.band_gains(r.height, afm, mx, px)
        gx_halves = [C.band_gains(r.height, afm, A, px)[cb]["gain"] for _, A, _, _ in C._folds(mx)]
        d["without_dominant_feature"] = {
            "feature": C.DOMINANT_FEATURE[(s, f)][0], "mask_definition": C.DOMINANT_FEATURE[(s, f)][1],
            "n_pixels": int(mx.sum()), "excluded_fraction_of_overlap": float(1 - mx.sum() / max(m.sum(), 1)),
            "gain": bgx[cb]["gain"], "gain_reverse": bgx[cb]["gain_reverse"], "gain_band_r": bgx[cb]["r"],
            "gain_halves": gx_halves, "gain_over_prior": bgx[cb]["gain"] / pg, "band_gains": bgx,
            "vendor_factor": C.band_gains(r.vendor_height, afm, mx, px)[cb]["gain"]}
        if s == "polymer":   # thickness term of the slope + sum predictor (um AFM per unit fractional BSD contrast)
            for mm in ("bsd_poisson+sum", "bsd_poisson_leak+sum"):
                d[f"{mm}_in_sample_gains"] = q2[f"{s}/{f}/afm"]["methods"][mm]["in_sample"]["gains"]
            d["bsd_sum_band_gains_vs_contrast"] = C.band_gains(np.where(r.model.bad, np.nan, r.contrast), afm, m & ~r.model.bad, px)
            d["thickness_gauge"] = thickness_gauge(s, f, r, afm, m, px)
        lab, legend = material_labels(s, f, r, valid)
        sg = C.slope_gains(r.height, afm, m, lab, px)
        d["material_gains"] = {legend[k]: v for k, v in sg.items()}
        d["material_gains_all"] = C.slope_gains(r.height, afm, m, (m).astype(np.int16), px).get(1)
        np.save(OUT / f"q3_material_labels_{s}_{f}.npy", lab.astype(np.int8))
        out["fields"][fkey(s, f)] = d
        gains[(s, f)] = (g_in, pg, lk)
        wx = d["without_dominant_feature"]
        print(f"[q3] {s}/{f}: band gain {g_in:.3f} (reverse {g_rev:.3f}, r {bg[cb]['r']:.3f}; prior {pg:.3f}, ratio {g_in / pg:.2f}), "
              f"halves {np.round(g_folds, 3)}, broadband {g_bb:.3f}; u fold {u_fold:.3f} reg {u_reg:.3f} eiv {u_eiv:.3f} z {u_z:.3f}; vendor factor {d['vendor_factor']:.3f}; "
              f"without {wx['feature']}: gain {wx['gain']:.3f} (reverse {wx['gain_reverse']:.3f}, r {wx['gain_band_r']:.3f}, halves "
              f"{np.round(wx['gain_halves'], 3)}, {100 * wx['excluded_fraction_of_overlap']:.1f} % of overlap removed); "
              f"material {[(k, round(v['gain'], 2), round(v['gain_p16'], 2), round(v['gain_p84'], 2), round(v['gain_reverse'], 2), round(v['r_slope'], 2), v['n_blocks']) for k, v in d['material_gains'].items()]}"
              + (f"; gauge {d['thickness_gauge']['nm_per_percent']:.2f} nm/% CI {np.round(d['thickness_gauge']['ci95_nm_per_percent'], 2)} "
                 f"r {d['thickness_gauge']['r']:.3f} n_eff {d['thickness_gauge']['n_eff']:.0f}; no dark offset "
                 f"{d['thickness_gauge']['without_dark_offset']['nm_per_percent']:.2f}" if "thickness_gauge" in d else ""), flush=True)
    # transfer: apply gain/prior from one field to another (plane-only nuisance fit, gain fixed)
    for s, f in C.FIELDS:
        g_own, pg, lk = gains[(s, f)]
        r = C._reconstruct(s, f, lk)
        G = {"own_band_gain": g_own, "prior_1_over_K": pg}
        for (s2, f2), (g2, pg2, _) in gains.items():
            if (s2, f2) != (s, f):
                G[f"from_{s2}_{f2}"] = (g2 / pg2) * pg
        P = {k: g * r.height for k, g in G.items()}
        res = C.score_heights(P, s, f, fit="plane", n_registration_draws=0)
        out["transfer"][fkey(s, f)] = {k: {"gain": G[k], "gain_error_vs_own": G[k] / g_own - 1,
                                           "holdout_rmse_nm": res["methods"][k]["holdout"]["rmse_nm"],
                                           "holdout_rmse_nm_datum_free": res["methods"][k]["holdout"]["rmse_nm_datum_free"],
                                           "holdout_band_rmse_nm": {b: res["methods"][k]["holdout"]["band"][b]["rmse_nm"] for b in res["bands"]},
                                           "holdout_r": res["methods"][k]["holdout"]["r"]} for k, v in P.items()}
        print(f"[q3] transfer to {s}/{f}: " + ", ".join(f"{k} {v['gain']:.2f} ({v['gain_error_vs_own']:+.2f}) -> {v['holdout_rmse_nm_datum_free']:.1f} nm df, "
                                                       f"2-8 {v['holdout_band_rmse_nm']['2-8']:.1f}" for k, v in out["transfer"][fkey(s, f)].items()), flush=True)
    jdump(out, PARTS / "q3.json")
    # the single source of the gain and its uncertainty for every other module (fimi.calibrate.gain_record)
    calib = {fkey(s, f): {"gain": d["gain"], "gain_reverse": d["gain_reverse"], "gain_over_prior": d["gain_over_prior"],
                          "leak_correction": d["leak_correction"],
                          "gain_rel_sigma_halves": d["gain_rel_sigma_halves"], "gain_rel_sigma_registration": d["gain_rel_sigma_registration"],
                          "gain_rel_sigma_stat": d["gain_rel_sigma_stat"], "gain_rel_sigma_eiv": d["gain_rel_sigma_eiv"],
                          "gain_rel_sigma_z_scale": d["gain_rel_sigma_z_scale"], "afm_z_scale_factor_bracket": d["afm_z_scale_factor_bracket"],
                          "gain_rel_sigma_total": d["gain_rel_sigma_total"], "prior_1_over_K": d["prior_1_over_K"],
                          "calibration_band_um": d["calibration_band_um"],
                          "gain_without_dominant_feature": d["without_dominant_feature"]["gain"],
                          "gain_reverse_without_dominant_feature": d["without_dominant_feature"]["gain_reverse"],
                          "dominant_feature": d["without_dominant_feature"]["feature"],
                          "heights_in": "AFM topography-channel units (see afm_z_scale_factor_bracket)"}
             for (s, f), d in ((tuple(k.split("/")), v) for k, v in out["fields"].items())}
    jdump(calib, PARTS / "calibration.json")
    # make it visible to fimi.calibrate (calibrated_bsd_height / default_leak_correction) right away
    summ = C._summary()
    summ["calibration"] = calib
    jdump(summ, OUT / "summary.json")


# ============================================================================ Q4
def fold_gain(q2, s, f, mname, fit_half):
    return next(fo["gain"] for fo in q2[f"{s}/{f}/afm"]["methods"][mname]["folds"] if fo["fit_half"] == fit_half)


CB = f"{C.CALIBRATION_BAND_UM[0]:g}-{C.CALIBRATION_BAND_UM[1]:g}"


def band_gain(pred, afm, mask, px):
    """Calibration-band (0.5-8 um) forward gain of AFM on pred over `mask`."""
    return float(C.band_gains(pred, afm, mask & np.isfinite(pred), px)[CB]["gain"])


def half_mask(m, name):
    return next(A for fn, A, _, _ in C._folds(m) if fn == name)


def run_q4():
    q2 = load_part("q2")["scores"]
    calib = load_part("calibration")
    out = {}
    # ---------------- brass pit and scratches
    s, f = "brass", "main"
    lk = calib[fkey(s, f)]["leak_correction"]
    r = C._reconstruct(s, f, lk)
    px = float(r.pixel_size_um[0])
    afm, _, valid = C.afm_on_grid(s, f)
    fin = np.isfinite(afm)
    seg = np.load(C.AFM_OUT / "seg_brass_labels.npy")
    pit = C.afm_array_to_grid(seg[0].astype(float), s, f) > 0.5
    scr = C.afm_array_to_grid(seg[1].astype(float), s, f) > 0.5
    mname = "bsd_poisson_leak" if lk else "bsd_poisson"
    m_ov = valid & np.isfinite(r.height)
    bottom = half_mask(m_ov, "bottom")                    # the AFM half without the pit
    g_ex = band_gain(r.height, afm, bottom, px)
    g_in = calib[fkey(s, f)]["gain"]
    gv_ex = band_gain(r.vendor_height, afm, bottom, px)
    pg = prior_gain(s, f)
    ring = ndi.binary_dilation(pit, iterations=int(1.5 / px)) & ~ndi.binary_dilation(pit, iterations=int(0.5 / px)) & valid
    sm = lambda a: ndi.gaussian_filter(np.nan_to_num(a, nan=np.nanmedian(a)), 1.5)

    def depth(h):
        hs = sm(h)
        return float(np.nanmedian(h[ring]) - np.min(hs[pit & fin])) * NM

    def area_volume(h):
        rel = (h - np.nanmedian(h[ring]))
        return float(-np.nansum(np.where(pit & fin, rel, 0)) * px * px)
    hard = (r.flags & HARD_FLAGS) > 0
    out["brass_pit"] = {
        "afm_depth_nm": depth(afm), "afm_note": "AFM on the BSD grid, incl. AFM-flagged pixels (start-transient rows, lost contact)",
        "bsd_depth_nm_gain_fit_without_pit": depth(g_ex * r.height), "gain_fit_without_pit": g_ex,
        "bsd_depth_nm_gain_in_sample": depth(g_in * r.height), "gain_in_sample": g_in,
        "bsd_fc_depth_nm_gain_fit_without_pit": depth(band_gain(r.height_fc, afm, bottom, px) * r.height_fc),
        "bsd_depth_nm_prior_gain": depth(pg * r.height), "prior_gain": pg,
        "vendor_depth_raw_um": depth(r.vendor_height) / NM, "vendor_depth_nm_gain_fit_without_pit": depth(gv_ex * r.vendor_height),
        "afm_volume_um3": area_volume(afm), "bsd_volume_um3_gain_fit_without_pit": area_volume(g_ex * r.height),
        "pit_area_um2_on_grid": float((pit & fin).sum() * px * px),
        "bsd_hard_flag_fraction_in_pit": float(hard[pit].mean()),
        "bsd_hard_flag_fraction_in_pit_plus_0p5um_rim": float(hard[ndi.binary_dilation(pit, iterations=int(0.5 / px))].mean()),
        "bsd_hard_flag_fraction_field": float(hard.mean()),
        "afm_valid_fraction_in_pit": float(valid[pit].mean())}
    # profile through the deepest AFM point along the pit's long axis (-37 deg in the AFM frame)
    hs = sm(afm); hs[~(pit & fin)] = np.inf
    iy, ix = np.unravel_index(np.argmin(hs), hs.shape)
    out["brass_pit"]["deepest_pixel_rc"] = [int(iy), int(ix)]
    np.save(OUT / "q4_brass_pit_profiles.npy", np.stack([afm[iy], g_ex * r.height[iy], gv_ex * r.vendor_height[iy], g_in * r.height_fc[iy]]))
    print(f"[q4] pit: {out['brass_pit']}", flush=True)
    # scratches: depth relative to a 0.6 um median background, per segment
    win = int(round(0.6 / px)) | 1
    lab, n = ndi.label(scr)

    def scratch_depths(h):
        hf = np.where(np.isfinite(h), h, np.nanmedian(h))
        rel = hf - ndi.median_filter(hf, size=win)
        return np.array([-np.median(rel[(lab == k) & valid]) if ((lab == k) & valid).sum() >= 5 else np.nan for k in range(1, n + 1)]) * NM
    g_scr = calib[fkey(s, f)]["gain"]
    da, db = scratch_depths(afm), scratch_depths(g_scr * r.height)
    dv = scratch_depths(band_gain(r.vendor_height, afm, m_ov, px) * r.vendor_height)
    ok = np.isfinite(da) & np.isfinite(db)
    # noise of a scratch depth estimate: same statistic on randomly displaced copies of the scratch mask
    rng = np.random.default_rng(0)
    null = []
    for _ in range(10):
        shift = rng.integers(-60, 60, 2)
        lab_s = np.roll(lab, tuple(shift), (0, 1))
        hf = np.where(np.isfinite(g_scr * r.height), g_scr * r.height, 0)
        rel = hf - ndi.median_filter(hf, size=win)
        null += [-np.median(rel[(lab_s == k)]) * NM for k in range(1, n + 1) if (lab_s == k).sum() >= 5]
    out["brass_scratches"] = {"n_segments": int(ok.sum()), "afm_depth_median_nm": float(np.median(da[ok])),
                              "bsd_depth_median_nm": float(np.median(db[ok])), "vendor_depth_median_nm": float(np.nanmedian(dv[ok])),
                              "bsd_over_afm_median": float(np.median(db[ok] / da[ok])), "corr_per_segment": float(np.corrcoef(da[ok], db[ok])[0, 1]),
                              "bsd_null_depth_sd_nm": float(np.std(null)), "bsd_null_depth_median_nm": float(np.median(null)),
                              "gain": g_scr, "background": "0.6 um median filter", "pairs": np.c_[da[ok], db[ok]].tolist()}
    print(f"[q4] scratches: {({k: v for k, v in out['brass_scratches'].items() if k != 'pairs'})}", flush=True)
    C._reconstruct.cache_clear()
    # ---------------- polymer fine domains and tall particles
    from fimi.afm import local_background
    s, f = "polymer", "fine"
    lk = calib[fkey(s, f)]["leak_correction"]
    r = C._reconstruct(s, f, lk)
    px = float(r.pixel_size_um[0])
    mname = "bsd_poisson_leak" if lk else "bsd_poisson"
    afm, _, valid = C.afm_on_grid(s, f)
    g = calib[fkey(s, f)]["gain"]
    gv = band_gain(r.vendor_height, afm, valid, px)
    labs = np.load(C.AFM_OUT / "seg_polymer_fine_labels.npy")[0]
    lab = np.rint(C.afm_array_to_grid(labs.astype(float), s, f, order=0)).astype(int)
    lab[~np.isfinite(afm)] = 0
    sl = crop_box(np.isfinite(afm), 0)

    def rel3(h):
        hc = np.where(np.isfinite(h[sl]), h[sl], np.nanmedian(h[sl]))
        return hc - local_background(hc, px, 3.0)
    ra, rb, rv = rel3(afm), rel3(g * r.height), rel3(gv * r.vendor_height)
    L = lab[sl]
    rows = []
    for k in np.unique(L[L > 0]):
        mk = L == k
        if mk.sum() < 10:
            continue
        rows.append([k, mk.sum() * px * px, np.percentile(ra[mk], 95) * NM, np.percentile(rb[mk], 95) * NM, np.percentile(rv[mk], 95) * NM,
                     np.median(ra[mk]) * NM, np.median(rb[mk]) * NM])
    rows = np.array(rows)
    tall = rows[:, 2] > 60
    dom = ~tall
    out["polymer_domains"] = {
        "n_domains": int(dom.sum()), "n_tall": int(tall.sum()), "gain": g, "height_def": "p95 of height above a 3 um rolling background inside each AFM object",
        "domains_afm_median_nm": float(np.median(rows[dom, 2])), "domains_bsd_median_nm": float(np.median(rows[dom, 3])),
        "domains_vendor_median_nm": float(np.median(rows[dom, 4])), "domains_corr": float(np.corrcoef(rows[dom, 2], rows[dom, 3])[0, 1]),
        "domains_bsd_over_afm_median": float(np.median(rows[dom, 3] / rows[dom, 2])),
        "tall_afm_median_nm": float(np.median(rows[tall, 2])) if tall.any() else None,
        "tall_bsd_median_nm": float(np.median(rows[tall, 3])) if tall.any() else None,
        "tall_corr": float(np.corrcoef(rows[tall, 2], rows[tall, 3])[0, 1]) if tall.sum() > 2 else None,
        "tall_bsd_over_afm_median": float(np.median(rows[tall, 3] / rows[tall, 2])) if tall.any() else None,
        "rows": rows.tolist(), "columns": ["label", "area_um2", "afm_p95_nm", "bsd_p95_nm", "vendor_p95_nm", "afm_median_nm", "bsd_median_nm"]}
    print(f"[q4] polymer fine objects: {({k: v for k, v in out['polymer_domains'].items() if k not in ('rows',)})}", flush=True)
    # contact-mode AFM for the same domains (load dependence)
    afc, _, _ = C.afm_on_grid(s, f, "contact")
    rc = rel3(afc)
    out["polymer_domains"]["domains_contact_afm_median_nm"] = float(np.median([np.percentile(rc[L == k], 95) * NM for k in rows[dom, 0].astype(int)]))
    C._reconstruct.cache_clear()
    # ---------------- polymer broad step / vendor mound
    s, f = "polymer", "broad"
    r0 = C._reconstruct(s, f, False)
    r1 = C._reconstruct(s, f, True)
    px = float(r0.pixel_size_um[0])
    afm, _, valid = C.afm_on_grid(s, f)
    reg = C.afm_array_to_grid(np.load(C.AFM_OUT / "seg_polymer_broad_raised_region.npy").astype(float), s, f) > 0.5
    fin = np.isfinite(afm)
    e = int(round(0.44 / px))
    inside = ndi.binary_erosion(reg, iterations=e) & valid
    outside = ~ndi.binary_dilation(reg, iterations=e) & valid

    def step(h):
        return float(np.nanmedian(h[inside]) - np.nanmedian(h[outside])) * NM
    pg = prior_gain(s, f)
    m_ov = valid & np.isfinite(r0.height)
    right, top = half_mask(m_ov, "right"), half_mask(m_ov, "top")
    d = {"afm_step_nm": step(afm), "n_inside": int(inside.sum()), "n_outside": int(outside.sum()),
         "gain_note": "band gains (0.5-8 um): 'all' = whole overlap; right/top halves contain little of the raised region"}
    gains_ = {}
    for nm_, r_ in (("no_leak", r0), ("leak_corrected", r1)):
        ga, gr, gt_ = band_gain(r_.height, afm, m_ov, px), band_gain(r_.height, afm, right, px), band_gain(r_.height, afm, top, px)
        gains_[nm_] = ga
        d[nm_] = {"gain_all": ga, "gain_right_half": gr, "gain_top_half": gt_, "step_nm_gain_all": step(ga * r_.height),
                  "step_nm_gain_right_half": step(gr * r_.height), "step_nm_gain_top_half": step(gt_ * r_.height),
                  "step_nm_prior_gain": step(pg * r_.height)}
    gva, gvr = band_gain(r0.vendor_height, afm, m_ov, px), band_gain(r0.vendor_height, afm, right, px)
    d["vendor"] = {"step_raw_um": step(r0.vendor_height) / NM, "gain_all": gva, "step_nm_gain_all": step(gva * r0.vendor_height),
                   "gain_right_half": gvr, "step_nm_gain_right_half": step(gvr * r0.vendor_height)}
    # whole-field mound: dark-region minus bright-film median over the full BSD field (no AFM needed)
    c = ndi.gaussian_filter(np.nan_to_num(r0.contrast), 1.0 / px)
    from skimage.filters import threshold_otsu
    dark = c < threshold_otsu(c[np.isfinite(r0.height)])
    dk = ndi.binary_erosion(dark, iterations=int(1 / px)); br = ~ndi.binary_dilation(dark, iterations=int(1 / px))
    mound = lambda h: float(np.nanmedian(h[dk]) - np.nanmedian(h[br]))
    d["full_field_dark_minus_bright"] = {"vendor_raw_um": mound(r0.vendor_height), "vendor_range_um": float(np.nanmax(r0.vendor_height) - np.nanmin(r0.vendor_height)),
                                         "no_leak_prior_gain_um": mound(pg * r0.height), "leak_corrected_prior_gain_um": mound(pg * r1.height),
                                         "no_leak_fitted_gain_um": mound(gains_["no_leak"] * r0.height),
                                         "leak_corrected_fitted_gain_um": mound(gains_["leak_corrected"] * r1.height),
                                         "dark_region_fraction": float(dark.mean()),
                                         "afm_covers_fraction_of_dark_region": float((dark & fin).sum() / dark.sum())}
    # film-thickness proxy: BSD sum contrast x (AFM height per unit contrast, 0.5-8 um band, this AFM window)
    cc = np.where(r0.model.bad, np.nan, r0.contrast)
    kc = C.band_gains(cc, afm, m_ov & np.isfinite(cc), px)[CB]
    thick = kc["gain"] * np.nan_to_num(cc)
    d["thickness_proxy"] = {"um_per_unit_contrast": kc["gain"], "um_per_unit_contrast_reverse": kc["gain_reverse"], "r_0p5_8um": kc["r"],
                            "step_nm_in_afm_window": step(thick), "step_nm_in_afm_window_reverse": step(thick * kc["gain_reverse"] / kc["gain"]),
                            "full_field_dark_minus_bright_um": mound(thick),
                            "full_field_dark_minus_bright_um_reverse": mound(thick * kc["gain_reverse"] / kc["gain"])}
    d["full_field_dark_minus_bright"]["vendor_x_vendor_factor_um"] = mound(gva * r0.vendor_height)
    out["polymer_broad_step"] = d
    np.save(OUT / "q4_broad_maps.npy", np.stack([afm, gains_["no_leak"] * r0.height, gains_["leak_corrected"] * r1.height,
                                                 r0.vendor_height, thick]).astype(np.float32))
    print(f"[q4] broad step: {d}", flush=True)
    C._reconstruct.cache_clear()
    jdump(out, PARTS / "q4.json")


# ============================================================================ Q5
CUT = C.ERROR_MODEL_CUTOFFS_UM


def field_error_data(s, f, lk, gain):
    """Residual e = AFM - (gain * h + plane): calibration gain (0.5-8 um band) and a plane fitted on
    the whole overlap (3 parameters), high-passed per cut-off; features for the whole field."""
    r = C._reconstruct(s, f, lk)
    px = float(r.pixel_size_um[0])
    afm, _, valid = C.afm_on_grid(s, f)
    m = valid & np.isfinite(r.height)
    ny, nx = m.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    X = np.c_[np.ones(m.sum()), xx[m], yy[m]]
    c, *_ = np.linalg.lstsq(X, afm[m] - gain * r.height[m], rcond=None)
    cal = gain * r.height + c[0] + c[1] * xx + c[2] * yy
    e = np.where(m, afm - cal, np.nan)
    d = {"r": r, "px": px, "m": m, "gain": float(gain), "e": e, "afm": afm, "e_hp": {}, "F": {}}
    for lc in CUT:
        d["e_hp"][lc] = np.where(m, C.highpass(np.where(m, e, 0.0), m, px, lc), np.nan)
        d["F"][lc] = C.error_features(r, px, lc).astype(np.float32)
    return d


def run_q5():
    q2 = load_part("q2")["scores"]
    calib = load_part("calibration")
    out = {"fields": {}, "lofo": {}}
    em_json = {}
    data = {}
    for s, f in C.FIELDS:
        lk = calib[fkey(s, f)]["leak_correction"]
        D = field_error_data(s, f, lk, calib[fkey(s, f)]["gain"])
        r, px, m = D["r"], D["px"], D["m"]
        fo = {"gain": D["gain"], "leak_correction": lk, "cutoffs": {}}
        beta_all = {}
        for lc in CUT:
            e, F = D["e_hp"][lc], D["F"][lc]
            stride = max(4, int(round(0.25 * lc / px)))
            folds = []
            for fn, A, sn, B in C._folds(m):
                mdl = C.fit_error_model(F, e, A, stride=stride)
                sig = C.predict_sigma(F, mdl["beta"])
                st = C.calibration_stats(e, sig, B)
                const = C.fit_error_model(F[:0], e, A, stride=stride)       # intercept only
                stc = C.calibration_stats(e, C.predict_sigma(F[:0], const["beta"]) * np.ones_like(e), B)
                folds.append({"fit_half": fn, "score_half": sn, "model": st, "constant_sigma": stc, "beta": mdl["beta"]})
            full = C.fit_error_model(F, e, m, stride=stride)
            beta_all[lc] = full["beta"]
            # effective number of independent samples in a half: area / (correlation area ~ (cutoff/2)^2)
            n_eff_half = float(m.sum() * px * px / 2 / (lc / 2) ** 2)
            fo["cutoffs"][f"{lc:g}"] = {
                "coverage_68": float(np.mean([x["model"]["coverage_68"] for x in folds])),
                "coverage_95": float(np.mean([x["model"]["coverage_95"] for x in folds])),
                "coverage_68_constant": float(np.mean([x["constant_sigma"]["coverage_68"] for x in folds])),
                "coverage_95_constant": float(np.mean([x["constant_sigma"]["coverage_95"] for x in folds])),
                "spearman": float(np.mean([x["model"]["spearman_abs_e_sigma"] for x in folds])),
                "rms_z": float(np.mean([x["model"]["rms_z"] for x in folds])),
                "rms_error_nm": float(np.sqrt(np.nanmean(e[m] ** 2)) * NM),
                "n_eff_per_half": n_eff_half, "folds": folds, "beta_full": full["beta"]}
            print(f"[q5] {s}/{f} cut {lc:g} um: cov68 {fo['cutoffs'][f'{lc:g}']['coverage_68']:.3f} (const "
                  f"{fo['cutoffs'][f'{lc:g}']['coverage_68_constant']:.3f}), cov95 {fo['cutoffs'][f'{lc:g}']['coverage_95']:.3f}, "
                  f"spearman {fo['cutoffs'][f'{lc:g}']['spearman']:.2f}, rms {fo['cutoffs'][f'{lc:g}']['rms_error_nm']:.1f} nm, n_eff {n_eff_half:.0f}", flush=True)
        # structure function of the held-out residual (nuisance fitted on the other half), ours / vendor / AFM signal / AFM floor
        mname = "bsd_poisson_leak" if lk else "bsd_poisson"
        sfun = {}
        ny, nx = m.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        rr, cc = np.nonzero(m)
        xc = (xx - cc.mean()) * px; yc = (yy - rr.mean()) * px
        for meth, pred in ((mname, r.height), ("vendor", r.vendor_height), ("zero", np.zeros_like(r.height))):
            acc = []
            for fn, A, sn, B in C._folds(m & np.isfinite(pred)):
                p = C._nuisance_fit(D["afm"], np.nan_to_num(pred), A, xc, yc, "gain+plane")
                e_ = D["afm"] - (p["gain"] * np.nan_to_num(pred) + p["offset"] + p["tilt_x_per_um"] * xc + p["tilt_y_per_um"] * yc)
                acc.append(C.structure_function(e_, B, px))
            sfun[meth] = {L: float(np.mean([a[L]["rms_nm"] for a in acc if L in a])) for L in acc[0]}
        dd = C.afm_diff_on_grid(s, f)
        if dd is not None:
            okd = m & np.isfinite(dd)
            sfun["afm_floor_d_over_2"] = {L: v["rms_nm"] for L, v in C.structure_function(dd / 2, okd, px).items()}
        fo["structure_function_nm"] = sfun
        fo["baseline_sigma_nm"] = sfun[mname]
        print(f"[q5] {s}/{f} structure fn: {sfun}", flush=True)
        # trust maps over the whole field
        u_g = float(calib[fkey(s, f)]["gain_rel_sigma_total"])
        hc = D["gain"] * r.height
        hc = hc - np.nanmean(hc)
        maps = C.error_model_maps(s, f, hc, r, beta_all, px, u_g)
        maps_model_only = C.error_model_maps(s, f, hc, r, beta_all, px, 0.0)
        fin_afm = np.isfinite(D["afm"])
        fo["trust_map_stats_nm"] = {f"{lc:g}": {"median_inside_afm": float(np.nanmedian(maps[lc][fin_afm])) * NM,
                                                "median_outside_afm": float(np.nanmedian(maps[lc][~fin_afm])) * NM,
                                                "p95_outside_afm": float(np.nanpercentile(maps[lc][~fin_afm], 95)) * NM,
                                                "median_model_only_inside_afm": float(np.nanmedian(maps_model_only[lc][fin_afm])) * NM}
                                    for lc in CUT}
        fo["gain_rel_sigma_total"] = u_g
        for lc in CUT:
            np.save(OUT / f"trust_sigma_{s}_{f}_cut{lc:g}um.npy", maps[lc].astype(np.float32))
        np.save(OUT / f"calibrated_height_{s}_{f}.npy", hc.astype(np.float32))
        em_json[fkey(s, f)] = {"leak_correction": lk, "gain": D["gain"], "beta_by_cutoff": {f"{lc:g}": beta_all[lc] for lc in CUT},
                               "feature_names": list(C.FEATURE_NAMES), "baseline_sigma_nm": sfun[mname], "gain_rel_sigma_total": u_g}
        out["fields"][fkey(s, f)] = fo
        data[(s, f)] = {"F": D["F"], "e_hp": D["e_hp"], "m": D["m"], "px": px}
        C._reconstruct.cache_clear()
    # leave-one-field-out: pooled model of the two other fields applied here (no AFM on this field)
    for s, f in C.FIELDS:
        res = {}
        for lc in CUT:
            Fs, es, ms = [], [], []
            for (s2, f2), d in data.items():
                if (s2, f2) == (s, f):
                    continue
                stride = max(4, int(round(0.25 * lc / d["px"])))
                sub = np.zeros_like(d["m"]); sub[::stride, ::stride] = True
                sel = d["m"] & sub & np.isfinite(d["e_hp"][lc])
                Fs.append(d["F"][lc][:, sel]); es.append(d["e_hp"][lc][sel])
            Fp = np.concatenate(Fs, 1)[:, :, None]; ep = np.concatenate(es)[:, None]
            mdl = C.fit_error_model(Fp, ep, np.ones(ep.shape, bool), stride=1)
            d = data[(s, f)]
            sig = C.predict_sigma(d["F"][lc], mdl["beta"])
            res[f"{lc:g}"] = {**{k: v for k, v in C.calibration_stats(d["e_hp"][lc], sig, d["m"]).items() if k != "reliability"},
                              "beta": mdl["beta"]}
            em_json[fkey(s, f)].setdefault("lofo_beta_by_cutoff", {})[f"{lc:g}"] = mdl["beta"]
        out["lofo"][fkey(s, f)] = res
        print(f"[q5] LOFO {s}/{f}: " + ", ".join(f"{k}: cov68 {v['coverage_68']:.2f} cov95 {v['coverage_95']:.2f} rho {v['spearman_abs_e_sigma']:.2f}" for k, v in res.items()), flush=True)
    jdump(out, PARTS / "q5.json")
    jdump(em_json, OUT / "error_model.json")


# ============================================================================ Q6
def run_q6():
    calib = load_part("calibration")
    em = json.loads((OUT / "error_model.json").read_text())
    out = {}
    for s, f in C.FIELDS:
        lk = calib[fkey(s, f)]["leak_correction"]
        r = C._reconstruct(s, f, lk)
        px = float(r.pixel_size_um[0])
        # placement map from the leave-one-field-out model (no AFM of this field used), cut-off 8 um
        F = C.error_features(r, px, 8.0)
        sig = C.predict_sigma(F, em[fkey(s, f)]["lofo_beta_by_cutoff"]["8"])
        t0 = time.time()
        res = C.fusion_curve(s, f, sigma_map=sig, leak_correction=lk)
        res["free_offsets"] = C.fusion_curve(s, f, leak_correction=lk, placements=("uniform",), afm_only=False,
                                             free_line_offsets=True)["results"]["uniform"]
        # the same with the field's dominant feature removed from the AFM (kept lines carry no AFM there and it
        # is not scored): the value of fusion on the ordinary ground around it (fimi.calibrate.fusion_lookup default)
        ex = C.dominant_feature_mask(s, f)
        dx = C.fusion_curve(s, f, sigma_map=sig, leak_correction=lk, placements=("uniform",), exclude=ex)
        dx["feature"] = C.DOMINANT_FEATURE[(s, f)][0]
        dx["mask_definition"] = C.DOMINANT_FEATURE[(s, f)][1]
        cu = lambda d_: [(x["n"], x["time_s"], x["rms_nm"]) for x in d_]
        dx["benefit"] = C.fusion_benefit(cu(dx["results"]["uniform"]), cu(dx["afm_only"]["uniform"]))
        res["benefit"] = C.fusion_benefit(cu(res["results"]["uniform"]), cu(res["afm_only"]["uniform"]))
        res["dominant_feature_excluded"] = dx
        print(f"[q6] {s}/{f} without {dx['feature']}: uniform " + ", ".join(f"{x['n']}:{x['rms_nm']:.1f}" for x in dx["results"]["uniform"]) +
              "; afm-only: " + ", ".join(f"{x['n']}:{x['rms_nm']:.1f}" for x in dx["afm_only"]["uniform"]) +
              f"; benefit (median AFM-only / fused, N 3-16) all {res['benefit']['median_ratio']:.2f}, "
              f"without {dx['benefit']['median_ratio']:.2f}", flush=True)
        out[fkey(s, f)] = res
        print(f"[q6] {s}/{f}: {time.time() - t0:.0f} s; period {res['line_period_s']} s; " +
              "; ".join(f"{pl}: " + ", ".join(f"{x['n']}:{x['rms_nm']:.1f}" for x in v) for pl, v in res["results"].items()) +
              "; afm-only: " + ", ".join(f"{x['n']}:{x['rms_nm']:.1f}" for x in res["afm_only"]["uniform"]) +
              "; free offsets: " + ", ".join(f"{x['n']}:{x['rms_nm']:.1f}" for x in res["free_offsets"]), flush=True)
        C._reconstruct.cache_clear()
    jdump(out, PARTS / "q6.json")


# ============================================================================ figures
def imshow(ax, a, title, px, cmap="viridis", sym=False, pct=(1, 99), cb=True, unit="nm"):
    v = a[np.isfinite(a)]
    if v.size == 0:
        return
    lo, hi = np.percentile(v, pct)
    if sym:
        m = max(abs(lo), abs(hi)); lo, hi = -m, m
    im = ax.imshow(a, cmap=cmap, vmin=lo, vmax=hi, extent=(0, a.shape[1] * px, a.shape[0] * px, 0), interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x (um)", fontsize=8); ax.tick_params(labelsize=7)
    if cb:
        c = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02); c.ax.tick_params(labelsize=7); c.set_label(unit, fontsize=7)


def fig_maps():
    q2 = load_part("q2")["scores"]
    calib = load_part("calibration")
    for s, f in C.FIELDS:
        lk = calib[fkey(s, f)]["leak_correction"]
        r = C._reconstruct(s, f, lk)
        px = float(r.pixel_size_um[0])
        afm, _, valid = C.afm_on_grid(s, f)
        sc = q2[f"{s}/{f}/afm"]["methods"]
        mname = "bsd_poisson_leak" if lk else "bsd_poisson"
        m = valid & np.isfinite(r.height)
        sl = crop_box(np.isfinite(afm), 0)
        ny, nx = afm.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        rr, cc = np.nonzero(m)
        xc = (xx - cc.mean()) * px; yc = (yy - rr.mean()) * px
        cals = {}
        for k, pred in ((mname, r.height), ("vendor", r.vendor_height)):
            p = sc[k]["in_sample"]
            cals[k] = p["gain"] * pred + p["offset_um"] + p["tilt_x_per_um"] * xc + p["tilt_y_per_um"] * yc
        A = np.where(np.isfinite(afm), afm, np.nan)[sl] * NM
        fig, axs = plt.subplots(2, 3, figsize=(15, 9.5))
        lo, hi = np.nanpercentile(A, (1, 99.5))
        for ax, a, t in ((axs[0, 0], A, "AFM (registered, raw-channel ground truth)"),
                         (axs[0, 1], cals[mname][sl] * NM, f"BSD {'Poisson + leak corr.' if lk else 'Poisson'} x {sc[mname]['in_sample']['gain']:.2f}"),
                         (axs[0, 2], cals["vendor"][sl] * NM, f"vendor height x {sc['vendor']['in_sample']['gain']:.2f}")):
            im = ax.imshow(a, cmap="viridis", vmin=lo, vmax=hi, extent=(0, a.shape[1] * px, a.shape[0] * px, 0), interpolation="nearest")
            ax.set_title(t + " (gain+plane in-sample)", fontsize=9); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02).set_label("nm", fontsize=7)
        e1 = np.where(m, afm - cals[mname], np.nan)[sl] * NM
        e2 = np.where(m & np.isfinite(r.vendor_height), afm - cals["vendor"], np.nan)[sl] * NM
        imshow(axs[1, 0], e1, "AFM - BSD (ours), AFM-valid pixels", px, "RdBu_r", sym=True)
        imshow(axs[1, 1], e2, "AFM - vendor", px, "RdBu_r", sym=True)
        hp = C.highpass(np.where(m, afm - cals[mname], 0), m, px, 2.0)
        imshow(axs[1, 2], np.where(m, hp, np.nan)[sl] * NM, "AFM - BSD, wavelengths < 2 um", px, "RdBu_r", sym=True)
        fig.suptitle(f"{s} {f}: AFM vs BSD height on the BSD grid (crop to the AFM footprint)", fontsize=11)
        fig.tight_layout()
        fig.savefig(OUT / f"q2_maps_{s}_{f}.png", dpi=110); plt.close(fig)
        C._reconstruct.cache_clear()


def fig_q2():
    q2 = load_part("q2")["scores"]
    bands = q2[tkey(TARGETS[0])]["bands"]
    show = ["bsd_poisson", "bsd_poisson_leak", "bsd_fc", "vendor", "se", "bsd_sum", "bsd_poisson_leak+sum", "zero"]
    cols = plt.cm.tab10(np.arange(len(show)))
    fig, axs = plt.subplots(2, len(TARGETS), figsize=(20, 8.5), sharey="row")
    cats = ["all", "all,\nplane-free"] + bands
    x = np.arange(len(cats))
    w = 0.8 / (len(show) + 1)
    for j, t in enumerate(TARGETS):
        res = q2[tkey(t)]
        ceil = res["afm_ceiling"]
        for i, mth in enumerate(show):
            h = res["methods"][mth]["holdout"]
            rg = res["methods"][mth]["registration"]
            rv = [h["r"], h["r_datum_free"]] + [h["band"][b]["r"] for b in bands]
            ev = [h["rmse_nm"], h["rmse_nm_datum_free"]] + [h["band"][b]["rmse_nm"] for b in bands]
            rerr = [rg["r"]["std"], rg["r_datum_free"]["std"]] + [rg["band"][b]["r"]["std"] for b in bands]
            eerr = [rg["rmse_nm"]["std"], rg["rmse_nm_datum_free"]["std"]] + [rg["band"][b]["rmse_nm"]["std"] for b in bands]
            axs[0, j].bar(x + (i - len(show) / 2) * w, np.nan_to_num(rv), w, yerr=np.nan_to_num(rerr), color=cols[i], label=MLABEL[mth], capsize=1.5)
            axs[1, j].bar(x + (i - len(show) / 2) * w, ev, w, yerr=eerr, color=cols[i], capsize=1.5)
        cr = [ceil["r"], ceil["r"]] + [ceil["band"][b]["r"] for b in bands]
        ce = [ceil["rmse_nm"], ceil["rmse_nm"]] + [ceil["band"][b]["rmse_nm"] for b in bands]
        afr = [res["methods"]["zero"]["holdout"]["rmse_nm_datum_free"]] + [res["methods"]["zero"]["holdout"]["band"][b]["afm_rms_nm"] for b in bands]
        axs[0, j].scatter(x + (len(show) / 2) * w, cr, marker="_", s=300, color="k", zorder=5, label="AFM ceiling (trace/retrace)")
        axs[1, j].scatter(x + (len(show) / 2) * w, ce, marker="_", s=300, color="k", zorder=5)
        axs[1, j].scatter(x[1:] + (len(show) / 2) * w, afr, marker="o", s=14, facecolor="none", edgecolor="k", zorder=5, label="AFM rms (signal)")
        axs[0, j].set_title(TLABEL[t], fontsize=10)
        for a in axs[:, j]:
            a.set_xticks(x); a.set_xticklabels(["all", "all,\nplane-free"] + [b + " um" for b in bands], fontsize=8)
        axs[0, j].axhline(0, color="k", lw=0.5)
        axs[1, j].set_yscale("log")
    axs[0, 0].set_ylabel("held-out Pearson r"); axs[1, 0].set_ylabel("held-out RMSE (nm)")
    h0, l0 = axs[0, 0].get_legend_handles_labels(); h1, l1 = axs[1, 0].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="lower center", ncol=5, fontsize=8)
    fig.suptitle("Q2: agreement with AFM on the held-out half (gain + plane fitted on the other half; 4 folds averaged; 'plane-free': "
                 "best plane removed on the scored half). Error bars: spread over registration draws.", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "q2_agreement_bands.png", dpi=110); plt.close(fig)


def fig_q1_q3():
    q2 = load_part("q2")
    q3 = load_part("q3")
    fig, axs = plt.subplots(1, 4, figsize=(23, 5.5))
    # polarity: fold gains / prior per target and method
    ax = axs[0]
    k = 0
    ticks = []
    for t in TARGETS:
        for m, c in (("bsd_poisson", "C0"), ("bsd_poisson_leak", "C1"), ("vendor", "C3")):
            d = q2["polarity"][tkey(t)][m]
            pg = prior_gain(t[0], t[1]) if m != "vendor" else 1.0
            ax.scatter([k] * 4, np.array(d["fold_gains"]) / pg, color=c, s=14)
            ax.scatter([k], [d["in_sample_gain"] / pg], color=c, marker="D", s=40, edgecolor="k")
            k += 1
        ticks.append((k - 2, TLABEL[t].replace(" (", "\n(")))
        k += 1
    ax.axhline(0, color="k", lw=0.8); ax.axhline(1, color="gray", ls=":", lw=0.8)
    ax.set_xticks([p for p, _ in ticks]); ax.set_xticklabels([l for _, l in ticks], fontsize=7)
    ax.set_ylabel("fitted gain / Lambertian prior 1/K (vendor: AFM um per vendor 'um')")
    ax.set_title("Q1: broadband gain (+ plane) per fold (dots), in-sample (diamond); all > 0\nblue: BSD Poisson, orange: + leak corr., red: vendor", fontsize=9)
    # transfer function: band gains / prior
    ax = axs[1]
    for i, (fk, d) in enumerate(q3["fields"].items()):
        bands = list(d["band_gains"])
        pg = d["prior_1_over_K"]
        g = np.array([d["band_gains"][b]["gain"] for b in bands]) / pg
        g2 = np.array([d["band_gains"][b]["gain_reverse"] for b in bands]) / pg
        rr = np.array([d["band_gains"][b]["r"] for b in bands])
        xx = np.arange(len(bands)) + (i - 1) * 0.22
        ok = rr > 0.5
        ax.vlines(xx[ok], g[ok], g2[ok], color=f"C{i}", lw=3, alpha=0.5)
        ax.scatter(xx, g, color=f"C{i}", label=f"{fk} (forward; bar to reverse where r > 0.5)", s=25)
        for xi, gi, ri in zip(xx, g, rr):
            ax.annotate(f"r={ri:.2f}", (xi, gi), fontsize=6, xytext=(2, -9), textcoords="offset points")
    ax.set_xticks(range(len(bands))); ax.set_xticklabels([b + " um" for b in bands], fontsize=8)
    ax.axhline(1, color="gray", ls=":"); ax.set_ylim(0, 3.5)
    ax.set_ylabel("band gain / prior 1/K"); ax.legend(fontsize=7)
    ax.set_title("Q3: gain per wavelength band (AFM on BSD regression, in-sample)", fontsize=9)
    # material gains
    ax = axs[2]
    k = 0; labels = []
    for i, (fk, d) in enumerate(q3["fields"].items()):
        pg = d["prior_1_over_K"]
        for name, v in d["material_gains"].items():
            ax.errorbar([k], [v["gain"] / pg], yerr=[[(v["gain"] - v["gain_p16"]) / pg], [(v["gain_p84"] - v["gain"]) / pg]], fmt="o", color=f"C{i}", capsize=3)
            ax.scatter([k], [v["gain_reverse"] / pg], marker="x", color=f"C{i}")
            labels.append(f"{fk}\n{name[:26]}")
            k += 1
        k += 0.5
    ax.set_xticks([i for i in np.arange(k) if True][:0])
    pos = []
    k = 0
    for fk, d in q3["fields"].items():
        for _ in d["material_gains"]:
            pos.append(k); k += 1
        k += 0.5
    ax.set_xticks(pos); ax.set_xticklabels(labels, fontsize=6, rotation=30, ha="right")
    ax.axhline(1, color="gray", ls=":")
    ax.set_ylabel("slope gain / prior (o: forward, 68% block bootstrap; x: reverse)")
    ax.set_title("Q3: gain per material class (slope space, 0.5-8 um)", fontsize=9)
    # transfer of gains between fields: held-out plane-free RMSE relative to the field's own calibration gain
    ax = axs[3]
    tcol = {"own_band_gain": "C0", "prior_1_over_K": "C7", "from_brass_main": "C1", "from_polymer_fine": "C2", "from_polymer_broad": "C4"}
    for i, (fk, d) in enumerate(q3["transfer"].items()):
        own = d["own_band_gain"]["holdout_rmse_nm_datum_free"]
        names = list(d)
        for j, nm_ in enumerate(names):
            v = d[nm_]
            ax.bar(i + (j - len(names) / 2 + 0.5) * 0.2, v["holdout_rmse_nm_datum_free"] / own, 0.18, color=tcol.get(nm_, "k"),
                   label=nm_.replace("_", " "))
            ax.annotate(f"{v['gain']:.2f}", (i + (j - len(names) / 2 + 0.5) * 0.2, v["holdout_rmse_nm_datum_free"] / own), fontsize=6,
                        ha="center", va="bottom")
    ax.set_xticks(range(len(q3["transfer"]))); ax.set_xticklabels([f"target {k}" for k in q3["transfer"]], fontsize=8)
    ax.axhline(1, color="gray", ls=":")
    ax.set_ylabel("held-out plane-free RMSE / own-gain RMSE")
    ax.set_title("Q3/Task 4: transferring a gain (number on bar) between fields\n(other fields' gain/prior ratio x this field's prior)", fontsize=9)
    h, l = ax.get_legend_handles_labels(); uniq = dict(zip(l, h)); ax.legend(uniq.values(), uniq.keys(), fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "q1_q3_gains.png", dpi=110); plt.close(fig)


def fig_q4():
    q4 = load_part("q4")
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    # pit profile
    prof = np.load(OUT / "q4_brass_pit_profiles.npy") * NM
    px = C.pixel_um("brass", "main")
    ax = axs[0, 0]
    x = np.arange(prof.shape[1]) * px
    for p_, lab, c in zip(prof, ["AFM", "BSD Poisson (gain fit w/o pit)", "vendor (gain fit w/o pit)", "BSD FC (calibration gain)"], ["k", "C0", "C3", "C2"]):
        base = np.nanmedian(p_)
        ax.plot(x, p_ - base, color=c, label=lab, lw=1)
    d = q4["brass_pit"]
    ax.set_title(f"brass pit, row through deepest AFM pixel. depth AFM {d['afm_depth_nm']:.0f} nm, BSD {d['bsd_depth_nm_gain_fit_without_pit']:.0f} nm, "
                 f"vendor {d['vendor_depth_nm_gain_fit_without_pit']:.0f} nm", fontsize=8)
    ax.set_xlabel("x (um)"); ax.set_ylabel("height (nm)"); ax.legend(fontsize=7)
    # scratches
    ax = axs[0, 1]
    pr = np.array(q4["brass_scratches"]["pairs"])
    ax.scatter(pr[:, 0], pr[:, 1], s=14)
    mx = max(pr.max(), 1) * 1.1
    ax.plot([0, mx], [0, mx], "k:", lw=0.8)
    sc = q4["brass_scratches"]
    ax.axhspan(-sc["bsd_null_depth_sd_nm"], sc["bsd_null_depth_sd_nm"], color="gray", alpha=0.2, label="BSD null (random positions) +-1 sd")
    ax.set_xlabel("AFM scratch depth (nm)"); ax.set_ylabel("BSD scratch depth (nm)")
    ax.set_title(f"brass scratches (n={sc['n_segments']}): median AFM {sc['afm_depth_median_nm']:.1f}, BSD {sc['bsd_depth_median_nm']:.1f} nm, r={sc['corr_per_segment']:.2f}", fontsize=8)
    ax.legend(fontsize=7)
    # polymer domains
    ax = axs[1, 0]
    rows = np.array(q4["polymer_domains"]["rows"])
    tall = rows[:, 2] > 60
    ax.scatter(rows[~tall, 2], rows[~tall, 3], s=14, label="domains (AFM <= 60 nm)")
    ax.scatter(rows[tall, 2], rows[tall, 3], s=20, marker="s", label="tall particles (AFM > 60 nm)")
    mx = rows[:, 2:4].max() * 1.1
    ax.plot([0, mx], [0, mx], "k:", lw=0.8)
    ax.set_xscale("symlog", linthresh=10); ax.set_yscale("symlog", linthresh=10)
    pdm = q4["polymer_domains"]
    ax.set_xlabel("AFM (FIRE) object height, p95 above 3 um background (nm)"); ax.set_ylabel("BSD object height (nm)")
    ax.set_title(f"polymer fine objects: domains median AFM {pdm['domains_afm_median_nm']:.0f} / BSD {pdm['domains_bsd_median_nm']:.0f} nm; "
                 f"tall AFM {pdm['tall_afm_median_nm']:.0f} / BSD {pdm['tall_bsd_median_nm']:.0f} nm", fontsize=8)
    ax.legend(fontsize=7)
    # broad step: diagonal profile across the field
    ax = axs[1, 1]
    mp = np.load(OUT / "q4_broad_maps.npy")
    pxb = C.pixel_um("polymer", "broad")
    raised = np.nan_to_num(mp[0], nan=-1) > 0.15
    row = int(np.argmax(raised.sum(1)))                   # the grid row crossing most of the raised region in the AFM window
    band = slice(max(row - 5, 0), row + 6)
    afm_cols = np.isfinite(mp[0][band]).all(0)
    ref = afm_cols & (np.arange(mp.shape[2]) > np.nonzero(afm_cols)[0].min() + int(15 / pxb))   # flat film >15 um into the window
    names = ["AFM", "BSD Poisson (no leak corr.) x band gain", "BSD Poisson + leak corr. x band gain", "vendor raw (claimed um)",
             "thickness proxy: BSD sum contrast x AFM-fitted um/contrast"]
    for k, (nm_, c, ls) in enumerate(zip(names, ["k", "C0", "C1", "C3", "C2"], ["-", "-", "-", "-", "--"])):
        v = np.nanmean(mp[k][band], 0) * NM
        v = v - np.nanmedian(v[ref])
        ax.plot(np.arange(v.size) * pxb, v, color=c, ls=ls, label=nm_, lw=1.2 if k == 0 else 1)
    ax.axvspan(0, np.nonzero(afm_cols)[0].min() * pxb, color="gray", alpha=0.12, label="outside the AFM footprint")
    d = q4["polymer_broad_step"]
    tp = d["thickness_proxy"]
    ax.set_title(f"polymer broad, row {row} (11-row mean) through the raised region; AFM covers "
                 f"{d['full_field_dark_minus_bright']['afm_covers_fraction_of_dark_region'] * 100:.0f}% of the dark region.\n"
                 f"Step in AFM window: AFM {d['afm_step_nm']:.0f} nm; thickness proxy {tp['step_nm_in_afm_window']:.0f}; BSD no corr. "
                 f"{d['no_leak']['step_nm_gain_all']:.0f}-{d['no_leak']['step_nm_gain_right_half']:.0f};\nleak-corr. "
                 f"{d['leak_corrected']['step_nm_gain_all']:.0f}-{d['leak_corrected']['step_nm_gain_right_half']:.0f}; vendor "
                 f"{d['vendor']['step_nm_gain_all']:.0f} nm (ranges: gain fitted on whole window / right half)", fontsize=7)
    ax.set_xlabel("x (um)"); ax.set_ylabel("height (nm), zero = flat film in the AFM window")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "q4_features.png", dpi=110); plt.close(fig)


def fig_q5():
    q5 = load_part("q5")
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.8))
    for i, (fk, d) in enumerate(q5["fields"].items()):
        for j, lc in enumerate(d["cutoffs"]):
            ax = axs[j] if j < 3 else None
            rel = np.array([[b["sigma_pred_nm"], b["rms_obs_nm"]] for fo in d["cutoffs"][lc]["folds"] for b in fo["model"]["reliability"]])
            ax.scatter(rel[:, 0], rel[:, 1], s=10, color=f"C{i}",
                       label=f"{fk}: cov68 {d['cutoffs'][lc]['coverage_68']:.2f}, cov95 {d['cutoffs'][lc]['coverage_95']:.2f}")
            ax.set_title(f"reliability, relief at wavelengths < {lc} um (held-out halves)", fontsize=9)
    for ax in axs[:3]:
        lim = ax.get_xlim()[1], ax.get_ylim()[1]
        m = max(lim)
        ax.plot([0, m], [0, m], "k:", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        for a_ in (ax.xaxis, ax.yaxis):
            a_.set_major_formatter(matplotlib.ticker.ScalarFormatter()); a_.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("predicted sigma (nm, decile bins)"); ax.set_ylabel("observed rms error (nm)")
        ax.legend(fontsize=6)
    ax = axs[3]
    for i, (fk, d) in enumerate(q5["fields"].items()):
        sf = d["structure_function_nm"]
        for meth, ls in ((m_, "-") for m_ in sf if m_.startswith("bsd")):
            L = np.array([float(k) for k in sf[meth]]); ax.plot(L, list(sf[meth].values()), ls, color=f"C{i}", marker="o", ms=3, label=f"{fk} BSD error")
        L = np.array([float(k) for k in sf["zero"]]); ax.plot(L, list(sf["zero"].values()), ":", color=f"C{i}", label=f"{fk} AFM signal")
        if "afm_floor_d_over_2" in sf:
            L = np.array([float(k) for k in sf["afm_floor_d_over_2"]]); ax.plot(L, list(sf["afm_floor_d_over_2"].values()), "--", color=f"C{i}", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("baseline L (um)"); ax.set_ylabel("rms of height difference over L (nm)")
    for a_ in (ax.xaxis, ax.yaxis):
        a_.set_major_formatter(matplotlib.ticker.ScalarFormatter()); a_.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title("height-difference error vs baseline (held out); dashed: AFM floor", fontsize=9)
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "q5_error_model.png", dpi=110); plt.close(fig)
    # trust maps
    fig, axs = plt.subplots(2, 3, figsize=(17, 10))
    for j, (s, f) in enumerate(C.FIELDS):
        px = C.pixel_um(s, f)
        hc = np.load(OUT / f"calibrated_height_{s}_{f}.npy") * NM
        sg = np.load(OUT / f"trust_sigma_{s}_{f}_cut2um.npy") * NM
        afm, _, _ = C.afm_on_grid(s, f)
        imshow(axs[0, j], hc - np.nanmedian(hc), f"{s} {f}: calibrated BSD height (whole field)", px, "viridis")
        imshow(axs[1, j], sg, f"predicted 1-sigma, relief < 2 um (incl. gain + z-scale)", px, "magma", pct=(1, 99.5))
        X = (np.arange(afm.shape[1]) + 0.5) * px; Y = (np.arange(afm.shape[0]) + 0.5) * px
        for ax in axs[:, j]:
            ax.contour(X, Y, np.isfinite(afm).astype(float), [0.5], colors="c", linewidths=0.8)   # axes already y-down (imshow extent)
    fig.suptitle("Q5: trust maps over the full BSD field (cyan: AFM footprint)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "q5_trust_maps.png", dpi=100); plt.close(fig)


def fig_q6():
    q6 = load_part("q6")
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (fk, d) in zip(axs, q6.items()):
        for pl, c in (("uniform", "C0"), ("random", "C1"), ("sigma", "C2")):
            if pl not in d["results"]:
                continue
            v = d["results"][pl]
            t = np.array([x["time_s"] for x in v]) / 60; e = np.array([x["rms_nm"] for x in v])
            es = np.array([x["rms_nm_std"] for x in v])
            ax.errorbar(np.maximum(t, 0.02), e, yerr=es, color=c, marker="o", ms=3, label=f"BSD + AFM lines ({pl})", capsize=2)
        v = d["afm_only"]["uniform"]
        ax.plot([x["time_s"] / 60 for x in v], [x["rms_nm"] for x in v], "k--", marker="s", ms=3, label="AFM lines only (interpolated)")
        v = d["free_offsets"]
        ax.plot([max(x["time_s"] / 60, 0.02) for x in v], [x["rms_nm"] for x in v], ":", color="C0", label="uniform, free line offsets")
        dx = d.get("dominant_feature_excluded")
        if dx:
            v = dx["results"]["uniform"]
            ax.plot([max(x["time_s"] / 60, 0.02) for x in v], [x["rms_nm"] for x in v], color="C4", marker="^", ms=3,
                    label=f"BSD + lines, without {dx['feature']}")
            v = dx["afm_only"]["uniform"]
            ax.plot([x["time_s"] / 60 for x in v], [x["rms_nm"] for x in v], "--", color="C4", marker="v", ms=3,
                    label=f"lines only, without {dx['feature']}")
        ax.axvline(d["full_frame_time_s"] / 60, color="gray", ls=":", lw=0.8)
        ceil = load_part("q2")["scores"][f"{fk}/afm"]["afm_ceiling"]["rmse_nm"]
        ax.axhline(ceil, color="gray", ls="--", lw=0.8, label=f"AFM repeatability (trace/retrace) {ceil:.1f} nm")
        ax.set_xscale("log"); ax.set_yscale("log")
        for a_ in (ax.xaxis, ax.yaxis):
            a_.set_major_formatter(matplotlib.ticker.ScalarFormatter()); a_.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_yticks([2, 3, 5, 10, 20, 50]); ax.set_xticks([0.02, 0.1, 1, 10]); ax.set_xticklabels(["N=0", "0.1", "1", "10"])
        ax.set_xlabel("AFM time (min) = lines x line period"); ax.set_ylabel("height error, plane removed (nm)")
        ax.set_title(f"{fk}: line period {d['line_period_s']:.0f} s, full frame {d['full_frame_time_s'] / 60:.1f} min (dotted)", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("Q6: value of sparse AFM. Error over held-back AFM pixels vs AFM time (N = 0 plotted at 0.02 min: BSD with the prior gain)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "q6_fusion_curve.png", dpi=110); plt.close(fig)


def fig_thickness():
    """Polymer: BSD sum contrast vs AFM height in the 0.5-8 um band (film-thickness signal)."""
    q3 = load_part("q3")
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    for ax, (s, f) in zip(axs, (("polymer", "fine"), ("polymer", "broad"), ("brass", "main"))):
        r = C._reconstruct(s, f, False)
        px = float(r.pixel_size_um[0])
        afm, _, valid = C.afm_on_grid(s, f)
        c = np.where(r.model.bad, np.nan, r.contrast)
        m = valid & np.isfinite(c)
        lo, hi = C.CALIBRATION_BAND_UM
        A = C.band_split(afm, m, px, (lo, hi))[CB]; P = C.band_split(np.where(m, c, 0), m, px, (lo, hi))[CB]
        ok = m & np.isfinite(A) & np.isfinite(P)
        sub = np.zeros_like(ok); sub[::3, ::3] = True
        ax.hexbin(P[ok & sub] * 100, A[ok & sub] * NM, gridsize=70, bins="log", cmap="Greys", mincnt=1)
        if s == "polymer":
            g = q3["fields"][fkey(s, f)]["bsd_sum_band_gains_vs_contrast"][CB]
            tg = q3["fields"][fkey(s, f)].get("thickness_gauge")
        else:
            g = C.band_gains(c, afm, m, px)[CB]
            tg = None
        xx = np.linspace(np.percentile(P[ok], 0.5), np.percentile(P[ok], 99.5), 10)
        ci = (f", 95 % CI {tg['ci95_nm_per_percent'][0]:.1f} to {tg['ci95_nm_per_percent'][1]:.1f}, n_eff {tg['n_eff']:.0f}"
              if tg else "")
        ax.plot(xx * 100, g["gain"] * xx * NM, "C3", label=f"forward {g['gain'] * 1e3 / 100:.1f} nm per % (r = {g['r']:.2f}{ci})")
        ax.plot(xx * 100, g["gain_reverse"] * xx * NM, "C3--", label=f"reverse {g['gain_reverse'] * 1e3 / 100:.1f} nm per %")
        if tg:
            ax.text(0.02, 0.02, f"offset-corrected contrast (0.048 removed); without the offset: "
                                f"{tg['without_dark_offset']['nm_per_percent']:.1f} nm per %", transform=ax.transAxes, fontsize=7)
        ax.set_xlabel("BSD sum contrast, 0.5-8 um band (% of mean signal)"); ax.set_ylabel("AFM height, 0.5-8 um band (nm)")
        ax.set_title(f"{s} {f}", fontsize=10); ax.legend(fontsize=8)
        C._reconstruct.cache_clear()
    fig.suptitle("BSD sum (offset-corrected composition channel) vs AFM height, 0.5-8 um band: in the polymer film on Si, darker = higher "
                 "in both fields; weak and of opposite sign in bulk brass", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "q3_polymer_thickness_contrast.png", dpi=110); plt.close(fig)


def run_fig():
    fig_q2(); fig_q1_q3(); fig_q4(); fig_thickness(); fig_q5(); fig_q6(); fig_maps()


# ============================================================================ summary
def run_summary():
    s = {"generated_by": "scripts/run_task2.py", "fields": [fkey(a, b) for a, b in C.FIELDS],
         "targets": [tkey(t) for t in TARGETS], "band_edges_um": list(C.BAND_EDGES_UM)}
    q2 = load_part("q2")
    if q2:
        s["q2_agreement"] = {}
        for t, res in q2["scores"].items():
            s["q2_agreement"][t] = {"n_pixels": res["n_pixels"], "afm_ceiling": res["afm_ceiling"], "registration_model": res["registration_model"],
                                    "methods": {m: {"holdout": v["holdout"], "in_sample": {k: x for k, x in v["in_sample"].items() if k != "band"},
                                                    "registration": {"r": v["registration"]["r"], "rmse_nm": v["registration"]["rmse_nm"],
                                                                     "gain": v["registration"]["gain"],
                                                                     "band": v["registration"]["band"]}}
                                                for m, v in res["methods"].items()}}
        s["q1_polarity"] = q2["polarity"]
        s["q2_agreement_without_dominant_feature"] = {
            t: {"n_pixels": res["n_pixels"], "dominant_feature": res["dominant_feature"],
                "methods": {m: {"holdout": v["holdout"], "in_sample": {k: x for k, x in v["in_sample"].items() if k != "band"}}
                            for m, v in res["methods"].items()}}
            for t, res in q2.get("scores_without_dominant_feature", {}).items()}
    s["leak_choice"] = load_part("leak_choice")
    s["calibration"] = load_part("calibration")
    q3 = load_part("q3")
    if q3:
        s["q3_gain"] = q3
    s["q4_features"] = load_part("q4")
    q5 = load_part("q5")
    if q5:
        s["q5_error_model"] = {"fields": {k: {kk: (vv if kk != "cutoffs" else {c: {x: y for x, y in cv.items() if x != "folds"} for c, cv in vv.items()})
                                              for kk, vv in v.items()} for k, v in q5["fields"].items()},
                               "lofo": q5["lofo"]}
    q6 = load_part("q6")
    if q6:
        s["q6_fusion"] = q6
    jdump(s, OUT / "summary.json")


SECTIONS = {"q2": run_q2, "q3": run_q3, "q4": run_q4, "q5": run_q5, "q6": run_q6, "fig": run_fig}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help=f"subset of {list(SECTIONS)}")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True); PARTS.mkdir(parents=True, exist_ok=True)
    todo = a.only or list(SECTIONS)
    for k in todo:
        t0 = time.time()
        print(f"=== {k}", flush=True)
        (SECTIONS[k] if k in SECTIONS else globals()[k])()       # also single figures, e.g. --only fig_q4
        run_summary()
        print(f"=== {k} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
