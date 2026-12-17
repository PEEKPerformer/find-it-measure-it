"""Tasks 1 and 4: per-feature contrast attribution on all four fields, ablations, validation,
confidence versus feature size, polymer contrast numbers, figures and a summary JSON.

    .venv/bin/python -I scripts/run_features.py [sample/field ...]

Writes outputs/features/:
    <sample>_<field>.csv, <sample>_<field>_labels.npy   (fimi.features.load_features reads these)
    overview_<sample>_<field>.png                        outlines colored by verdict
    card_<feature_id>.png                                evidence cards
    ablation.png, confidence_vs_size.png
    summary.json                                         every number quoted in
                                                         docs/findings/task1_task4_contrast.md
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

from fimi import features as F

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = F.OUT
CAUSES = ["topography", "composition", "both", "undetermined"]
COLOR = {"topography": "#1f77b4", "composition": "#d62728", "both": "#e377c2", "undetermined": "#ffd92f"}
ABLATIONS = {"no_afm": ("afm",), "no_eds": ("eds",), "no_bsd_slope": ("bsd_slope",)}
SIZE_BINS = [0, 0.5, 1, 2, 4, np.inf]
SIZE_LABELS = ["<0.5", "0.5-1", "1-2", "2-4", ">=4"]
CARD_KINDS = {("brass", "main"): ["pit", "scratch", "phase_region", "small_pit"],
              ("polymer", "fine"): ["domain", "bright_disc", "tall_particle"],
              ("polymer", "broad"): ["raised_region", "boundary", "dark_region", "particle"],
              ("wire", "60um"): ["filament", "cu_matrix", "gap", "void"]}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _write_json_atomic(path, obj):
    """Write summary.json through a temporary file + os.replace (other processes read it)."""
    import os
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(jsonable(obj), indent=1))
    os.replace(tmp, path)


def crosstab(a, b, rows=CAUSES, cols=CAUSES):
    t = pd.crosstab(pd.Categorical(a, rows), pd.Categorical(b, cols), dropna=False)
    return {r: {c: int(t.loc[r, c]) for c in cols} for r in rows}


def call(p, yes=F.DECIDE_YES):
    return np.where(p >= yes, "yes", np.where(p <= 1 - yes, "no", "unsure"))


# ----------------------------------------------------------------------------- per-field analyses

def ablations(df):
    out = {}
    for name, drop in ABLATIONS.items():
        ab = F.infer(df, drop=drop)
        changed = (ab.contrast_cause != df.contrast_cause)
        affected = np.ones(len(df), bool)
        if drop == ("afm",):
            affected = df.in_afm.to_numpy()
        elif drop == ("eds",):
            affected = df.in_eds.to_numpy() & ~df.eds_contrast.isna().to_numpy()
        elif drop == ("bsd_slope",):
            affected = df.in_bsd.to_numpy()
        n_aff = int(affected.sum())
        rcol = {"no_afm": "resolvable_afm", "no_eds": "resolvable_eds", "no_bsd_slope": "resolvable_bsd"}[name]
        res_ = affected & df[rcol].to_numpy(bool)
        out[name] = {
            "n_features": int(len(df)), "n_covered": n_aff,
            "verdict_changed": int(changed[affected].sum()),
            "verdict_changed_frac": float(changed[affected].mean()) if n_aff else None,
            "n_covered_resolvable": int(res_.sum()),
            "verdict_changed_resolvable": int(changed[res_].sum()),
            "verdict_changed_frac_resolvable": float(changed[res_].mean()) if res_.sum() else None,
            "n_covered_unresolvable": int((affected & ~res_).sum()),
            "verdict_changed_unresolvable": int(changed[affected & ~res_].sum()),
            "confidence_mean_full": float(df.confidence[affected].mean()) if n_aff else None,
            "confidence_mean_ablated": float(ab.confidence[affected].mean()) if n_aff else None,
            "undetermined_full": int((df.contrast_cause[affected] == "undetermined").sum()),
            "undetermined_ablated": int((ab.contrast_cause[affected] == "undetermined").sum()),
            "confusion_full_vs_ablated": crosstab(df.contrast_cause[affected], ab.contrast_cause[affected]),
        }
    return out


def direct_afm(df):
    """Direct AFM relief call: yes if |z| >= 3 on the mean relief or the extreme relief, no if both <= 1.5."""
    z1 = (df.afm_relief_mean_nm / np.hypot(df.afm_relief_sigma_nm, F.SYS["afm_nm"])).abs()
    z2 = df.get("afm_peak_z", pd.Series(np.nan, index=df.index)).abs()
    zz = np.fmax(z1, z2.fillna(0))
    return np.where(zz >= 3, "yes", np.where((z1 <= 1.5) & (z2.fillna(0) <= 1.5), "no", "unsure"))


def direct_eds(df):
    z = (df.eds_contrast / np.hypot(df.eds_contrast_sigma, np.where(df["sample"] == "brass", F.SYS["eds_brass"], F.SYS["eds_wire"]))).abs()
    zm = df.get("eds_minor_zmax", pd.Series(np.nan, index=df.index)).fillna(0)
    n = df.get("eds_minor_n", pd.Series(1, index=df.index)).fillna(1)
    zs = np.array([F.sidak_z(a, int(b)) for a, b in zip(zm, n)])
    return np.where((z >= 3) | (zs >= 3), "yes", np.where((z <= 1.5) & (zs <= 1.5), "no", "unsure"))


def validation(df):
    out = {}
    sel = df.in_afm & df.resolvable_afm & df.afm_relief_mean_nm.notna()
    if sel.sum():
        ab = F.infer(df[sel], drop=("afm",))
        out["no_afm_relief_call_vs_direct_afm"] = {
            "n": int(sel.sum()),
            "table": crosstab(call(ab.p_T.to_numpy()), direct_afm(df[sel]), ["yes", "no", "unsure"], ["yes", "no", "unsure"])}
        out["no_afm_verdict_vs_full_verdict"] = crosstab(ab.contrast_cause, df[sel].contrast_cause)
    sel = df.in_eds & df.resolvable_eds & df.eds_contrast.notna()
    if sel.sum():
        ab = F.infer(df[sel], drop=("eds",))
        out["no_eds_composition_call_vs_direct_eds"] = {
            "n": int(sel.sum()),
            "table": crosstab(call(ab.p_C.to_numpy()), direct_eds(df[sel]), ["yes", "no", "unsure"], ["yes", "no", "unsure"])}
        out["no_eds_verdict_vs_full_verdict"] = crosstab(ab.contrast_cause, df[sel].contrast_cause)
    return out


def confidence_vs_size(df):
    out = {}
    for m in ("afm", "eds", "bsd"):
        cov = df[f"in_{m}"].to_numpy()
        if cov.sum() == 0:
            continue
        r = df[f"res_ratio_{m}"].to_numpy()
        drop = {"afm": ("afm",), "eds": ("eds",), "bsd": ("bsd_slope",)}[m]
        ab = F.infer(df, drop=drop)
        rows = []
        for lo, hi, lab in zip(SIZE_BINS[:-1], SIZE_BINS[1:], SIZE_LABELS):
            s = cov & (r >= lo) & (r < hi)
            if s.sum() == 0:
                rows.append({"bin": lab, "n": 0})
                continue
            rows.append({"bin": lab, "n": int(s.sum()),
                         "confidence_full": float(df.confidence[s].mean()),
                         "confidence_without": float(ab.confidence[s].mean()),
                         "undetermined_frac": float((df.contrast_cause[s] == "undetermined").mean()),
                         "verdict_changed_without": float((ab.contrast_cause[s] != df.contrast_cause[s]).mean())})
        out[m] = rows
    return out


def kind_stats(df, cols):
    out = {}
    for k, d in df.groupby("kind"):
        e = {"n": int(len(d))}
        for c in cols:
            if c in d and d[c].notna().sum():
                v = d[c].dropna().astype(float)
                e[c] = {"median": float(v.median()), "q25": float(v.quantile(.25)), "q75": float(v.quantile(.75)), "n": int(v.size)}
        out[k] = e
    return out


# ----------------------------------------------------------------------------- physics side calculations

def reuter_eta(Z):
    """Backscatter coefficient fit eta(Z) (docs/literature.md, flagged UNVERIFIED-LEAD there)."""
    return -0.0254 + 0.016 * Z - 1.86e-4 * Z ** 2 + 8.3e-7 * Z ** 3


def polymer_eta():
    eC, eSi = reuter_eta(6), reuter_eta(14)
    # mass-fraction (Castaing) mixing, H contributes ~0 (the fit is negative at Z = 1)
    wC_ps, wC_pe = 96.0 / 104.15, 24.02 / 28.05
    return {"eta_C": eC, "eta_Si": eSi, "eta_PS": wC_ps * eC, "eta_PE": wC_pe * eC,
            "PE_vs_PS_rel": wC_pe / wC_ps - 1, "Si_vs_PS_ratio": eSi / (wC_ps * eC),
            "w_C_PS": wC_ps, "w_C_PE": wC_pe}


def brass_bsd_vs_zn(st, df, lab):
    """BSD sum contrast against EDS Zn fraction on EDS pixels, outside discrete features and flags."""
    ind = st.maps.get("eds_index")
    if ind is None:
        return {}
    disc = np.isin(lab, df.label_value[df.tier == "discrete"].to_numpy())
    disc = ndi.binary_dilation(disc, iterations=int(round(0.5 / st.px)))
    ok = np.isfinite(ind) & np.isfinite(st.maps["bsd_contrast"]) & ~disc & (st.maps["bsd_hard"] < 0.5)
    ii = ind[ok].astype(int)
    n = st.eds["shape"][0] * st.eds["shape"][1]
    cnt = np.bincount(ii, minlength=n)
    bs = np.bincount(ii, st.maps["bsd_contrast"][ok], minlength=n)
    good = cnt >= 0.8 * np.median(cnt[cnt > 0])
    y = bs[good] / cnt[good]
    x = st.eds["coord"][good]
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    A = np.stack([np.ones_like(x), x], 1)
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    H, W = st.eds["shape"]
    pid = np.flatnonzero(good)[m]
    r, c = pid // W, pid % W
    epx = math.sqrt(float(np.median(cnt[cnt > 0]))) * st.px      # EDS pixel pitch from work pixels per EDS pixel
    # Both maps are spatially smooth (phase regions microns across), so neighboring EDS pixels are not
    # independent. Interval 1: t-interval on the Clifford effective n of the two maps on the EDS grid.
    # Interval 2: block bootstrap with blocks of 3, 6 and 9 um. The widest is quoted.
    from fimi import spatial_stats as SS
    X = np.full((H, W), np.nan); Y = np.full((H, W), np.nan)
    X[r, c] = x; Y[r, c] = y
    neff = SS.effective_n(X, Y, np.isfinite(X) & np.isfinite(Y))
    ci_neff = SS.slope_ci_neff(x, y, neff)
    boot = {}
    for bum in (3.0, 6.0, 9.0):
        bsz = max(1, int(round(bum / epx)))
        blk = SS.block_ids(r, c, bsz)
        bb = SS.block_bootstrap(lambda idx: float(np.linalg.lstsq(A[idx], y[idx], rcond=None)[0][1]), blk, n_boot=400, seed=1)
        boot[f"{bum:g}um"] = bb
    # nuisance: a plane in position (a smooth BSD background, e.g. detector or charging gradient)
    xc, yc = (c - c.mean()) * epx, (r - r.mean()) * epx
    coef_pl = np.linalg.lstsq(np.c_[np.ones_like(x), x, xc, yc], y, rcond=None)[0]
    cis = [ci_neff["ci"]] + [v["ci"] for v in boot.values()]
    ci_wide = [float(min(ci[0] for ci in cis)), float(max(ci[1] for ci in cis))]
    eCu, eZn = reuter_eta(29), reuter_eta(30)
    pred = float((eZn - eCu) / (eCu + 0.35 * (eZn - eCu)))
    return {"n_eds_pixels": int(x.size), "slope_contrast_per_unit_zn_fraction": float(coef[1]),
            "slope_ci95": ci_wide,
            "slope_ci95_definition": "widest of: t-interval on Clifford effective n; block bootstrap with 3, 6, 9 um blocks",
            "slope_ci95_neff": ci_neff["ci"], "n_eff": neff,
            "slope_ci95_block_bootstrap": {k: v["ci"] for k, v in boot.items()},
            "slope_with_plane_nuisance": float(coef_pl[1]),
            "pearson_r": float(np.corrcoef(x, y)[0, 1]),
            "pearson_r_ci95_neff": SS.pearson_ci_neff(float(np.corrcoef(x, y)[0, 1]), neff),
            "zn_fraction_range_p5_p95": [float(np.percentile(x, 5)), float(np.percentile(x, 95))],
            "predicted_slope_reuter_atomic_fraction": pred,
            "reuter_prediction_inside_ci95": bool(ci_wide[0] <= pred <= ci_wide[1]),
            "measured_over_reuter": float(coef[1] / pred) if pred else None,
            "eta_Cu": eCu, "eta_Zn": eZn, "eds_pixel_um_assumed": epx}


SIGMA_PER_WAVELENGTH = 0.1874      # Gaussian low-pass with half power at wavelength lambda (fimi.calibrate)


def pixelwise_thickness_check(st, lab, df):
    """Independent check of the Task 2 claim (BSD sum tracks film height on the polymer): AFM height
    against BSD sum contrast on this module's registration (reference raster), both band-passed to
    0.5-8 um (difference of Gaussian low-passes with half power at 0.5 and 8 um, sigma = 0.1874 x
    wavelength = 0.094 and 1.5 um, as in fimi.calibrate), hard BSD flags excluded; also with all
    detected domains and tall particles masked out, so the relation is measured on the matrix alone.
    (Before 2026-12 the sigmas were 0.25 and 4 um, a 1.3-21 um band mislabeled 0.5-8 um.)

    The contrast is the offset-corrected BSD sum (vendor signal offset 0.048 removed); the gauge holds
    for that definition only. 95 % interval on the Clifford effective n (fimi.spatial_stats)."""
    from fimi import spatial_stats as SS
    a, c = st.maps.get("afm_height"), st.maps.get("bsd_contrast")
    if a is None or c is None:
        return {}
    m = np.isfinite(a) & np.isfinite(c) & (st.maps["bsd_hard"] < 0.5)
    s_lo, s_hi = SIGMA_PER_WAVELENGTH * 0.5 / st.px, SIGMA_PER_WAVELENGTH * 8.0 / st.px
    def bp(x):
        return F._smooth_nan(np.where(m, x, np.nan), m, s_lo) - F._smooth_nan(np.where(m, x, np.nan), m, s_hi)
    ab, cb = bp(a) * 1e3, bp(c) * 100          # nm, percent
    edge = ndi.binary_erosion(m, iterations=int(round(4.0 / st.px)))
    out = {"band_um": [0.5, 8.0], "sigma_um": [SIGMA_PER_WAVELENGTH * 0.5, SIGMA_PER_WAVELENGTH * 8.0],
           "contrast_definition": "offset-corrected BSD sum contrast (vendor signal offset 0.048 removed)"}
    excl = np.isin(lab, df.label_value[df.kind.isin(["domain", "tall_particle", "soft_spot", "particle"])].to_numpy())
    excl = ndi.binary_dilation(excl, iterations=int(round(0.3 / st.px)))
    for name, sel in (("all", edge), ("matrix_only", edge & ~excl)):
        ok = sel & np.isfinite(cb) & np.isfinite(ab)
        if ok.sum() < 100:
            continue
        x, y = cb[ok], ab[ok]
        neff = SS.effective_n(cb, ab, ok, stride=2)              # stride-invariant for smooth maps (tests/test_calibrate.py)
        neff = min(neff, float(ok.sum()))
        fit = SS.slope_ci_neff(x, y, neff)
        rev = float((y @ y - y.size * y.mean() ** 2) / (x @ y - x.size * x.mean() * y.mean()))   # reverse regression
        out[name] = {"n_px_used": int(x.size), "r": fit["r"], "nm_per_percent": fit["slope"], "nm_per_percent_reverse": rev,
                     "ci95_nm_per_percent": fit["ci"], "n_eff": neff}
    return out


# ----------------------------------------------------------------------------- figures

def overview(st, df, lab, path):
    se = st.maps["se"]
    lo, hi = np.nanpercentile(se, [1, 99])
    fig, axs = plt.subplots(1, 2, figsize=(15, 7.8))
    x0, x1, y0, y1 = st.work.extent
    ext = (x0, x1, y1, y0)
    for ax in axs:
        ax.imshow(se, cmap="gray", vmin=lo, vmax=hi, extent=ext, origin="upper")
        ax.set_xlabel("stage x (um, nominal)")
    axs[0].set_ylabel("stage y (um, nominal)")
    for tier, ax in (("region", axs[0]), ("discrete", axs[1])):
        ov = np.zeros(lab.shape + (4,))
        for cause in CAUSES:
            vals = df.label_value[(df.tier == tier) & (df.contrast_cause == cause)].to_numpy()
            if vals.size == 0:
                continue
            if tier == "region":         # outline the region with the discrete features inside it filled in
                b = np.zeros(lab.shape, bool)
                for v in vals:
                    b |= find_boundaries(ndi.binary_fill_holes(ndi.binary_closing(lab == v, iterations=2)), mode="inner")
                b = ndi.binary_dilation(b, iterations=1)
            else:
                m = np.isin(lab, vals)
                b = find_boundaries(np.where(m, lab, 0), mode="inner")
            ov[b] = matplotlib.colors.to_rgba(COLOR[cause])
        ax.imshow(ov, extent=ext, origin="upper", interpolation="nearest")
        n = df[df.tier == tier].contrast_cause.value_counts()
        ax.set_title(f"{tier} features ({int((df.tier == tier).sum())}): " +
                     ", ".join(f"{c} {int(n.get(c, 0))}" for c in CAUSES), fontsize=9)
    reg = df[(df.tier == "region")].sort_values("area_um2", ascending=False)
    for _, r in reg.head(8).iterrows():           # name the largest regions only, at a point inside each
        axs[0].text(r.site_x_um, r.site_y_um, r.kind, color="yellow", fontsize=6, ha="center")
    handles = [Line2D([], [], color=COLOR[c], lw=3, label=c) for c in CAUSES]
    axs[1].legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.8)
    fig.suptitle(f"{st.sample}/{st.field}: contrast cause per feature on {st.ref.key} "
                 f"(left: regions; right: discrete features)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


CARD_CHANNELS = [("se", "SE", "gray"), ("se15", "SE 15 kV", "gray"), ("bsd_contrast", "BSD sum contrast", "gray"),
                 ("bsd_slope", "BSD |slope|", "magma"), ("bsd_height", "BSD height (um)", "viridis"),
                 ("afm_height", "AFM height (um)", "viridis"), ("fire_logk", "FIRE log10 stiffness", "cividis"),
                 ("fire_adh", "FIRE adhesion", "cividis"), ("eds_coord", "EDS ratio", "plasma")]


def card(st, df, lab, row, path):
    pad_um = max(2.0, 1.0 * max(row.bbox_x1_um - row.bbox_x0_um, row.bbox_y1_um - row.bbox_y0_um))
    pad_um = min(pad_um, 15.0)
    c0, r0 = st.work.world_to_pixel(row.bbox_x0_um - pad_um, row.bbox_y0_um - pad_um)
    c1, r1 = st.work.world_to_pixel(row.bbox_x1_um + pad_um, row.bbox_y1_um + pad_um)
    r0, r1 = sorted((int(max(0, min(r0, r1))), int(min(lab.shape[0], max(r0, r1)))))
    c0, c1 = sorted((int(max(0, min(c0, c1))), int(min(lab.shape[1], max(c0, c1)))))
    chans = [c for c in CARD_CHANNELS if c[0] in st.maps and np.isfinite(st.maps[c[0]][r0:r1, c0:c1]).mean() > 0.3]
    n = len(chans) + 1
    fig, axs = plt.subplots(1, n, figsize=(2.6 * n, 3.2))
    m = lab[r0:r1, c0:c1] == row.label_value
    b = find_boundaries(m, mode="outer")
    for ax, (k, title, cmap) in zip(axs, chans):
        a = st.maps[k][r0:r1, c0:c1]
        lo, hi = np.nanpercentile(a, [1, 99]) if np.isfinite(a).any() else (0, 1)
        ax.imshow(a, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        ov = np.zeros(b.shape + (4,)); ov[b] = (1, 0.9, 0, 0.9)
        ax.imshow(ov, interpolation="nearest")
        ax.set_title(title, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    bar = 1.0 if (c1 - c0) * st.px > 4 else 0.5
    axs[0].plot([2, 2 + bar / st.px], [m.shape[0] - 3] * 2, color="w", lw=2)
    axs[0].text(2, m.shape[0] - 5, f"{bar:g} um", color="w", fontsize=7)
    ax = axs[-1]
    ax.axis("off")
    def fmt(v, s=None, unit="", p=3):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "n/a"
        return f"{v:+.{p}g}{'' if s is None or not np.isfinite(s) else f' +/- {s:.2g}'}{unit}"
    lines = [f"{row.feature_id}", f"kind {row.kind} {row.subkind if isinstance(row.subkind, str) else ''}",
             f"size {row.equiv_diam_um:.2f} um, area {row.area_um2:.2f} um2",
             f"SE contrast {fmt(row.se_contrast, row.get('se_contrast_sigma'))}",
             f"BSD sum {fmt(row.bsd_sum_contrast, row.get('bsd_sum_contrast_sigma'))}",
             f"  slope-predicted {fmt(row.get('bsd_sum_pred_contrast'))}",
             f"AFM relief {fmt(row.get('afm_relief_mean_nm'), row.get('afm_relief_sigma_nm'), ' nm')}",
             f"AFM extreme {fmt(row.afm_height_nm, None, ' nm')}",
             f"EDS {fmt(row.eds_contrast, row.eds_contrast_sigma)}",
             f"stiffness x{row.stiffness_ratio:.2f}  adhesion x{row.adhesion_ratio:.2f}" if np.isfinite(row.stiffness_ratio) else "FIRE n/a",
             f"resolvable AFM/EDS/BSD: {int(row.resolvable_afm)}/{int(row.resolvable_eds)}/{int(row.resolvable_bsd)}",
             f"P_T {row.p_T:.2f}  P_C {row.p_C:.2f}",
             f"verdict: {row.contrast_cause} ({row.confidence:.2f})"]
    ax.text(0, 1, "\n".join(lines), va="top", fontsize=7, family="monospace", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def pick_cards(df, key):
    rows = []
    for k in CARD_KINDS.get(key, []):
        d = df[(df.kind == k)]
        if d.empty:
            continue
        d = d.assign(ncov=d.in_afm.astype(int) + d.in_eds.astype(int) + d.in_bsd.astype(int))
        rows.append(d.sort_values(["ncov", "area_um2"], ascending=False).iloc[0])
    return rows[:4]


# ----------------------------------------------------------------------------- main

def run_field(sample, fld, summary):
    t0 = time.time()
    st = F.build_stack(sample, fld)
    df, full = F.build_features(sample, fld, stack=st)
    lab = _work_labels(st, full)
    key = f"{sample}/{fld}"
    s = summary.setdefault("fields", {}).setdefault(key, {})
    s["reference"] = st.ref.key
    s["work_px_um"] = st.px
    s["n_features"] = int(len(df))
    s["kinds"] = df.kind.value_counts().to_dict()
    s["verdicts"] = df.contrast_cause.value_counts().to_dict()
    s["verdict_by_kind"] = {k: d.contrast_cause.value_counts().to_dict() for k, d in df.groupby("kind")}
    s["verdict_basis"] = df.verdict_basis.value_counts().to_dict()
    s["confidence_mean_by_kind"] = df.groupby("kind").confidence.mean().to_dict()
    s["coverage"] = {m: int(df[f"in_{m}"].sum()) for m in ("afm", "eds", "bsd")}
    s["resolvable"] = {m: int(df[f"resolvable_{m}"].sum()) for m in ("afm", "eds", "bsd")}
    s["modalities"] = {"bsd": st.info.get("bsd"), "afm": st.info.get("afm"), "eds": st.info.get("eds"),
                       "registration_sigma_um": st.reg, "resolution_um": st.res}
    s["evidence_items_used"] = _item_counts(df)
    vf = df["verdict_flag"].fillna("") if "verdict_flag" in df else pd.Series("", index=df.index)
    s["verdict_flags"] = {"n_flagged": int((vf != "").sum()),
                          "n_flagged_composition_or_both": int(((vf != "") & df.contrast_cause.isin(["composition", "both"])).sum()),
                          "texts": vf[vf != ""].value_counts().to_dict()}
    s["ablations"] = ablations(df)
    s["validation"] = validation(df)
    s["confidence_vs_size"] = confidence_vs_size(df)
    cols = ["se_contrast", "se15_contrast", "bsd_sum_contrast", "bsd_sum_pred_contrast", "bsd_sum_residual",
            "bsd_slope_excess", "bsd_height_nm", "afm_relief_mean_nm", "afm_height_nm", "afm_sq_nm",
            "stiffness_ratio", "adhesion_ratio", "eds_contrast", "eds_yield_change", "equiv_diam_um", "confidence",
            "p_T", "p_C"]
    s["kind_stats"] = kind_stats(df, cols)
    s["priors_sensitivity_kind_base_rate"] = F.infer(df, priors=True).contrast_cause.value_counts().to_dict()
    if sample == "brass":
        s["bsd_sum_vs_zn_fraction"] = brass_bsd_vs_zn(st, df, lab)
        s["pits"] = df[df.kind == "pit"][["feature_id", "area_um2", "afm_relief_mean_nm", "afm_height_nm",
                                          "afm_tip_limited", "eds_contrast", "eds_contrast_sigma", "eds_yield_change",
                                          "eds_yield_sigma", "eds_minor_z", "bsd_sum_contrast", "se_contrast",
                                          "p_T", "p_C", "contrast_cause", "confidence"]].to_dict("records")
        s["phase_regions"] = df[df.kind == "phase_region"][["feature_id", "subkind", "area_um2", "eds_contrast",
                                                           "eds_contrast_sigma", "bsd_sum_contrast",
                                                           "bsd_sum_contrast_sigma", "se_contrast",
                                                           "afm_relief_mean_nm", "afm_relief_sigma_nm",
                                                           "contrast_cause", "confidence"]].to_dict("records")
    s["thickness_correction"] = st.info.get("thickness")
    if sample == "polymer":
        s["eta"] = polymer_eta()
        s["pixelwise_thickness_check"] = pixelwise_thickness_check(st, lab, df)
        if fld == "broad":
            s["broad_regions"] = df[df.tier == "region"][["feature_id", "kind", "area_um2", "se_contrast",
                                                         "bsd_sum_contrast", "bsd_sum_contrast_sigma",
                                                         "afm_relief_mean_nm", "afm_relief_sigma_nm",
                                                         "stiffness_ratio", "adhesion_ratio", "in_afm",
                                                         "contrast_cause", "confidence"]].to_dict("records")
            bc = st.maps["bsd_contrast"]
            s["bsd_contrast_p1_p99"] = [float(np.nanpercentile(bc, 1)), float(np.nanpercentile(bc, 99))]
    overview(st, df, lab, OUT / f"overview_{sample}_{fld}.png")
    s["cards"] = []
    for r in pick_cards(df, (sample, fld)):
        p = OUT / f"card_{r.feature_id}.png"
        card(st, df, lab, r, p)
        s["cards"].append(p.name)
    s["runtime_s"] = time.time() - t0
    print(f"[run_features] {key}: {len(df)} features, {s['verdicts']} ({time.time() - t0:.0f} s)", flush=True)
    del st
    gc.collect()
    return df


def _work_labels(st, full):
    if st.bin == 1:
        return full
    return full[:: st.bin, :: st.bin][: st.shape[0], : st.shape[1]]


def _item_counts(df):
    c = {}
    for e in df.evidence:
        for l in json.loads(e):
            if l[:2] in ("T ", "C ") and ":" in l:
                k = l.split(":")[0][2:]
                c[k] = c.get(k, 0) + 1
    return c


def summary_figures(summary):
    keys = list(summary["fields"])
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (name, _) in zip(axs, ABLATIONS.items()):
        full, abl, ch = [], [], []
        for k in keys:
            a = summary["fields"][k]["ablations"][name]
            full.append(a["confidence_mean_full"] or 0); abl.append(a["confidence_mean_ablated"] or 0)
            ch.append(a["verdict_changed_frac"] or 0)
        x = np.arange(len(keys))
        ax.bar(x - 0.2, full, 0.4, label="all modalities", color="#4c72b0")
        ax.bar(x + 0.2, abl, 0.4, label=name.replace("_", " "), color="#dd8452")
        for i, v in enumerate(ch):
            ax.text(i, 1.02, f"{100 * v:.0f}% changed", ha="center", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(keys, fontsize=8, rotation=15)
        ax.set_ylim(0, 1.12); ax.set_ylabel("mean confidence (covered features)")
        ax.set_title(name.replace("_", " "), fontsize=10); ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "ablation.png", dpi=110); plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, m in zip(axs, ("afm", "eds", "bsd")):
        for k in keys:
            rows = summary["fields"][k]["confidence_vs_size"].get(m)
            if not rows:
                continue
            xs = [i for i, r in enumerate(rows) if r["n"] >= 3]
            if not xs:
                continue
            l, = ax.plot(xs, [rows[i]["confidence_full"] for i in xs], "o-", label=f"{k}")
            ax.plot(xs, [rows[i]["confidence_without"] for i in xs], "x--", color=l.get_color())
        ax.set_xticks(range(len(SIZE_LABELS))); ax.set_xticklabels(SIZE_LABELS)
        ax.set_xlabel(f"feature width / needed {m.upper()} width"); ax.set_ylabel("mean confidence")
        ax.set_title(f"{m.upper()}: with (o) and without (x)", fontsize=10); ax.set_ylim(0, 1); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "confidence_vs_size.png", dpi=110); plt.close(fig)


def polymer_thickness_test():
    """Is the polymer BSD sum contrast mass-thickness (film relief over Si) or material?
    Calibrate contrast per nm of relief (a) on fine-field features that are mechanically matrix-like
    (FIRE stiffness within 20 % of the matrix: discs, dimples, bumps, spots) and (b) on the broad-field
    raised region; then compare the soft domains with the thickness prediction from their own AFM relief."""
    from scipy.stats import theilslopes
    fine, _ = F.load_features("polymer", "fine")
    out = {}
    base = fine[fine.in_afm & fine.resolvable_afm & fine.bsd_sum_residual.notna() & fine.afm_relief_mean_nm.notna()]
    like = base[(base.kind != "domain") & (base.kind != "tall_particle") & (base.kind != "matrix")
                & (base.stiffness_ratio.between(0.8, 1.25))]
    dom = base[(base.kind == "domain") & (base.stiffness_ratio < 0.6)]
    tall = base[base.kind == "tall_particle"]
    if len(like) >= 5:
        k, b0, lo, hi = theilslopes(like.bsd_sum_residual, like.afm_relief_mean_nm)
        out["matrix_like"] = {"n": int(len(like)), "kinds": like.kind.value_counts().to_dict(),
                              "slope_per_nm": float(k), "slope_ci95": [float(lo), float(hi)], "intercept": float(b0),
                              "relief_nm_range": [float(like.afm_relief_mean_nm.min()), float(like.afm_relief_mean_nm.max())],
                              "pearson_r": float(np.corrcoef(like.bsd_sum_residual, like.afm_relief_mean_nm)[0, 1])}
    try:
        broad, _ = F.load_features("polymer", "broad")
        rr = broad[(broad.kind == "raised_region") & broad.afm_relief_mean_nm.notna()]
        if len(rr):
            r = rr.sort_values("area_um2").iloc[-1]
            out["broad_raised_region"] = {"feature_id": r.feature_id, "bsd_sum_contrast": float(r.bsd_sum_contrast),
                                          "bsd_sum_residual": float(r.bsd_sum_residual),
                                          "afm_relief_mean_nm": float(r.afm_relief_mean_nm),
                                          "afm_relief_sigma_nm": float(r.afm_relief_sigma_nm),
                                          "slope_per_nm": float(r.bsd_sum_contrast / r.afm_relief_mean_nm),
                                          "stiffness_ratio": float(r.stiffness_ratio), "adhesion_ratio": float(r.adhesion_ratio)}
    except FileNotFoundError:
        pass
    if len(dom) and "matrix_like" in out:
        ml = out["matrix_like"]
        rng = np.random.default_rng(2)
        for name, k in (("matrix_like", ml["slope_per_nm"]),
                        ("broad_raised_region", out.get("broad_raised_region", {}).get("slope_per_nm"))):
            if k is None:
                continue
            pred = ml["intercept"] + k * dom.afm_relief_mean_nm if name == "matrix_like" else k * dom.afm_relief_mean_nm
            off = dom.bsd_sum_residual - pred
            boots = [np.median(rng.choice(off.to_numpy(), off.size)) for _ in range(1000)]
            out[f"domains_vs_{name}"] = {
                "n_domains": int(len(dom)), "observed_median": float(dom.bsd_sum_residual.median()),
                "predicted_median": float(np.median(pred)), "offset_median": float(np.median(off)),
                "offset_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                "fraction_explained_by_thickness": float(np.median(pred) / dom.bsd_sum_residual.median())}
        out["domains"] = {"relief_median_nm": float(dom.afm_relief_mean_nm.median()),
                          "stiffness_median": float(dom.stiffness_ratio.median()),
                          "adhesion_median": float(dom.adhesion_ratio.median())}
    if len(tall) and "matrix_like" in out:
        k = out["matrix_like"]["slope_per_nm"]
        out["tall_particles"] = {"n": int(len(tall)), "observed_residual_median": float(tall.bsd_sum_residual.median()),
                                 "predicted_from_mean_relief_median": float(np.median(out["matrix_like"]["intercept"] + k * tall.afm_relief_mean_nm)),
                                 "stiffness_median": float(tall.stiffness_ratio.median())}
    se = fine[fine.se15_contrast.notna() & fine.se_contrast.notna()]
    out["se_7p5_vs_15kV"] = {k: {"n": int(len(d)), "se_7p5_median": float(d.se_contrast.median()),
                                 "se_15_median": float(d.se15_contrast.median()),
                                 "ratio_15_over_7p5": float(d.se15_contrast.median() / d.se_contrast.median())}
                             for k, d in se.groupby("kind") if len(d) >= 5}
    return out


def main(argv):
    if argv[:1] == ["--post"]:
        sp = OUT / "summary.json"
        summary = json.loads(sp.read_text())
        summary["polymer_thickness_test"] = polymer_thickness_test()
        _write_json_atomic(sp, summary)
        print(json.dumps(jsonable(summary["polymer_thickness_test"]), indent=1))
        return
    fields = [tuple(a.split("/")) for a in argv] or list(F.FIELDS)
    OUT.mkdir(parents=True, exist_ok=True)
    sp = OUT / "summary.json"
    summary = json.loads(sp.read_text()) if sp.exists() and argv else {}
    summary["settings"] = {"LAMBDA_Z": F.LAMBDA_Z, "ITEM_CLIP": F.ITEM_CLIP, "GROUP_CLIP": F.GROUP_CLIP,
                           "SYS": F.SYS, "ITEM_Q": F.ITEM_Q, "DECIDE_YES": F.DECIDE_YES,
                           "SQ_WINDOW_UM": F.SQ_WINDOW_UM, "resolution_um": {f"{a}/{b}": v for (a, b), v in F.RESOLUTION_UM.items()}}
    for sample, fld in fields:
        run_field(sample, fld, summary)
        _write_json_atomic(sp, summary)
    if len(summary.get("fields", {})) >= 2:
        summary_figures(summary)
    if ("polymer", "fine") in fields:
        summary["polymer_thickness_test"] = polymer_thickness_test()
    _write_json_atomic(sp, summary)


if __name__ == "__main__":
    main(sys.argv[1:])
