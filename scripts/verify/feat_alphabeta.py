"""Verification (claim A.7, task1_task4_contrast.md section 2 Brass): does the BSD sum rise with the EDS
Zn fraction (claimed 0.051 per unit Zn fraction, 95 % CI 0.044-0.057, r = 0.51, 2046 EDS pixels)?

Independent implementation: BSD sum from the four raw quadrants (each offset-corrected and divided by its
field median, then averaged; offset 0.048 or 0), averaged over each EDS pixel footprint, where the
footprint comes from fimi.registration.registered (EDS frame -> BSD raster, nearest pixel index).
Zn fraction: the committed outputs/eds/brass_zn_fraction.npy (K-line fit, 90 x 90 EDS grid).
Stress tests: masks, EDS footprint shifted by +-0.6 / +-1.2 um, spatial block bootstrap with 3/6/9 um
blocks, Clifford-style effective sample size, a plane nuisance, within-class slopes, and a profile of
BSD sum against signed distance to the EDS alpha/beta boundary (which also measures where the BSD step
sits relative to the EDS boundary, i.e. an independent check of the EDS registration).

    .venv/bin/python -I scripts/verify/feat_alphabeta.py  -> outputs/verify/features/alphabeta.{json,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from scipy.special import erf
from scipy.optimize import curve_fit

from fimi.io import load_sample
from fimi.registration import registered

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "verify" / "features"
OUT.mkdir(parents=True, exist_ok=True)
EO = ROOT / "outputs" / "eds"
rng = np.random.default_rng(0)


def bsd_contrast(s, off):
    qs = []
    for k in ("nw", "ne", "sw", "se"):
        a = s[f"main/bsd_{k}"].data.astype(float) - off
        qs.append(a / np.nanmedian(a))
    return np.mean(qs, 0) - 1.0


def per_eds(idx, val, n=8100):
    ok = np.isfinite(idx) & np.isfinite(val)
    ii = idx[ok].astype(int)
    cnt = np.bincount(ii, minlength=n).astype(float)
    sm = np.bincount(ii, val[ok], minlength=n)
    m = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan)
    return m, cnt


def ols(x, y, extra=None):
    cols = [np.ones_like(x), x] + ([] if extra is None else list(extra))
    A = np.stack(cols, 1)
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ c
    s2 = res @ res / (len(y) - A.shape[1])
    cov = s2 * np.linalg.inv(A.T @ A)
    return c[1], np.sqrt(cov[1, 1])


def acf2(a, m, L=25):
    """Normalized 2-D autocorrelation of a masked 90x90 map for lags |dy|,|dx| <= L."""
    z = np.where(m, a - a[m].mean(), 0.0)
    mm = m.astype(float)
    F = np.fft.rfft2(z, s=(2 * a.shape[0], 2 * a.shape[1]))
    G = np.fft.rfft2(mm, s=(2 * a.shape[0], 2 * a.shape[1]))
    num = np.fft.irfft2(F * np.conj(F), s=(2 * a.shape[0], 2 * a.shape[1]))
    den = np.fft.irfft2(G * np.conj(G), s=(2 * a.shape[0], 2 * a.shape[1]))
    c = num / np.maximum(den, 1)
    c = np.fft.fftshift(c)
    cy, cx = a.shape[0], a.shape[1]
    c = c[cy - L:cy + L + 1, cx - L:cx + L + 1]
    return c / c[L, L]


def main():
    s = load_sample("brass")
    ref = s["main/bsd_nw"]
    eds = s["main/eds_Cu"]
    zn = np.load(EO / "brass_zn_fraction.npy").astype(float)
    lab = np.load(EO / "brass_eds_class_labels.npy")
    tot = np.load(EO / "brass_total_counts.npy").astype(float)
    incl = np.load(EO / "brass_inclusion_mask.npy")
    H, W = zn.shape
    idx0 = registered(eds, ref, s, data=np.arange(H * W, dtype=float).reshape(H, W), order=0)
    px = abs(ref.pixel_size[0])
    res = {"zn_source": "outputs/eds/brass_zn_fraction.npy (K-line Zn/(Cu+Zn), committed)"}
    C = {off: bsd_contrast(s, off) for off in (0.048, 0.0)}
    dark = C[0.048] < -0.03                 # scratch / pit pixels on the BSD raster
    dark_frac, _ = per_eds(idx0, dark.astype(float))
    base_mask = {"none": np.ones(H * W, bool),
                 "clean": (~ndi.binary_dilation(incl, iterations=2).ravel()) & (lab.ravel() != 2)
                          & (tot.ravel() > 0.97 * np.median(tot)) & (np.nan_to_num(dark_frac, nan=1) < 0.05)}

    def fit(idx, off=0.048, mname="clean", extra_plane=False):
        y, cnt = per_eds(idx, C[off])
        good = cnt >= 0.8 * np.median(cnt[cnt > 0])
        m = good & base_mask[mname] & np.isfinite(zn.ravel()) & np.isfinite(y)
        x = zn.ravel()[m]; yy = y[m]
        extra = None
        if extra_plane:
            r_, c_ = np.divmod(np.flatnonzero(m), W)
            extra = [r_ / H, c_ / W]
        b, se = ols(x, yy, extra)
        return {"n": int(m.sum()), "slope": float(b), "slope_se_iid": float(se), "r": float(np.corrcoef(x, yy)[0, 1])}, m, x, yy

    for off in (0.048, 0.0):
        for mname in ("none", "clean"):
            res[f"fit_off{off}_{mname}"] = fit(idx0, off, mname)[0]
    res["fit_clean_with_plane_nuisance"] = fit(idx0, extra_plane=True)[0]
    # shifted EDS footprint
    sh = {}
    for d in (-1.2, -0.6, 0.6, 1.2):
        for ax in ("x", "y"):
            vec = (0, d / px) if ax == "x" else (d / abs(ref.pixel_size[1]), 0)
            idx = ndi.shift(np.nan_to_num(idx0, nan=-1), vec, order=0, cval=-1)
            idx = np.where(idx < 0, np.nan, idx)
            f = fit(idx)[0]
            sh[f"{ax}{d:+.1f}"] = {"slope": round(f["slope"], 4), "r": round(f["r"], 3), "n": f["n"]}
    res["shift_tests_um"] = sh
    # block bootstrap and effective n
    f0, m, x, y = fit(idx0)
    r_, c_ = np.divmod(np.flatnonzero(m), W)
    epx = 0.449
    bb = {}
    for B in (3.0, 6.0, 9.0):
        bs = max(1, int(round(B / epx)))
        blk = (r_ // bs) * 1000 + (c_ // bs)
        ub = np.unique(blk)
        groups = [np.flatnonzero(blk == b) for b in ub]
        sl = []
        for _ in range(600):
            pick = rng.integers(0, len(ub), len(ub))
            ii = np.concatenate([groups[k] for k in pick])
            if np.ptp(x[ii]) > 0:
                sl.append(np.polyfit(x[ii], y[ii], 1)[0])
        bb[f"{B:g}um"] = {"n_blocks": int(len(ub)), "ci95": [float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5))]}
    res["block_bootstrap_slope"] = bb
    M = np.zeros(H * W, bool); M[m] = True; M = M.reshape(H, W)
    X = np.full(H * W, np.nan); X[m] = x; X = X.reshape(H, W)
    Y = np.full(H * W, np.nan); Y[m] = y; Y = Y.reshape(H, W)
    ax_ = acf2(np.nan_to_num(X), M); ay_ = acf2(np.nan_to_num(Y), M)
    neff = float(m.sum() / np.sum(ax_ * ay_))
    r = f0["r"]
    res["effective_n_clifford"] = {"n": int(m.sum()), "n_eff": neff,
                                   "t_iid": float(r * np.sqrt((m.sum() - 2) / (1 - r * r))),
                                   "t_neff": float(r * np.sqrt((neff - 2) / (1 - r * r))),
                                   "slope_se_neff": float(f0["slope_se_iid"] * np.sqrt(m.sum() / neff))}
    # class step vs within-class
    L = lab.ravel()[m]
    a, b_ = L == 0, L == 1
    res["class_means"] = {"zn_alpha": float(x[a].mean()), "zn_beta": float(x[b_].mean()),
                          "bsd_alpha_pct": float(100 * y[a].mean()), "bsd_beta_pct": float(100 * y[b_].mean()),
                          "step_slope": float((y[b_].mean() - y[a].mean()) / (x[b_].mean() - x[a].mean())),
                          "within_alpha": dict(zip(("slope", "r"), (float(np.polyfit(x[a], y[a], 1)[0]), float(np.corrcoef(x[a], y[a])[0, 1])))),
                          "within_beta": dict(zip(("slope", "r"), (float(np.polyfit(x[b_], y[b_], 1)[0]), float(np.corrcoef(x[b_], y[b_])[0, 1])))),
                          "n_alpha": int(a.sum()), "n_beta": int(b_.sum())}
    # connected class regions (EDS grid, labels smoothed) and their means
    beta_map = ndi.gaussian_filter(np.where(np.isfinite(zn), zn, np.nanmedian(zn)), 1.0) > 0.3435
    regs = []
    for cls, mm in (("beta", beta_map), ("alpha", ~beta_map)):
        lbl, n = ndi.label(mm)
        for k in range(1, n + 1):
            rk = (lbl == k)
            sel = rk.ravel()[m]
            if sel.sum() >= 15:
                regs.append({"class": cls, "n_px": int(sel.sum()), "zn": round(float(x[sel].mean()), 4),
                             "bsd_pct": round(float(100 * y[sel].mean()), 3)})
    res["regions"] = regs
    # boundary profile on the BSD raster
    zr = registered(eds, ref, s, data=np.where(np.isfinite(zn), zn, np.nanmedian(zn)), order=1)
    zrs = ndi.gaussian_filter(np.nan_to_num(zr, nan=np.nanmedian(zr)), 4)
    beta = zrs > 0.3435
    dist = (ndi.distance_transform_edt(beta) - ndi.distance_transform_edt(~beta)) * px  # +: inside beta
    valid = np.isfinite(zr) & ~dark & np.isfinite(C[0.048])
    # exclude the large pit (EDS anomalous) region
    anom = registered(eds, ref, s, data=(lab == 2).astype(float), order=0)
    valid &= ~(np.nan_to_num(anom) > 0.5)
    edges = np.arange(-5, 5.01, 0.25)
    cen = 0.5 * (edges[1:] + edges[:-1])
    pb = np.array([np.nanmean(C[0.048][valid & (dist >= lo) & (dist < hi)]) for lo, hi in zip(edges[:-1], edges[1:])])
    pz = np.array([np.nanmean(zr[valid & (dist >= lo) & (dist < hi)]) for lo, hi in zip(edges[:-1], edges[1:])])

    def step(d, a0, a1, d0, w):
        return a0 + a1 * 0.5 * (1 + erf((d - d0) / (np.sqrt(2) * w)))
    try:
        pB, _ = curve_fit(step, cen, pb, p0=[pb[:5].mean(), pb[-5:].mean() - pb[:5].mean(), 0, 0.5])
        pZ, _ = curve_fit(step, cen, pz, p0=[pz[:5].mean(), pz[-5:].mean() - pz[:5].mean(), 0, 0.5])
        res["boundary_profile"] = {"bsd_step_pct": float(100 * pB[1]), "bsd_step_center_um": float(pB[2]), "bsd_step_width_um": float(abs(pB[3])),
                                   "zn_step": float(pZ[1]), "zn_step_center_um": float(pZ[2]), "zn_step_width_um": float(abs(pZ[3])),
                                   "slope_from_steps": float(pB[1] / pZ[1]),
                                   "note": "distance + inside beta; BSD center minus Zn center = offset of the BSD step from the EDS boundary along the normal"}
    except RuntimeError as e:
        res["boundary_profile"] = {"error": str(e)}
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    axs[0].scatter(x, 100 * y, s=2, alpha=0.3, c=np.where(L == 1, "C1", "C0"))
    axs[0].set_xlabel("Zn K fraction (EDS px)"); axs[0].set_ylabel("BSD sum contrast (%)")
    axs[0].set_title(f"clean mask n={m.sum()} slope {f0['slope']:.4f} r {f0['r']:.2f}")
    axs[1].plot(cen, 100 * (pb - np.nanmean(pb)), "k.-", label="BSD sum (% , mean removed)")
    a2 = axs[1].twinx(); a2.plot(cen, pz, "r.-"); a2.set_ylabel("Zn fraction (registered)", color="r")
    axs[1].axvline(0, color="gray", lw=0.5); axs[1].set_xlabel("signed distance to EDS alpha/beta boundary (um, + = beta)")
    axs[1].legend(fontsize=7)
    im = axs[2].imshow(ndi.gaussian_filter(np.nan_to_num(C[0.048]), 3), cmap="gray", vmin=-0.01, vmax=0.01)
    axs[2].contour(beta, [0.5], colors="r", linewidths=0.6); axs[2].set_title("BSD sum (3 px smooth) + EDS boundary")
    fig.tight_layout(); fig.savefig(OUT / "alphabeta.png", dpi=90)
    (OUT / "alphabeta.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
