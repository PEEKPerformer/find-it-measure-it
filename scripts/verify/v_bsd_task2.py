"""Independent check of BSD quadrant geometry (claim A1) and Task-2 agreement / polarity / gains /
BSD-sum thickness gauge (claim A5).

Own implementation: quadrants offset-corrected (0.048) and flat-fielded, opposite-pair differences,
slopes from the *claimed* azimuths (bsd.md, fitted without AFM), Frankot-Chellappa integration,
raw AFM trace leveled with masked plane + median-of-differences rows, placed on the BSD raster with
fimi.registration.registered(local=True). Band-pass by normalized Gaussian convolution with half power
at the band edges. Writes outputs/verify/bsd_task2.json.

    .venv/bin/python -I scripts/verify/v_bsd_task2.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
import vlib as V  # noqa: E402

BANDS = [(0.1, 0.5), (0.5, 2), (2, 8), (8, None)]
TRANSIENT_ROWS = {("brass", "main"): 40, ("polymer", "fine"): 15, ("polymer", "fine_contact"): 15,
                  ("polymer", "broad"): 30}
PRIOR = {"brass": 2.296, "polymer": 2.231}


def n_eff(a, b, m):
    """Effective number of independent pixel pairs for corr(a, b) over mask m (Bartlett: N / sum rho_a rho_b)."""
    a = np.where(m, a - a[m].mean(), 0) / a[m].std()
    b = np.where(m, b - b[m].mean(), 0) / b[m].std()
    sh = [2 * s for s in a.shape]
    F = lambda x: np.fft.rfft2(x, sh)
    cnt = np.fft.irfft2(F(m.astype(float)) * np.conj(F(m.astype(float))), sh)
    ra = np.fft.irfft2(F(a) * np.conj(F(a)), sh) / np.maximum(cnt, 1)
    rb = np.fft.irfft2(F(b) * np.conj(F(b)), sh) / np.maximum(cnt, 1)
    w = cnt > 0.2 * m.sum()            # only lags with substantial overlap
    s = float(np.sum((ra * rb * cnt)[w]) / m.sum())
    return float(m.sum() / max(s, 1.0))


def mask_for(sample, fld, h_afm):
    """Valid AFM overlap: finite, outside the start-transient rows, 8 px inside the footprint."""
    key = V.AFM_SRC[(sample, fld)]
    src = V.S(sample)[key]
    ok = np.ones(src.shape, float)
    ok[:TRANSIENT_ROWS[(sample, fld)]] = 0
    ok[:, :6] = 0
    ok[:, -6:] = 0
    dst = V.S(sample)[V.BSD_KEYS[(sample, "fine" if fld == "fine_contact" else fld)][0].format("nw")]
    okg = V.registered(src, dst, V.S(sample), data=ok, order=0)
    m = np.isfinite(h_afm) & (np.nan_to_num(okg) > 0.5)
    return ndi.binary_erosion(m, iterations=8)


def run(sample, fld):
    f = "fine" if fld == "fine_contact" else fld
    out = {}
    q, mean, r = V.quadrants(sample, f)
    # ---- 1. quadrant residual correlations (10 px Gaussian low-pass)
    lp = {k: ndi.gaussian_filter(V.fill_nan(r[k]), 10) for k in r}
    out["pair_corr_lp10"] = {f"{a}-{b}": V.corr(lp[a], lp[b]) for a, b in
                             [("nw", "ne"), ("sw", "se"), ("nw", "se"), ("ne", "sw"), ("nw", "sw"), ("ne", "se")]}
    # ---- AFM on grid
    h_afm, info = V.afm_on_bsd_grid(sample, fld) if fld != "fine_contact" else V.afm_on_bsd_grid(
        sample, "fine_contact", which="fine/afm_topography_trace")
    out["afm_info"] = info
    m = mask_for(sample, fld, h_afm)
    out["n_px"] = int(m.sum())
    ch = V.S(sample)[V.BSD_KEYS[(sample, f)][0].format("nw")]
    px = abs(ch.pixel_size[0])
    # ---- 2. azimuths from AFM gradients (0.5-8 um band): d = a*gx + b*gy_up  ->  u_A = -(a, b)/|.|
    hb = V.fill_nan(np.where(m, V.band(h_afm, m, px, 0.5, 8), 0))
    gy, gx = np.gradient(hb, px)            # gy along rows (down)
    gyu = -gy
    az = {}
    for A, B in (("nw", "ne"), ("sw", "se")):
        d = V.band(V.fill_nan(r[A] - r[B]), np.ones_like(m), px, 0.5, 8)
        mm = ndi.binary_erosion(m, iterations=10)
        X = np.c_[gx[mm], gyu[mm]]
        coef, *_ = np.linalg.lstsq(X, d[mm], rcond=None)
        az[A] = float(np.degrees(np.arctan2(-coef[1], -coef[0])) % 360)
        pred = X @ coef
        az[A + "_r"] = V.corr(pred, d[mm])
    out["azimuth_from_afm"] = az
    out["axis_angle_from_afm"] = float((az["sw"] - az["nw"]) % 360)
    # ---- 3. own FC height vs AFM, per band
    hb_own, _, _ = V.bsd_height_fc(sample, f)
    vend_key = {"main": "main/bsd_height", "fine": "fine/bsd_height_shape_from_shading", "broad": "broad/bsd_height"}[f]
    h_v = V.S(sample)[vend_key].data.astype(float)
    sumc = V.bsd_sum_contrast(sample, f)
    se_key = V.BSD_KEYS[(sample, f)][1]
    se = V.registered(V.S(sample)[se_key], ch, V.S(sample)).astype(float)
    preds = {"own_fc": hb_own, "vendor": h_v, "bsd_sum": sumc, "se": se}
    res = {}
    for name, p in preds.items():
        p = V.fill_nan(np.asarray(p, float))
        pr = {}
        # plane-free broadband
        a = h_afm - V.plane_fit(np.where(m, h_afm, np.nan), m)
        b = p - V.plane_fit(np.where(m, p, np.nan), m)
        pr["broadband_planefree_r"] = V.corr(a, b, m)
        for lo, hi in BANDS:
            ab = V.band(h_afm, m, px, lo, hi)
            bb = V.band(p, m, px, lo, hi)
            if hi is None:
                ab = ab - V.plane_fit(np.where(m, ab, np.nan), m)
                bb = bb - V.plane_fit(np.where(m, bb, np.nan), m)
            key = f"{lo}-{hi if hi else 'inf'}"
            rr = V.corr(ab, bb, m)
            halves = []
            ny, nx = m.shape
            yy, xx = np.nonzero(m)
            xc, yc = np.median(xx), np.median(yy)
            X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
            for hm in (X < xc, X >= xc, Y < yc, Y >= yc):
                halves.append(V.corr(ab, bb, m & hm))
            entry = {"r": rr, "r_halves": halves}
            if name in ("own_fc", "vendor", "bsd_sum") and lo in (0.1, 0.5, 2):
                entry["n_eff"] = n_eff(ab, bb, m)
            if name in ("own_fc", "vendor"):
                entry["afm_rms_nm"] = float(np.nanstd(ab[m]) * 1e3)
            pr[key] = entry
        # 0.5-8 um band gain (AFM per unit predictor), forward and reverse
        ab = V.band(h_afm, m, px, 0.5, 8)
        bb = V.band(p, m, px, 0.5, 8)
        g = V.ols(ab, bb, m)
        rr = V.corr(ab, bb, m)
        pr["band0.5-8"] = {"r": rr, "gain_fwd": g, "gain_rev": g / rr ** 2,
                           "n_eff": n_eff(ab, bb, m)}
        # per-half gains (left/right/top/bottom)
        ny, nx = m.shape
        yy, xx = np.nonzero(m)
        X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
        xc, yc = np.median(xx), np.median(yy)
        pr["band0.5-8"]["gain_halves"] = [V.ols(ab, bb, m & hm) for hm in (X < xc, X >= xc, Y < yc, Y >= yc)]
        res[name] = pr
    # convert own-FC gain to the findings' normalization via vendor = prior x FC(gain 1)
    vb = V.band(h_v, m, px, 0.5, 8)
    ob = V.band(hb_own, m, px, 0.5, 8)
    k_vo = V.ols(vb, ob, m)          # vendor um per own um
    out["vendor_per_own_fc"] = k_vo
    pri = PRIOR[sample]
    out["gain_in_findings_units"] = {
        "from_own_fc": res["own_fc"]["band0.5-8"]["gain_fwd"] * k_vo / pri,
        "from_own_fc_rev": res["own_fc"]["band0.5-8"]["gain_rev"] * k_vo / pri,
        "from_vendor": res["vendor"]["band0.5-8"]["gain_fwd"] * pri,
        "from_vendor_rev": res["vendor"]["band0.5-8"]["gain_rev"] * pri,
        "halves_from_own_fc": [g * k_vo / pri for g in res["own_fc"]["band0.5-8"]["gain_halves"]],
        "vendor_factor_afm_per_vendor": res["vendor"]["band0.5-8"]["gain_fwd"],
    }
    # polarity: sign of broadband plane-free regression of AFM on own FC
    out["polarity_own_fc"] = int(np.sign(res["own_fc"]["broadband_planefree_r"]))
    # BSD sum: nm per 1 % contrast in 0.5-8 band
    s_b = res["bsd_sum"]["band0.5-8"]
    out["sum_nm_per_pct"] = {"fwd": s_b["gain_fwd"] * 1e3 / 100, "rev": s_b["gain_rev"] * 1e3 / 100, "r": s_b["r"],
                             "n_eff": s_b["n_eff"]}
    out["bands"] = res
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["brass:main", "polymer:fine", "polymer:broad", "polymer:fine_contact"]
    allres = {}
    for w in which:
        s, f = w.split(":")
        print("==", s, f, flush=True)
        allres[f"{s}/{f}"] = run(s, f)
        R = allres[f"{s}/{f}"]
        print(" pairs", {k: round(v, 3) for k, v in R["pair_corr_lp10"].items()})
        print(" az from AFM", {k: round(v, 2) for k, v in R["azimuth_from_afm"].items()}, "axis", round(R["axis_angle_from_afm"], 1))
        for nm in ("own_fc", "vendor", "bsd_sum", "se"):
            b = R["bands"][nm]
            print(f"  {nm:8s} pf {b['broadband_planefree_r']:+.2f} | " + " ".join(
                f"{k}:{b[k]['r']:+.2f}" for k in ("0.1-0.5", "0.5-2", "2-8", "8-inf")) +
                  f" | 0.5-8 r {b['band0.5-8']['r']:+.2f} g {b['band0.5-8']['gain_fwd']:.4g} neff {b['band0.5-8']['n_eff']:.0f}")
        print(" gains", {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in R["gain_in_findings_units"].items()})
        print(" sum", {k: round(v, 2) for k, v in R["sum_nm_per_pct"].items()}, "polarity", R["polarity_own_fc"])
    V.save_json(allres, V.OUT / "bsd_task2.json")
