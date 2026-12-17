"""Own re-implementation of the Task-3 retrospective ranking test (claim A6), independent of fimi.planner /
fimi.calibrate: own Frankot-Chellappa BSD height (unit gain, no AFM), own two-pass AFM mean (leveled),
registered onto the BSD raster; 3 um tiles at 4 offsets; Sq = median rms of plane-leveled 1 um
sub-windows, relief = p98 - p2 of the plane-leveled tile, both after a 0.1 um Gaussian (same band) or
unsmoothed AFM (full band); SE texture = rms of the high-passed SE. Spearman rho BSD-vs-AFM and SE-vs-AFM,
precision@3 for 'roughest' (AFM Sq top 10 %) and 'highest relief' (top 25 %), and sites needed to find 3.

Tile selection variants: 'afm90' (>= 90 % of the tile inside the AFM footprint outside start-transient rows),
'afm50' (>= 50 %), 'gtvalid90' (>= 90 % valid by the findings' AFM validity mask, as the planner selects).
Writes outputs/verify/planner.json.     .venv/bin/python -I scripts/verify/v_planner.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
import vlib as V  # noqa: E402
from v_bsd_task2 import TRANSIENT_ROWS  # noqa: E402

FIELDS = [("brass", "main"), ("polymer", "fine"), ("polymer", "broad")]


def plane_resid(z, m):
    yy, xx = np.nonzero(m)
    if yy.size < 12:
        return None
    A = np.c_[np.ones(yy.size), xx, yy]
    c, *_ = np.linalg.lstsq(A, z[yy, xx], rcond=None)
    return z[yy, xx] - A @ c


def tile_stats(h, m, r0, c0, tpx, wpx):
    sub, mm = h[r0:r0 + tpx, c0:c0 + tpx], m[r0:r0 + tpx, c0:c0 + tpx]
    sq = []
    for i in range(0, tpx - wpx + 1, wpx):
        for j in range(0, tpx - wpx + 1, wpx):
            w = mm[i:i + wpx, j:j + wpx]
            if w.mean() < 0.7:
                continue
            r = plane_resid(sub[i:i + wpx, j:j + wpx], w)
            if r is not None:
                sq.append(np.sqrt(np.mean(r ** 2)))
    r = plane_resid(sub, mm)
    rel = float(np.subtract(*np.percentile(r, [98, 2]))) if r is not None else np.nan
    return (float(np.median(sq)) if sq else np.nan), rel


def nsmooth(a, m, s):
    return np.where(m, V.nlowpass(np.where(m, a, 0), m, s), np.nan)


def run(sample, fld, tile_um=3.0, bsd=None, sels=("afm90", "afm50", "gtvalid90")):
    ch = V.S(sample)[V.BSD_KEYS[(sample, fld)][0].format("nw")]
    px = abs(ch.pixel_size[0])
    hb = V.bsd_height_fc(sample, fld)[0] if bsd is None else bsd
    zmean, _ = V.afm_mean_raw(sample, fld)
    z = V.level_afm(zmean)
    key = V.AFM_SRC[(sample, fld)]
    src = V.S(sample)[key]
    h_afm = V.registered(src, ch, V.S(sample), data=z, local=True)
    ok = np.ones(src.shape)
    ok[:TRANSIENT_ROWS[(sample, fld)]] = 0
    okg = V.registered(src, ch, V.S(sample), data=ok, order=0)
    m_afm = np.isfinite(h_afm) & (np.nan_to_num(okg) > 0.5)
    m_bsd = np.isfinite(hb)
    # the findings' AFM validity mask (outputs/afm/gt_*_reasons.npy == 0), used only to reproduce the
    # planner's tile selection (variant 'gtvalid90'); never used for ranking
    GTN = {("brass", "main"): "brass_main", ("polymer", "fine"): "polymer_fine", ("polymer", "broad"): "polymer_broad"}[(sample, fld)]
    rs = np.load(V.ROOT / "outputs" / "afm" / f"gt_{GTN}_reasons.npy").astype(float)
    rg = V.registered(src, ch, V.S(sample), data=rs, order=0)
    m_gt = m_afm & (np.nan_to_num(rg, nan=1) == 0)
    s01 = 0.1 / px
    afm_same = nsmooth(h_afm, m_afm, s01)
    bsd_s = nsmooth(hb, m_bsd, s01)
    se = V.registered(V.S(sample)[V.BSD_KEYS[(sample, fld)][1]], ch, V.S(sample)).astype(float)
    se = V.fill_nan(se)
    se_hp = se - ndi.gaussian_filter(se, 0.38 / px)
    se_hp /= np.nanstd(se_hp)
    tpx, wpx = int(round(tile_um / px)), max(5, int(round(1.0 / px)))
    out = {}
    for sel_name, fmin in (("afm90", 0.9), ("afm50", 0.5), ("gtvalid90", 0.9)):
        if sel_name not in sels:
            continue
        per = []
        for off in ((0, 0), (tpx // 2, 0), (0, tpx // 2), (tpx // 2, tpx // 2)):
            rows = []
            for r0 in range(off[0], ch.shape[0] - tpx + 1, tpx):
                for c0 in range(off[1], ch.shape[1] - tpx + 1, tpx):
                    fa = (m_gt if sel_name == "gtvalid90" else m_afm)[r0:r0 + tpx, c0:c0 + tpx].mean()
                    fb = m_bsd[r0:r0 + tpx, c0:c0 + tpx].mean()
                    if fa < fmin or fb < 0.8:
                        continue
                    bsq, brel = tile_stats(bsd_s, m_bsd, r0, c0, tpx, wpx)
                    asq, arel = tile_stats(afm_same, m_afm, r0, c0, tpx, wpx)
                    fsq, frel = tile_stats(h_afm, m_afm, r0, c0, tpx, wpx)
                    tex = float(np.sqrt(np.nanmean(se_hp[r0:r0 + tpx, c0:c0 + tpx] ** 2)))
                    rows.append((bsq, brel, asq, arel, fsq, frel, tex))
            a = np.array(rows, float)
            if len(a) < 8:
                continue
            n = len(a)
            rec = {"n": n}
            rec["rho_bsd_sq"] = float(spearmanr(a[:, 0], a[:, 2], nan_policy="omit")[0])
            rec["rho_bsd_relief"] = float(spearmanr(a[:, 1], a[:, 3], nan_policy="omit")[0])
            rec["rho_se_sq"] = float(spearmanr(a[:, 6], a[:, 2], nan_policy="omit")[0])
            rec["rho_se_relief"] = float(spearmanr(a[:, 6], a[:, 3], nan_policy="omit")[0])
            rec["rho_bsd_sq_full"] = float(spearmanr(a[:, 0], a[:, 4], nan_policy="omit")[0])
            rec["rho_bsd_relief_full"] = float(spearmanr(a[:, 1], a[:, 5], nan_policy="omit")[0])
            rec["rho_se_sq_full"] = float(spearmanr(a[:, 6], a[:, 4], nan_policy="omit")[0])
            # precision@3 and sites-to-find-3 for roughest (top 10 % AFM Sq) and highest relief (top 25 %)
            for q, col_p, col_t, frac in (("roughest", 0, 2, 0.10), ("relief", 1, 3, 0.25), ("smoothest", 0, 2, -0.10)):
                t = a[:, col_t]
                if frac > 0:
                    qual = t >= np.nanquantile(t, 1 - frac)
                    order = np.argsort(-a[:, col_p])
                else:
                    qual = t <= np.nanquantile(t, -frac)
                    order = np.argsort(a[:, col_p])
                hits = np.cumsum(qual[order])
                k3 = int(np.argmax(hits >= 3)) + 1 if hits[-1] >= 3 else np.nan
                # expected sites for random order to find 3 of K qualifying among n: 3 (n+1)/(K+1)
                K = qual.sum()
                rec[f"p3_{q}"] = float(qual[order[:3]].mean())
                rec[f"sites_to_3_{q}"] = k3
                rec[f"random_sites_to_3_{q}"] = float(3 * (n + 1) / (K + 1)) if K >= 3 else np.nan
                rec[f"base_rate_{q}"] = float(qual.mean())
            per.append(rec)
        mean = {k: float(np.nanmean([p[k] for p in per])) for k in per[0]}
        out[sel_name] = {"per_offset": per, "mean": mean}
    return out


if __name__ == "__main__":
    res = {}
    for s, f in FIELDS:
        res[f"{s}/{f}"] = run(s, f)
        for sel in ("afm90", "afm50", "gtvalid90"):
            m = res[f"{s}/{f}"][sel]["mean"]
            print(s, f, sel, " ".join(f"{k}:{v:.2f}" for k, v in m.items()), flush=True)
    # Probe (not independent): BSD input = fimi.calibrate's reconstruction with the leak correction on vs
    # off, to see how much the AFM-chosen leak-correction setting (task2 held-out RMSE) moves the rho.
    import fimi.calibrate as C
    for s, f in FIELDS[1:]:
        for leak in (False, True):
            h = C.calibrated_bsd_height(s, f, gain="prior", leak_correction=leak).height_um
            r = run(s, f, bsd=np.asarray(h, float), sels=("gtvalid90",))["gtvalid90"]["mean"]
            res[f"{s}/{f}/probe_fimi_leak_{leak}"] = r
            print(s, f, "fimi leak", leak, " ".join(f"{k}:{v:.2f}" for k, v in r.items() if k.startswith(("rho", "p3"))), flush=True)
    V.save_json(res, V.OUT / "planner.json")
