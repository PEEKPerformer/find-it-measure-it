"""Own implementation of the sparse-AFM fusion test (claim A5, task2_geometry.md 2.7), on the AFM's own grid.

Truth: mean of the aligned raw trace and retrace (vlib.afm_mean_raw), leveled (masked plane + median-of-differences rows). BSD: own Frankot-Chellappa
height (vlib.bsd_height_fc, claimed azimuths) and, separately, the vendor's saved height, placed on the
AFM grid with fimi.registration.registered. N rows kept, uniformly spaced over the valid rows.
  fused   = g * BSD + linear-in-y interpolation (per column) of (AFM - g*BSD) between kept rows,
            g from the kept rows' high-passed (4 um) profiles; N = 0 uses the prior gain.
  AFM-only = linear-in-y interpolation of the kept rows.
Score: plane-free RMS over valid pixels > 1.5 rows from any kept row.
Writes outputs/verify/fusion.json.     .venv/bin/python -I scripts/verify/v_fusion.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
import vlib as V  # noqa: E402

PRIOR = {"brass": 2.296, "polymer": 2.231}
CFG = {("brass", "main"): ("main/afm_trace_raw", 40, "main/bsd_height"),
       ("polymer", "fine"): ("fine/fire_topography_trace", 15, "fine/bsd_height_shape_from_shading"),
       ("polymer", "broad"): ("broad/afm_topography_trace", 30, "broad/bsd_height")}
NS = (0, 2, 4, 6, 8, 12, 16, 24, 32, 64)


def interp_rows(vals, rows, ny):
    """Per-column linear interpolation in y from the kept rows (constant beyond the ends)."""
    rows = np.asarray(sorted(rows))
    yi = np.arange(ny)
    out = np.empty((ny, vals.shape[1]))
    for j in range(vals.shape[1]):
        v = vals[rows, j]
        ok = np.isfinite(v)
        out[:, j] = np.interp(yi, rows[ok], v[ok]) if ok.sum() >= 1 else np.nan
    return out


def planefree_rms(e, m):
    e = np.where(m, e, np.nan)
    return float(np.sqrt(np.nanmean((e - V.plane_fit(e, m)) ** 2)) * 1e3)


GT = {("brass", "main"): "brass_main", ("polymer", "fine"): "polymer_fine", ("polymer", "broad"): "polymer_broad"}


def run(sample, fld, which_bsd, mask="own", truth="mean"):
    key, ntr, vkey = CFG[(sample, fld)]
    src = V.S(sample)[key]
    z, _ = V.afm_mean_raw(sample, fld) if truth == "mean" else V.afm_raw(sample, fld)
    h = V.level_afm(z)
    ny, nx = h.shape
    bsd_ch = V.S(sample)[V.BSD_KEYS[(sample, fld)][0].format("nw")]
    if which_bsd == "own":
        hb, _, _ = V.bsd_height_fc(sample, fld)
        # own FC is at unit gain in own units; convert to "prior-gain um" through the vendor relation in-band
        hv = V.S(sample)[vkey].data.astype(float)
        m_all = np.isfinite(hb) & np.isfinite(hv)
        k = V.ols(V.band(hv, m_all, abs(bsd_ch.pixel_size[0]), 0.5, 8), V.band(hb, m_all, abs(bsd_ch.pixel_size[0]), 0.5, 8), m_all)
        hb = hb * k            # now in vendor-equivalent "um" = prior gain x FC
    else:
        hb = V.S(sample)[vkey].data.astype(float)
    hb = hb / PRIOR[sample]                                    # back to unit gain (prior applied below)
    b = V.registered(bsd_ch, src, V.S(sample), data=hb)        # BSD height on the AFM grid
    valid = np.isfinite(b) & np.isfinite(h)
    valid[:ntr] = False
    valid[:, :8] = False
    valid[:, -8:] = False
    if mask == "afm_valid":     # the findings' AFM validity mask (outputs/afm/gt_*_reasons.npy == 0), AFM grid
        valid &= np.load(V.ROOT / "outputs" / "afm" / f"gt_{GT[(sample, fld)]}_reasons.npy") == 0
    if mask == "no_pit_valid":
        valid &= np.load(V.ROOT / "outputs" / "afm" / f"gt_{GT[(sample, fld)]}_reasons.npy") == 0
    if mask.startswith("no_pit"):
        valid &= ~ndi.binary_dilation(ndi.gaussian_filter(h, 2) < -0.06, iterations=15)
    rows_ok = np.flatnonzero(valid.mean(1) > 0.8)
    px = abs(src.pixel_size[0])
    bb = np.where(valid, b, 0.0)
    hp = lambda a: a - V.nlowpass(np.where(valid, a, 0), valid, 4.0 / px / 2.355)
    out = {"n_valid_rows": int(rows_ok.size)}
    for N in NS:
        if N == 0:
            g = PRIOR[sample]
            fused = g * bb
            sel = valid
            rows = []
        else:
            idx = np.round(np.linspace(0, rows_ok.size - 1, N + 2)[1:-1]).astype(int)
            rows = rows_ok[idx]
            kr = np.zeros_like(valid)
            kr[rows] = True
            kv = kr & valid
            hph, hpb = hp(h), hp(bb)
            g = V.ols(hph, hpb, kv) if N >= 1 else PRIOR[sample]
            resid = np.where(kv, h - g * bb, np.nan)
            corr = interp_rows(resid, rows, ny)
            fused = g * bb + corr
            dist = np.min(np.abs(np.arange(ny)[:, None] - np.asarray(rows)[None, :]), 1)
            sel = valid & (dist[:, None] > 1.5)
            afm_only = interp_rows(np.where(kv, h, np.nan), rows, ny)
        e = fused - h
        rec = {"gain": float(g), "fused_rms_nm": planefree_rms(e, sel)}
        if N > 0:
            rec["afm_only_rms_nm"] = planefree_rms(afm_only - h, sel)
        out[str(N)] = rec
    return out


if __name__ == "__main__":
    res = {}
    for (smp, fld) in [("brass", "main"), ("polymer", "fine"), ("polymer", "broad")]:
        for wb, mk in (("own", "own"), ("vendor", "own"), ("own", "afm_valid"), ("own", "no_pit"), ("own", "no_pit_valid")):
            if mk.startswith("no_pit") and smp != "brass":
                continue
            r = run(smp, fld, wb, mk)
            res[f"{smp}/{fld}/{wb}/{mk}"] = r
            print(smp, fld, wb, mk, " ".join(f"N{n}:{r[str(n)]['fused_rms_nm']:.1f}" + (f"/{r[str(n)]['afm_only_rms_nm']:.1f}" if n else "")
                                         for n in NS), flush=True)
    V.save_json(res, V.OUT / "fusion.json")
