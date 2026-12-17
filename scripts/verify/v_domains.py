"""Polymer-fine soft-domain height under the definitions used in afm.md / task2_geometry.md /
task1_task4_contrast.md, FIRE vs contact mode, own implementation (reconciliation B).

Domains: Otsu threshold on log10 FIRE stiffness (trace), components >= 20 px, not touching the frame edge.
Heights: two-pass means (vlib.afm_mean_raw), leveled; contact mode placed on the FIRE grid with
fimi.registration.registered. Background: 3 um running median of the height with domains masked out
(normalized by the valid count), i.e. a 'rolling background'.
Per domain: core median (domain eroded by 2 px), 95th percentile, and median over the whole mask.
Writes outputs/verify/domains.json.    .venv/bin/python -I scripts/verify/v_domains.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

sys.path.insert(0, str(Path(__file__).parent))
import vlib as V  # noqa: E402

P = V.S("polymer")
fire_ch = P["fine/fire_topography_trace"]
px = abs(fire_ch.pixel_size[0])
stf = np.log10(np.clip(P["fine/fire_stiffness_trace"].data.astype(float), 1, None))
thr = threshold_otsu(stf[20:])
soft = ndi.gaussian_filter(stf, 0.7) < thr
soft[:15] = False
lab, n = ndi.label(soft)
sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[15]])
keep = [i + 1 for i, s in enumerate(sizes) if s >= 20 and (i + 1) not in edge]

zf, _ = V.afm_mean_raw("polymer", "fine")
hf = V.level_afm(zf)
zc, _ = V.afm_mean_raw("polymer", "fine_contact")
hc_own = V.level_afm(zc)
hc = V.registered(P["fine/afm_topography_trace"], fire_ch, P, data=hc_own, local=True)


def rolling_bg(h, mask, w_um=3.0):
    """Running mean over a w_um box of the non-domain pixels (a robust-enough rolling background)."""
    w = int(round(w_um / px)) | 1
    ok = np.isfinite(h) & ~ndi.binary_dilation(mask, iterations=3)
    num = ndi.uniform_filter(np.where(ok, h, 0.0), w)
    den = ndi.uniform_filter(ok.astype(float), w)
    return num / np.maximum(den, 1e-6)


res = {"n_soft_regions_total": int(n), "n_domains_used": len(keep), "otsu_log10_stiffness": float(thr),
       "soft_area_fraction": float(soft.mean())}
for name, h in (("fire", hf), ("contact", hc)):
    rel = h - rolling_bg(h, soft)
    core_med, p95, med = [], [], []
    for k in keep:
        m = lab == k
        c = ndi.binary_erosion(m, iterations=2)
        c = c if c.sum() >= 5 else m
        v = rel[c]
        v = v[np.isfinite(v)]
        if v.size < 5:
            core_med.append(np.nan); p95.append(np.nan); med.append(np.nan)
            continue
        core_med.append(np.median(v) * 1e3)
        w = rel[m]
        w = w[np.isfinite(w)]
        p95.append(np.percentile(w, 95) * 1e3)
        med.append(np.median(w) * 1e3)
    core_med, p95, med = map(np.array, (core_med, p95, med))
    raised = core_med > 6.5
    res[name] = {"median_core_nm_all": float(np.nanmedian(core_med)), "median_p95_nm_all": float(np.nanmedian(p95)),
                 "median_mask_median_nm_all": float(np.nanmedian(med)),
                 "n_raised_core_gt_6.5nm": int(np.nansum(raised)),
                 "median_core_nm_raised": float(np.nanmedian(core_med[raised])) if raised.any() else None,
                 "median_p95_nm_raised": float(np.nanmedian(p95[raised])) if raised.any() else None}
    res[name + "_per_domain_core"] = core_med.tolist()
    res[name + "_per_domain_p95"] = p95.tolist()
fc = np.array(res["fire_per_domain_core"]) - np.array(res["contact_per_domain_core"])
res["fire_minus_contact_core_median_nm"] = float(np.nanmedian(fc))
fp = np.array(res["fire_per_domain_p95"]) - np.array(res["contact_per_domain_p95"])
res["fire_minus_contact_p95_median_nm"] = float(np.nanmedian(fp))
# Domains only (FIRE p95 <= 60 nm, as task2_geometry.md's "domains (AFM <= 60 nm)"); taller objects are particles
fcore, fp95 = np.array(res["fire_per_domain_core"]), np.array(res["fire_per_domain_p95"])
ccore, cp95 = np.array(res["contact_per_domain_core"]), np.array(res["contact_per_domain_p95"])
d = fp95 <= 60
res["domains_le60"] = {"n": int(d.sum()), "n_taller": int((~d).sum()),
                       "fire_core_median_nm": float(np.nanmedian(fcore[d])), "fire_p95_median_nm": float(np.nanmedian(fp95[d])),
                       "contact_core_median_nm": float(np.nanmedian(ccore[d])), "contact_p95_median_nm": float(np.nanmedian(cp95[d])),
                       "fire_minus_contact_core_nm": float(np.nanmedian(fcore[d] - ccore[d])),
                       "fire_minus_contact_p95_nm": float(np.nanmedian(fp95[d] - cp95[d]))}
print({k: v for k, v in res.items() if not k.endswith(("_core", "_p95"))})
V.save_json(res, V.OUT / "domains.json")
