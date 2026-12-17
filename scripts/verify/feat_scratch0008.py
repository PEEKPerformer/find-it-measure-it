"""Verification (claim A.7): is brass_main_0008 (the 'one miss' of the BSD relief call) flat in AFM?

Uses the committed label image outputs/features/brass_main_labels.npy (SE grid) for the feature mask,
raw AFM trace+retrace mean placed on SE with fimi.registration.registered(local=True), own leveling.
Reports the AFM height over the mask and over the dark SE line next to it, against a 0.5-1.5 um ring,
and draws a cross-section profile. -> outputs/verify/features/scratch0008.png / .json
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from fimi.io import load_sample
from fimi.registration import registered

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "verify" / "features"


def level(z):
    ny, nx = z.shape
    yy, xx = np.mgrid[:ny, :nx]
    A = np.c_[np.ones(z.size), xx.ravel(), yy.ravel()]
    c, *_ = np.linalg.lstsq(A, z.ravel(), rcond=None)
    z = z - (A @ c).reshape(z.shape)
    d = np.nanmedian(np.diff(z, axis=0), axis=1)
    return z - np.r_[0.0, np.cumsum(d)][:, None]


s = load_sample("brass")
se = s["main/se"]
lab = np.load(ROOT / "outputs" / "features" / "brass_main_labels.npy")
print("labels", lab.shape, lab.dtype)
afm = level(s["main/afm_trace_raw"].data.astype(float)) * 1e3
afm_se = registered(s["main/afm_trace_raw"], se, s, data=afm, local=True)
m = lab == 8
px = abs(se.pixel_size[0])
dist = ndi.distance_transform_edt(~m) * px
ring = (dist > 0.5) & (dist < 1.5) & np.isfinite(afm_se)
res = {"mask_px": int(m.sum()), "afm_cover": float(np.isfinite(afm_se[m]).mean())}
res["afm_mask_median_minus_ring_nm"] = float(np.nanmedian(afm_se[m]) - np.nanmedian(afm_se[ring]))
res["afm_mask_p2_minus_ring_nm"] = float(np.nanpercentile(afm_se[m], 2) - np.nanmedian(afm_se[ring]))
res["afm_mask_p98_minus_ring_nm"] = float(np.nanpercentile(afm_se[m], 98) - np.nanmedian(afm_se[ring]))
# the dark SE line: darkest 15 % of SE pixels within 0.3 um of the mask (excluding the mask)
near = (dist > 0) & (dist < 0.3)
seb = ndi.gaussian_filter(se.data.astype(float), 1)
thr = np.nanpercentile(seb[near | m], 15)
line = (near | m) & (seb <= thr)
res["afm_darkSEline_median_minus_ring_nm"] = float(np.nanmedian(afm_se[line]) - np.nanmedian(afm_se[ring]))
res["line_px"] = int(line.sum())
# profile across the feature at its center row
rr, cc = np.nonzero(m)
r0 = int(np.median(rr))
c_lo, c_hi = cc.min() - 40, cc.max() + 40
prof = np.nanmean(afm_se[r0 - 5:r0 + 6, c_lo:c_hi], 0)
sep = np.nanmean(seb[r0 - 5:r0 + 6, c_lo:c_hi], 0)
msk = m[r0, c_lo:c_hi]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
x = (np.arange(c_lo, c_hi) - c_lo) * px
ax[0].plot(x, prof, "k"); ax[0].set_ylabel("AFM (nm)")
a2 = ax[0].twinx(); a2.plot(x, sep, "r", lw=0.8); a2.set_ylabel("SE", color="r")
ax[0].fill_between(x, np.nanmin(prof), np.nanmax(prof), where=msk, alpha=0.2)
ax[0].set_title("brass_main_0008: profile across, rows +-5 at mask center; shaded = mask")
sl = (slice(rr.min() - 30, rr.max() + 30), slice(c_lo, c_hi))
ax[1].imshow(afm_se[sl], cmap="viridis", vmin=np.nanpercentile(afm_se[sl], 1), vmax=np.nanpercentile(afm_se[sl], 99))
ax[1].contour(m[sl], [0.5], colors="r", linewidths=0.6)
ax[1].contour(line[sl], [0.5], colors="w", linewidths=0.4)
fig.tight_layout(); fig.savefig(OUT / "scratch0008.png", dpi=90)
(OUT / "scratch0008.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
