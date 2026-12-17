"""Verification (claim A.7, task1_task4_contrast.md section 3 table, row 1): pixel-wise AFM height vs
BSD sum contrast on the polymer, band-passed. Claimed (features summary): fine r = -0.93, -7.7 nm per 1 %;
broad r = -0.97, -5.5 nm per 1 %, "0.5-8 um band".

Independent implementation: BSD sum from raw quadrants (offset 0.048, each / field median, mean - 1),
AFM height (fine: FIRE topography trace, raw; broad: exported afm_topography_trace, which per afm.md is the
vendor line-leveled channel - no raw export) leveled by plane + median-of-differences rows, both placed
on the SE raster with fimi.registration.registered(local=True). Difference-of-Gaussian band-pass by
normalized convolution, two definitions:
  (a) the producing code's: Gaussian sigma 0.25 and 4.0 um (half-power wavelengths ~1.3 and ~21 um);
  (b) half power at 0.5 and 8 um wavelength: sigma = lambda / 5.34 = 0.094 and 1.50 um.
-> outputs/verify/features/polymer_gauge.json
"""
from pathlib import Path
import json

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


def nsmooth(a, m, s):
    num = ndi.gaussian_filter(np.where(m, a, 0.0), s)
    den = ndi.gaussian_filter(m.astype(float), s)
    return num / np.maximum(den, 1e-6)


s = load_sample("polymer")
res = {}
for f, ref_key, afm_key in (("fine", "fine/sem_se_7p5kV", "fine/fire_topography_trace"),
                            ("broad", "broad/sem_se", "broad/afm_topography_trace")):
    ref = s[ref_key]
    px = abs(ref.pixel_size[0])
    qs = []
    for k in ("nw", "ne", "sw", "se"):
        a = s[f"{f}/bsd_{k}"].data.astype(float) - 0.048
        qs.append(a / np.nanmedian(a))
    c = np.mean(qs, 0) - 1.0
    c = registered(s[f"{f}/bsd_nw"], ref, s, data=c)
    h = registered(s[afm_key], ref, s, data=level(s[afm_key].data.astype(float)) * 1e3, local=True)
    m = np.isfinite(c) & np.isfinite(h)
    m &= np.abs(c - np.nanmedian(c[m])) < 0.6          # drop the few transient/spike pixels
    edge = ndi.binary_erosion(m, iterations=int(round(4.0 / px)))
    out = {}
    for name, (s1, s2) in {"code_sigma_0.25_4um": (0.25, 4.0), "halfpower_0.5_8um": (0.5 / 5.34, 8 / 5.34)}.items():
        hb = nsmooth(h, m, s1 / px) - nsmooth(h, m, s2 / px)
        cb = (nsmooth(c, m, s1 / px) - nsmooth(c, m, s2 / px)) * 100
        x, y = cb[edge][::7], hb[edge][::7]
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        out[name] = {"n": int(x.size), "r": float(np.corrcoef(x, y)[0, 1]),
                     "nm_per_percent": float(np.polyfit(x, y, 1)[0]),
                     "nm_per_percent_reverse": float(1 / np.polyfit(y, x, 1)[0])}
    res[f] = out
(OUT / "polymer_gauge.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))

# Broad again with the AFM module's leveled raw two-pass mean (outputs/afm/gt_polymer_broad_height_um.npy,
# read from the native .fsexp raw passes by run_afm.py), because the exported broad channel is
# vendor line-leveled. Same band-pass and mask as above.
ref = s["broad/sem_se"]
px = abs(ref.pixel_size[0])
qs = []
for k in ("nw", "ne", "sw", "se"):
    a = s[f"broad/bsd_{k}"].data.astype(float) - 0.048
    qs.append(a / np.nanmedian(a))
c = registered(s["broad/bsd_nw"], ref, s, data=np.mean(qs, 0) - 1.0)
gt = np.load(ROOT / "outputs" / "afm" / "gt_polymer_broad_height_um.npy").astype(float) * 1e3
h = registered(s["broad/afm_topography_trace"], ref, s, data=np.where(np.isfinite(gt), gt, np.nan), local=True)
m = np.isfinite(c) & np.isfinite(h)
m &= np.abs(c - np.nanmedian(c[m])) < 0.6
edge = ndi.binary_erosion(m, iterations=int(round(4.0 / px)))
out = {}
for name, (s1, s2) in {"code_sigma_0.25_4um": (0.25, 4.0), "halfpower_0.5_8um": (0.5 / 5.34, 8 / 5.34)}.items():
    hb = nsmooth(h, m, s1 / px) - nsmooth(h, m, s2 / px)
    cb = (nsmooth(c, m, s1 / px) - nsmooth(c, m, s2 / px)) * 100
    x, y = cb[edge][::7], hb[edge][::7]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    out[name] = {"n": int(x.size), "r": float(np.corrcoef(x, y)[0, 1]),
                 "nm_per_percent": float(np.polyfit(x, y, 1)[0]),
                 "nm_per_percent_reverse": float(1 / np.polyfit(y, x, 1)[0])}
res["broad_with_afm_module_raw_mean"] = out
(OUT / "polymer_gauge.json").write_text(json.dumps(res, indent=1))
print(json.dumps(out, indent=1))
