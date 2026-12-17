"""bsd.md section 2/4 spot checks: vendor composition = mean of the four raw quadrants; vendor height =
Frankot-Chellappa of the vendor azimuth table (offset 0.048) up to a quadratic; quadrant medians.
Writes outputs/verify/bsd_vendor.json.    .venv/bin/python -I scripts/verify/v_bsd_vendor.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import vlib as V  # noqa: E402

COMP = {("brass", "main"): "main/bsd_comp", ("polymer", "fine"): "fine/bsd_composition", ("polymer", "broad"): "broad/bsd_composition"}
HGT = {("brass", "main"): "main/bsd_height", ("polymer", "fine"): "fine/bsd_height_shape_from_shading", ("polymer", "broad"): "broad/bsd_height"}


def quad2(a):
    ny, nx = a.shape
    yy, xx = np.mgrid[0:ny, 0:nx] / 1000.0
    m = np.isfinite(a)
    A = np.c_[np.ones(m.sum()), xx[m], yy[m], xx[m] ** 2, yy[m] ** 2, xx[m] * yy[m]]
    c, *_ = np.linalg.lstsq(A, a[m], rcond=None)
    out = np.full_like(a, np.nan)
    out[m] = a[m] - A @ c
    return out


res = {}
for key in COMP:
    s, f = key
    pat = V.BSD_KEYS[key][0]
    q = {k: V.S(s)[pat.format(k)].data.astype(float) for k in ("nw", "ne", "sw", "se")}
    mean4 = (q["nw"] + q["ne"] + q["sw"] + q["se"]) / 4
    comp = V.S(s)[COMP[key]].data.astype(float)
    m = np.isfinite(mean4) & np.isfinite(comp)
    r = {"comp_minus_mean4_maxabs": float(np.max(np.abs(comp[m] - mean4[m]))),
         "quadrant_medians": {k: float(np.nanmedian(v)) for k, v in q.items()}}
    hv, _, px = V.bsd_height_fc(s, f, az=V.VENDOR_AZ)
    vend = V.S(s)[HGT[key]].data.astype(float)
    a, b = quad2(V.fill_nan(hv)), quad2(vend)
    r["fc_vendor_table_vs_vendor_height_r_after_quadratic"] = V.corr(a, b)
    r["vendor_over_fc_scale"] = V.ols(b, a)
    res[f"{s}/{f}"] = r
    print(s, f, r, flush=True)
V.save_json(res, V.OUT / "bsd_vendor.json")
