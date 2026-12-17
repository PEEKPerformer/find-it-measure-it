"""Diagnose why own band correlations differ from task2_geometry.md: mask dependence (pit, AFM validity
mask from outputs/afm/gt_*_reasons.npy) and the BSD-sum contrast definition (dark offset or not).
Writes outputs/verify/task2_masks.json.   .venv/bin/python -I scripts/verify/v_task2_masks.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
import vlib as V  # noqa: E402
from v_bsd_task2 import mask_for, BANDS  # noqa: E402

GT = {("brass", "main"): "brass_main", ("polymer", "fine"): "polymer_fine", ("polymer", "broad"): "polymer_broad"}
res = {}
for (sample, fld) in [("brass", "main"), ("polymer", "fine"), ("polymer", "broad")]:
    out = {}
    h_afm, _ = V.afm_on_bsd_grid(sample, fld)
    m = mask_for(sample, fld, h_afm)
    ch = V.S(sample)[V.BSD_KEYS[(sample, fld)][0].format("nw")]
    px = abs(ch.pixel_size[0])
    reasons = np.load(V.ROOT / "outputs" / "afm" / f"gt_{GT[(sample, fld)]}_reasons.npy").astype(float)
    src = V.S(sample)[V.AFM_SRC[(sample, fld)]]
    rg = V.registered(src, ch, V.S(sample), data=reasons, order=0)
    m_gt = m & (np.nan_to_num(rg, nan=1) == 0)
    masks = {"own": m, "own_and_afm_valid": m_gt}
    if sample == "brass":
        pit = ndi.binary_dilation(h_afm < -0.06, iterations=25)
        masks["own_minus_pit"] = m & ~pit
        masks["afm_valid_minus_pit"] = m_gt & ~pit
        out["pit_px_in_own_mask"] = int((m & (h_afm < -0.06)).sum())
        out["pit_px_in_afm_valid"] = int((m_gt & (h_afm < -0.06)).sum())
    hb, _, _ = V.bsd_height_fc(sample, fld)
    hv = V.S(sample)[{"main": "main/bsd_height", "fine": "fine/bsd_height_shape_from_shading", "broad": "broad/bsd_height"}[fld]].data.astype(float)
    for mn, mm in masks.items():
        o = {"n": int(mm.sum())}
        for nm, p in (("own_fc", hb), ("vendor", hv)):
            rr = {}
            for lo, hi in BANDS:
                ab, bb = V.band(h_afm, mm, px, lo, hi), V.band(p, mm, px, lo, hi)
                if hi is None:
                    ab = ab - V.plane_fit(np.where(mm, ab, np.nan), mm)
                    bb = bb - V.plane_fit(np.where(mm, bb, np.nan), mm)
                rr[f"{lo}-{hi}"] = V.corr(ab, bb, mm)
            ab, bb = V.band(h_afm, mm, px, 0.5, 8), V.band(p, mm, px, 0.5, 8)
            rr["gain_0.5-8"] = V.ols(ab, bb, mm)
            rr["r_0.5-8"] = V.corr(ab, bb, mm)
            o[nm] = rr
        # BSD sum contrast with and without the 0.048 dark offset
        for off in (0.0, 0.048):
            _, mean, _ = V.quadrants(sample, fld, offset=off)
            c = mean / np.nanmedian(mean) - 1
            ab, bb = V.band(h_afm, mm, px, 0.5, 8), V.band(V.fill_nan(c), mm, px, 0.5, 8)
            g = V.ols(ab, bb, mm)
            r = V.corr(ab, bb, mm)
            o[f"sum_off{off}"] = {"nm_per_pct": g * 10, "rev_nm_per_pct": g / r ** 2 * 10, "r": r}
        out[mn] = o
    res[f"{sample}/{fld}"] = out
    print(sample, fld, flush=True)
    for mn in masks:
        o = out[mn]
        print(f"  {mn:22s} n={o['n']:7d} own " + " ".join(f"{k}:{v:+.2f}" for k, v in o["own_fc"].items()) +
              f" | vend 0.1-0.5 {o['vendor']['0.1-0.5']:+.2f} >8 {o['vendor']['8-None']:+.2f} g {o['vendor']['gain_0.5-8']:.3f}"
              f" | sum0 {o['sum_off0.0']['nm_per_pct']:.1f}/{o['sum_off0.0']['r']:+.2f} sum.048 {o['sum_off0.048']['nm_per_pct']:.1f}/{o['sum_off0.048']['rev_nm_per_pct']:.1f}/{o['sum_off0.048']['r']:+.2f}")
V.save_json(res, V.OUT / "task2_masks.json")
