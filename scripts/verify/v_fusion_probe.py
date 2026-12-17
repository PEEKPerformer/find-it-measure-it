"""Failure-mode probe of fimi.calibrate's sparse-AFM fusion scorer (not an independent recomputation):
re-runs its fuse_sparse_afm with (a) the published exclusion of +-1.5 AFM lines around kept lines and
(b) +-4 lines, and (c) the membrane solved on a finer grid, to see whether the coarse (<=260 px) membrane
grid lets kept-line values leak into scored pixels. Brass and polymer fine, uniform placement.
Writes outputs/verify/fusion_probe.json.    .venv/bin/python -I scripts/verify/v_fusion_probe.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import vlib as V  # noqa: E402
import fimi.calibrate as C  # noqa: E402

res = {}
for sample, field in (("brass", "main"), ("polymer", "fine")):
    leak = C.default_leak_correction(sample, field)
    r = C._reconstruct(sample, field, leak)
    px = float(r.pixel_size_um[0])
    afm, _, valid = C.afm_on_grid(sample, field, "afm")
    rows_map = C.afm_row_map(sample, field, "afm")
    sl = C._bbox(valid, 4)
    A, Vd, H, RM = afm[sl], valid[sl], np.nan_to_num(r.height[sl]), rows_map[sl]
    lid = np.where(np.isfinite(RM), np.rint(RM), -1).astype(int)
    avail = np.unique(lid[Vd]); avail = avail[avail >= 0]
    prior = 2.296 if sample == "brass" else 2.231
    out = {}
    for n in (6, 8, 24):
        kept = C.choose_lines(n, avail, "uniform")
        meas = Vd & np.isin(lid, kept)
        for excl in (1.5, 4.0):
            near = np.zeros_like(Vd)
            for k in kept:
                near |= np.abs(RM - k) <= excl
            ev = Vd & ~near
            for ms in (260, 1000):
                orig = C._harmonic_fill
                C._harmonic_fill = lambda v, kn, max_size=ms, _o=orig: _o(v, kn, max_size=max_size)
                try:
                    fu = C.fuse_sparse_afm(H, A, meas, px, gain=None, prior_gain=prior, line_id=lid)
                    ao = C.fuse_sparse_afm(None, A, meas, px, line_id=lid)
                finally:
                    C._harmonic_fill = orig
                key = f"n{n}_excl{excl}_grid{ms}"
                out[key] = {"fused_nm": C._plane_free_rms(np.where(ev, A - fu["height"], 0), ev) * 1e3,
                            "afm_only_nm": C._plane_free_rms(np.where(ev, A - ao["height"], 0), ev) * 1e3,
                            "gain": fu["gain"], "n_scored": int(ev.sum())}
                print(sample, key, {k: round(v, 2) if isinstance(v, float) else v for k, v in out[key].items()}, flush=True)
    res[f"{sample}/{field}"] = out
V.save_json(res, V.OUT / "fusion_probe.json")
