"""Verification (claim A.7): crop the raw channels around selected features of outputs/features/*.csv
and draw one row of panels per feature, so the verdicts can be judged by eye.

Uses only fimi.io.load_sample, fimi.registration.registered (placement), numpy/scipy and the
committed outputs/eds/brass_zn_fraction.npy (K-line Zn fraction, EDS grid). Does not call fimi.features.
Writes outputs/verify/features/spot_<sample>.png and spot_values.csv (simple crop statistics).

    .venv/bin/python -I scripts/verify/feat_spotcheck.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from fimi.io import load_sample
from fimi.registration import registered

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "verify" / "features"
OUT.mkdir(parents=True, exist_ok=True)

PICK = {
    "brass": ("brass_main", ["brass_main_0057", "brass_main_0001", "brass_main_0008", "brass_main_0069",
                             "brass_main_0058", "brass_main_0026", "brass_main_0060"]),
    "polymer_fine": ("polymer_fine", ["polymer_fine_0020", "polymer_fine_0043", "polymer_fine_0060",
                                      "polymer_fine_0017"]),
    "polymer_broad": ("polymer_broad", ["polymer_broad_0002", "polymer_broad_0001", "polymer_broad_0006",
                                        "polymer_broad_0003"]),
    "wire": ("wire_60um", ["wire_60um_0018", "wire_60um_0290", "wire_60um_0286", "wire_60um_0308"]),
}


def level(z):
    """Plane, then median-of-differences row offsets (raw AFM)."""
    z = np.array(z, float)
    ny, nx = z.shape
    yy, xx = np.mgrid[:ny, :nx]
    m = np.isfinite(z)
    A = np.c_[np.ones(m.sum()), xx[m], yy[m]]
    c, *_ = np.linalg.lstsq(A, z[m], rcond=None)
    z = z - (c[0] + c[1] * xx + c[2] * yy)
    d = np.nanmedian(np.diff(z, axis=0), axis=1)
    off = np.r_[0.0, np.cumsum(np.nan_to_num(d))]
    return z - off[:, None]


class Grid:
    def __init__(self, key, extent, shape):
        self.key, self.extent, self.shape = key, extent, shape

    def pixel_to_world(self, col, row):
        x0, x1, y0, y1 = self.extent
        ny, nx = self.shape
        return x0 + np.asarray(col) / (nx - 1) * (x1 - x0), y0 + np.asarray(row) / (ny - 1) * (y1 - y0)

    def world_to_pixel(self, x, y):
        x0, x1, y0, y1 = self.extent
        ny, nx = self.shape
        return (np.asarray(x) - x0) / (x1 - x0) * (nx - 1), (np.asarray(y) - y0) / (y1 - y0) * (ny - 1)


def maps_for(name):
    if name == "brass":
        s = load_sample("brass")
        ref = s["main/se"]
        q = np.mean([registered(s[f"main/bsd_{k}"], ref, s) for k in ("nw", "ne", "sw", "se")], 0)
        afm = registered(s["main/afm_trace_raw"], ref, s, data=level(s["main/afm_trace_raw"].data) * 1e3, local=True)
        zn = np.load(ROOT / "outputs" / "eds" / "brass_zn_fraction.npy")
        znr = registered(s["main/eds_Cu"], ref, s, data=zn, min_grade="usable")
        return ref, {"SE": ref.data.astype(float), "BSD sum": q / np.nanmedian(q) - 1, "AFM (nm)": afm,
                     "EDS Zn frac": znr}
    if name in ("polymer_fine", "polymer_broad"):
        s = load_sample("polymer")
        f = "fine" if name.endswith("fine") else "broad"
        ref = s["fine/sem_se_7p5kV"] if f == "fine" else s["broad/sem_se"]
        q = np.mean([registered(s[f"{f}/bsd_{k}"], ref, s) for k in ("nw", "ne", "sw", "se")], 0)
        akey = "fine/fire_topography_trace" if f == "fine" else "broad/afm_topography_trace"
        afm = registered(s[akey], ref, s, data=level(s[akey].data) * 1e3, local=True)
        st = registered(s[f"{f}/fire_stiffness_trace"], ref, s, data=np.log10(np.clip(s[f"{f}/fire_stiffness_trace"].data, 1, None)))
        return ref, {"SE": ref.data.astype(float), "BSD sum": q / np.nanmedian(q) - 1, "AFM (nm)": afm,
                     "log10 FIRE k": st}
    s = load_sample("wire")
    se = s["60um/se"]
    b = 4
    x0, x1, y0, y1 = se.extent
    dx = (x1 - x0) / (se.shape[1] - 1); dy = (y1 - y0) / (se.shape[0] - 1)
    c0 = (b - 1) / 2
    n = se.shape[0] // b
    g = Grid("60um/se", (x0 + c0 * dx, x0 + (c0 + (n - 1) * b) * dx, y0 + c0 * dy, y0 + (c0 + (n - 1) * b) * dy), (n, n))
    sed = se.data.astype(float)[:n * b, :n * b].reshape(n, b, n, b).mean((1, 3))
    nb = registered(s["60um/eds_Nb"], g, s)
    ta = registered(s["60um/eds_Ta"], g, s)
    afm = registered(s["20um/afm_topography_retrace"], g, s, data=level(s["20um/afm_topography_retrace"].data) * 1e3, local=True)
    return g, {"SE": sed, "EDS Nb": nb, "EDS Ta": ta, "AFM (nm)": afm}


def main():
    rows_out = []
    for name, (table, ids) in PICK.items():
        d = pd.read_csv(ROOT / "outputs" / "features" / f"{table}.csv").set_index("feature_id")
        ref, maps = maps_for(name)
        keys = list(maps)
        fig, axs = plt.subplots(len(ids), len(keys), figsize=(3.1 * len(keys), 3.0 * len(ids)))
        for i, fid in enumerate(ids):
            r = d.loc[fid]
            bx0, bx1, by0, by1 = r.bbox_x0_um, r.bbox_x1_um, r.bbox_y0_um, r.bbox_y1_um
            pad = max(1.5, 0.5 * max(bx1 - bx0, by1 - by0))
            c0, r0 = ref.world_to_pixel(bx0 - pad, by0 - pad)
            c1, r1 = ref.world_to_pixel(bx1 + pad, by1 + pad)
            ny, nx = ref.shape
            cs = slice(int(max(0, np.floor(min(c0, c1)))), int(min(nx, np.ceil(max(c0, c1)) + 1)))
            rs = slice(int(max(0, np.floor(min(r0, r1)))), int(min(ny, np.ceil(max(r0, r1)) + 1)))
            fc0, fr0 = ref.world_to_pixel(bx0, by0)
            fc1, fr1 = ref.world_to_pixel(bx1, by1)
            inner = (slice(int(max(0, min(fr0, fr1))), int(min(ny, max(fr0, fr1) + 1))),
                     slice(int(max(0, min(fc0, fc1))), int(min(nx, max(fc0, fc1) + 1))))
            rec = {"feature_id": fid, "kind": r.kind, "verdict": r.contrast_cause, "conf": round(r.confidence, 3)}
            for j, k in enumerate(keys):
                a = maps[k][rs, cs].astype(float)
                ax = axs[i, j]
                fin = np.isfinite(a)
                if fin.sum() > 10:
                    if k.startswith("AFM"):
                        a = a - np.nanmedian(a)
                    lo, hi = np.nanpercentile(a, [1, 99])
                    ax.imshow(a, cmap="gray" if k in ("SE", "BSD sum") else "viridis", vmin=lo, vmax=hi,
                              interpolation="nearest")
                    ins = maps[k][inner]
                    ring = np.nanmedian(maps[k][rs, cs])
                    rec[f"{k}_in_minus_crop_median"] = float(np.nanmedian(ins) - ring) if np.isfinite(ins).any() else np.nan
                    rec[f"{k}_cover"] = float(np.isfinite(ins).mean())
                    ax.set_title(f"{k} [{lo:.3g},{hi:.3g}]", fontsize=7)
                else:
                    ax.text(0.5, 0.5, "no data", ha="center", transform=ax.transAxes)
                    rec[f"{k}_cover"] = 0.0
                ax.add_patch(Rectangle((min(fc0, fc1) - cs.start, min(fr0, fr1) - rs.start), abs(fc1 - fc0), abs(fr1 - fr0),
                                       fill=False, ec="r", lw=0.8))
                ax.set_xticks([]); ax.set_yticks([])
            axs[i, 0].set_ylabel(f"{fid[-9:]}\n{r.kind}\n{r.contrast_cause} {r.confidence:.2f}", fontsize=7)
            rows_out.append(rec)
        fig.tight_layout()
        fig.savefig(OUT / f"spot_{name}.png", dpi=90)
        plt.close(fig)
        print("wrote", OUT / f"spot_{name}.png", flush=True)
    keys = sorted({k for r in rows_out for k in r})
    with open(OUT / "spot_values.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows_out)


if __name__ == "__main__":
    sys.exit(main())
