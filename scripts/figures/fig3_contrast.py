"""Figure 3: explaining contrast per feature, across modalities.
(a) One feature per sample shown in every registered channel (evidence strip), with the verdict of
fimi.features.infer. (b) Polymer film: BSD sum contrast against AFM height in the 0.5-8 um band, with
the thickness-gauge fit and its 95 % interval.

Reads: outputs/features/<field>.csv and <field>_labels.npy (feature outline, verdict),
outputs/task2/summary.json and parts/q3.json (gauge slope, interval, r), and data/ through
fimi.features.build_stack and fimi.calibrate (channel crops, band-passed maps).
Run:   .venv/bin/python -I scripts/figures/fig3_contrast.py
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

from fimi import calibrate as C  # noqa: E402
from fimi.features import build_stack  # noqa: E402

NM = 1e3
# (sample, field, feature id, row label, crop half-width um, scale bar um, 5th channel, its in-tile label)
ROWS = [
    ("brass", "main", "brass_main_0057", "brass\ninclusion", 5.0, 2, "eds_coord", "Zn fraction"),
    ("polymer", "fine", "polymer_fine_0020", "polymer\ndomain", 2.4, 1, "fire_logk", "stiffness"),
    ("wire", "60um", "wire_60um_0018", "wire\nfilament", 8.0, 5, "eds_coord", "Nb fraction"),
]
COLS = [("se", "SE", "gray"), ("bsd_contrast", "BSD sum", "gray"), ("bsd_height", "BSD height", "viridis"),
        ("afm_height", "AFM height", "viridis"), (None, "EDS or FIRE", "magma")]
GAUGE_FIELDS = [("polymer", "fine"), ("polymer", "broad")]


def crops(sample, fld, fid, half_um, fifth):
    df = pd.read_csv(S.OUT / "features" / f"{sample}_{fld}.csv")
    row = df[df.feature_id == fid].iloc[0]
    lab = np.load(S.OUT / "features" / f"{sample}_{fld}_labels.npy")
    st = build_stack(sample, fld, verbose=False)
    if st.bin != 1:                                   # labels are saved on the full-resolution grid
        lab = lab[:: st.bin, :: st.bin][: st.shape[0], : st.shape[1]]
    c, r = st.work.world_to_pixel(row.cx_um, row.cy_um)
    h = int(round(half_um / st.px))
    r0, r1 = int(round(r)) - h, int(round(r)) + h
    c0, c1 = int(round(c)) - h, int(round(c)) + h
    r0, c0 = max(r0, 0), max(c0, 0)
    out = {}
    for k, _, _ in COLS:
        key = k or fifth
        out[key] = np.asarray(st.maps[key][r0:r1, c0:c1], float).copy() if key in st.maps else None
    out["mask"] = lab[r0:r1, c0:c1] == row.label_value
    out["outline"] = find_boundaries(out["mask"], mode="inner")
    out["px"] = float(st.px)
    out["verdict"] = (row.contrast_cause, float(row.confidence))
    out["fifth"] = fifth
    del st
    gc.collect()
    return out


def gauge_points(s, f):
    """Band-passed AFM height (nm) and BSD sum contrast (%) exactly as run_task2.thickness_gauge."""
    summ = S.load_json("outputs/task2/summary.json")
    lk = summ["calibration"][f"{s}/{f}"]["leak_correction"]
    r = C._reconstruct(s, f, lk)
    px = float(r.pixel_size_um[0])
    afm, _, valid = C.afm_on_grid(s, f)
    m = valid & np.isfinite(r.height) & np.isfinite(r.vendor_height)
    ok0 = m & ~r.model.bad
    lo, hi = C.CALIBRATION_BAND_UM
    nm_ = f"{lo:g}-{hi:g}"

    def bp(a, mm):
        return C.band_split(np.where(mm, a, 0.0), mm, px, (lo, hi))[nm_]
    sl = C._bbox(ok0, 2)
    A = bp(afm[sl], ok0[sl]) * NM
    P = bp(r.contrast[sl], ok0[sl]) * 100
    sel = ok0[sl] & np.isfinite(A) & np.isfinite(P)
    C._reconstruct.cache_clear()
    return P[sel], A[sel]


def main():
    S.setup()
    strips = [crops(sm, fl, fid, hw, fifth) for sm, fl, fid, _, hw, _, fifth, _ in ROWS]
    q3 = S.load_json("outputs/task2/parts/q3.json")["fields"]
    gauges = {}
    for s, f in GAUGE_FIELDS:
        P, A = gauge_points(s, f)
        tg = q3[f"{s}/{f}"]["thickness_gauge"]
        r_chk = float(np.corrcoef(P, A)[0, 1])
        assert abs(r_chk - tg["r"]) < 1e-6, (s, f, r_chk, tg["r"])   # same pixels as the canonical gauge
        gauges[(s, f)] = (P, A, tg)
        gc.collect()

    H_IN = 2.75
    fig = plt.figure(figsize=(S.WIDTH_IN, H_IN))
    tile, gx, gy = 0.108, 0.006, 0.02           # tile width as a fraction of figure width
    th = tile * S.WIDTH_IN / H_IN               # square tiles
    x0 = 0.135
    ytop = 0.90
    for i, ((sm, fl, fid, rlab, hw, bar, fifth, flab), d) in enumerate(zip(ROWS, strips)):
        y = ytop - (i + 1) * th - i * gy
        cause, conf = d["verdict"]
        fig.text(x0 - 0.012, y + th * 0.70, rlab, ha="right", va="center", fontsize=8)
        fig.text(x0 - 0.012, y + th * 0.24, f"{cause}\n{conf:.2f}", ha="right", va="center", fontsize=7.5,
                 color=S.INK2)
        # heights are shown relative to the crop median, on one color scale per row (AFM 1-99 %)
        for hk in ("bsd_height", "afm_height"):
            if d.get(hk) is not None and np.isfinite(d[hk]).any():
                d[hk] = d[hk] - np.nanmedian(d[hk])
        hlim = None
        if d.get("afm_height") is not None and np.isfinite(d["afm_height"]).any():
            hlim = np.nanpercentile(d["afm_height"], (1, 99))
            d["hlim_nm"] = hlim * NM
        for j, (k, title, cmap) in enumerate(COLS):
            ax = fig.add_axes([x0 + j * (tile + gx), y, tile, th])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=7.5, pad=2, loc="center")
            key = k or fifth
            a = d.get(key)
            if a is None or not np.isfinite(a).any():
                ax.set_facecolor(S.SHADE)
                ax.text(0.5, 0.5, "not\nacquired", transform=ax.transAxes, ha="center", va="center", fontsize=7,
                        color=S.INK2)
                ax.set_xlim(0, d["outline"].shape[1]); ax.set_ylim(d["outline"].shape[0], 0)
                S.scale_bar(ax, bar, d["px"], label=False, color=S.INK2, pad_frac=0.08, lw=1.6)
                continue
            if key in ("bsd_height", "afm_height") and hlim is not None:
                lo, hi = hlim
            else:
                lo, hi = np.nanpercentile(a, (1, 99))
            cm = plt.get_cmap(cmap).copy()
            cm.set_bad(S.SHADE)
            ax.imshow(np.ma.masked_invalid(a), cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
            ax.contour(d["mask"].astype(float), levels=[0.5], colors="white", linewidths=0.7,
                       path_effects=[S.pe.withStroke(linewidth=1.5, foreground="black")])
            if k is None:
                ax.text(0.04, 0.96, flab, transform=ax.transAxes, ha="left", va="top", fontsize=7, color="white",
                        path_effects=S.DARK_HALO)
            S.scale_bar(ax, bar, d["px"], label=(j == 0), pad_frac=0.08, lw=1.6, fontsize=7)
    fig.text(0.005, 0.985, "a", fontsize=10, fontweight="bold", va="top")

    # ---- (b) thickness gauge
    gl, gw, gh = 0.80, 0.185, 0.335
    axes = []
    for i, ((s, f), title) in enumerate(zip(GAUGE_FIELDS, ("polymer, fine", "polymer, broad"))):
        P, A, tg = gauges[(s, f)]
        ax = fig.add_axes([gl, 0.565 - i * 0.43, gw, gh], sharex=axes[0] if axes else None)
        axes.append(ax)
        ax.hexbin(P, A, gridsize=40, bins="log", cmap="Greys", mincnt=1, linewidths=0, extent=(-6, 6, -60, 60))
        k, (klo, khi) = tg["nm_per_percent"], tg["ci95_nm_per_percent"]
        xm, ym = float(P.mean()), float(A.mean())
        xx = np.linspace(-5.5, 5.5, 50)
        ax.fill_between(xx, ym + klo * (xx - xm), ym + khi * (xx - xm), color=S.OURS, alpha=0.3, lw=0)
        ax.plot(xx, ym + k * (xx - xm), color=S.OURS, lw=1.2)
        ax.set_xlim(-6, 6)
        ax.set_ylim(-60, 60)
        ax.set_yticks([-50, 0, 50])
        ax.set_xticks([-5, 0, 5])
        lab = f"{k:.1f} nm per %\nr = {tg['r']:.2f}".replace("-", "\u2212")
        ax.text(0.97, 0.95, lab, transform=ax.transAxes, ha="right", va="top", fontsize=7.5, path_effects=S.HALO)
        ax.set_title(title, fontsize=8, pad=2)
        ax.set_ylabel("AFM (nm)", labelpad=1)
        if i == 0:
            plt.setp(ax.get_xticklabels(), visible=False)
        else:
            ax.set_xlabel("BSD sum (%)", labelpad=1)
    fig.text(gl - 0.085, 0.985, "b", fontsize=10, fontweight="bold", va="top")
    S.save(fig, "fig3_contrast")
    for (sm, fl, fid, *_), d in zip(ROWS, strips):
        rng = d.get("hlim_nm", (np.nan, np.nan))
        print(f"  {fid}: verdict {d['verdict'][0]} {d['verdict'][1]:.2f}; height color range {rng[0]:.0f} to {rng[1]:.0f} nm about the crop median;"
              f" crop {d['outline'].shape} px at {d['px']:.4f} um")
    for (s, f), (P, A, tg) in gauges.items():
        print(f"  gauge {s}/{f}: {tg['nm_per_percent']:.2f} nm/% CI {np.round(tg['ci95_nm_per_percent'], 2)} r {tg['r']:.3f} "
              f"n_eff {tg['n_eff']:.0f}; {P.size} pixels")


if __name__ == "__main__":
    main()
