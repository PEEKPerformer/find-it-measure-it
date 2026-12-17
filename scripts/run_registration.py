#!/usr/bin/env python
"""Measure cross-modal registration for every channel pair used pixelwise downstream.

Writes outputs/registration/transforms.json, outputs/registration/summary.md and figures.
Run:  .venv/bin/python -I scripts/run_registration.py            (all samples, ~3-5 min)
      .venv/bin/python -I scripts/run_registration.py brass      (one sample; merges into json)

Method (see docs/findings/registration.md):
  1. Several independent "representations" per pair (like matched with like: AFM height vs BSD
     shape-from-shading height, AFM slope vs BSD quadrant difference, AFM curvature vs SE edge
     contrast, FIRE stiffness vs BSD composition, ...). Each is searched for the best translation
     over the whole plausible range on a coarse grid (masked NCC), then refined on a fine grid.
  2. The primary representation is re-registered in small overlapping tiles; translation,
     similarity and affine models are fitted to the tile shifts and the simpler model is kept
     unless a richer one predicts spatially held-out tiles better.
  3. Uncertainty = tile statistics (+) spread between representations (+) a quarter-pixel floor.
     Local residuals after the chosen model are the per-pixel distortion budget.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from fimi import registration as R  # noqa: E402
from fimi.io import SAMPLE_DIRS, load_sample  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "registration"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ============================================================================ feature recipes

def F(kind, sigma=None, hp=None, ln=None, neg=False):
    """Feature callable: kind in raw/hp/gmag/gx/gy/log; sigma/hp/ln in um; neg flips contrast."""
    def fn(img, m, p):
        f, mm = R.feature(img, m, kind, p, sigma_um=sigma, hp_um=hp, ln_um=ln)
        return (-f if neg else f), mm
    fn.desc = f"{'-' if neg else ''}{kind}(s={sigma},hp={hp},ln={ln})"
    return fn


class Src:
    """An array with geometry (Geom) and a label; may be a derived image (e.g. BSD difference)."""
    def __init__(self, arr, geom, label, native_px=None):
        self.arr = np.asarray(arr, dtype=np.float32)
        self.geom = geom
        self.label = label
        self.native_px = native_px or abs(geom.pixel_size[0])

    @classmethod
    def of(cls, ch, label=None, shift=(0.0, 0.0)):
        g = R.geom_of(ch)
        if shift != (0.0, 0.0):
            x0, x1, y0, y1 = g.extent
            g = R.Geom((x0 + shift[0], x1 + shift[0], y0 + shift[1], y1 + shift[1]), g.shape)
        return cls(ch.data, g, label or ch.key)

    def shifted(self, shift, label=None):
        x0, x1, y0, y1 = self.geom.extent
        g = R.Geom((x0 + shift[0], x1 + shift[0], y0 + shift[1], y1 + shift[1]), self.geom.shape)
        return Src(self.arr, g, label or self.label, self.native_px)

    def binned(self, f):
        """f x f block average with the extent adjusted to the new pixel centers."""
        a = self.arr
        ny, nx = (a.shape[0] // f) * f, (a.shape[1] // f) * f
        b = a[:ny, :nx].reshape(ny // f, f, nx // f, f).mean((1, 3))
        px, py = self.geom.pixel_size
        x0, _, y0, _ = self.geom.extent
        x0n, y0n = x0 + (f - 1) / 2 * px, y0 + (f - 1) / 2 * py
        g = R.Geom((x0n, x0n + (b.shape[1] - 1) * px * f, y0n, y0n + (b.shape[0] - 1) * py * f), b.shape)
        return Src(b, g, self.label, self.native_px)

    @property
    def center(self):
        x0, x1, y0, y1 = self.geom.extent
        return ((x0 + x1) / 2, (y0 + y1) / 2)

    def placed(self, A, ref_geom, label=None):
        """Resample onto ref_geom's pixel grid with affine A (own nominal -> reference frame).
        Returns a Src living in the reference frame (NaN outside the footprint)."""
        x0, x1, y0, y1 = ref_geom.extent
        ny, nx = ref_geom.shape
        grid = R.Grid(x0, y0, (x1 - x0) / (nx - 1), nx, ny)
        img, m = R.sample_on_grid(self.arr, self.geom, grid, affine=A, antialias=False)
        img = np.where(m, img, np.nan)
        return Src(img, R.Geom(grid.extent, (ny, nx)), label or self.label + " (registered)", self.native_px)


# ============================================================================ estimation steps

def global_search(src: Src, dst: Src, sf, df, pc, pf, min_overlap=0.3, init=None, search=None,
                  exclusion=1.0, scale=1.0, fine_search=None):
    """Coarse full-range translation search, then fine refinement around the coarse peak."""
    c = R.estimate_translation(src.arr, src.geom, dst.arr, dst.geom, pc, sf, df, init=init, search_um=search,
                               min_overlap=min_overlap, exclusion_um=exclusion, src_scale=scale)
    if c is None:
        return None
    f = R.estimate_translation(src.arr, src.geom, dst.arr, dst.geom, pf, sf, df, init=c["affine"],
                               search_um=fine_search or max(2 * pc, 0.3), min_overlap=0.05,
                               exclusion_um=exclusion / 2)
    f = f or c
    return {"coarse": c, "fine": f, "affine": f["affine"], "shift_um": f["shift_um"],
            "ncc": f["value"], "ratio": c["ratio"], "z": c["z"], "coarse_shift_um": c["shift_um"],
            "second_extra_um": c.get("second_extra_um")}


def tiles_and_model(src: Src, dst: Src, sf, df, p, affine, tile_um, step_um, search_um, min_ncc=0.15,
                    min_ratio=1.05, models=("translation", "similarity", "affine"), iterate=True):
    """Tile analysis + model selection; optionally iterate once from the selected model."""
    tiles, P, Q, ok = R.tile_analysis(src.arr, src.geom, dst.arr, dst.geom, p, sf, df, affine, tile_um, step_um,
                                      search_um, min_ncc=min_ncc, min_ratio=min_ratio)
    if ok.sum() < 6:
        return {"tiles": tiles, "P": P, "Q": Q, "ok": ok, "sel": None}
    sel = R.select_model(P[ok], Q[ok], models=models)
    if iterate:
        tiles2, P2, Q2, ok2 = R.tile_analysis(src.arr, src.geom, dst.arr, dst.geom, p, sf, df, sel["affine"], tile_um,
                                              step_um, search_um, min_ncc=min_ncc, min_ratio=min_ratio)
        if ok2.sum() >= 6:
            sel2 = R.select_model(P2[ok2], Q2[ok2], models=models)
            tiles, P, Q, ok, sel = tiles2, P2, Q2, ok2, sel2
    return {"tiles": tiles, "P": P, "Q": Q, "ok": ok, "sel": sel}


def shift_at(A, pt):
    x, y = R.apply_affine(A, pt[0], pt[1])
    return (float(x - pt[0]), float(y - pt[1]))


def mi_check(src: Src, dst: Src, A, p, radius_um, step_um, src_smooth_um=None, dst_smooth_um=None):
    """Mutual-information scan of extra translations around affine A (independent of NCC).
    Returns (best extra shift (dx, dy), MI map, axis values)."""
    pd = R.prepare(dst.arr, dst.geom, p)
    sm, mm = R.sample_on_grid(src.arr, src.geom, pd.grid, affine=A)
    d = pd.img
    if dst_smooth_um:
        d = R.smooth(d, pd.mask, dst_smooth_um / p)
    if src_smooth_um:
        sm = R.smooth(sm, mm, src_smooth_um / p)
    vals = np.arange(-radius_um, radius_um + 1e-9, step_um)
    M = np.full((len(vals), len(vals)), np.nan)
    for i, dy in enumerate(vals):
        for j, dx in enumerate(vals):
            ox, oy = dx / p, dy / p
            s2 = ndi.shift(sm, (oy, ox), order=1, mode="constant")
            m2 = ndi.shift(mm.astype(float), (oy, ox), order=0, mode="constant") > 0.5
            m = m2 & pd.mask
            M[i, j] = R.mutual_information(s2, d, m, bins=24)
    i, j = np.unravel_index(np.nanargmax(M), M.shape)
    return (float(vals[j]), float(vals[i])), M, vals


def sift_check(src: Src, dst: Src, sf, df, p, A_init):
    """SIFT keypoints on feature images (src placed with A_init on dst's grid), RANSAC similarity.
    Returns dict(n_matches, n_inliers, extra_shift_um at src center) or None if it fails."""
    import cv2
    pd = R.prepare(dst.arr, dst.geom, p)
    sm, mm = R.sample_on_grid(src.arr, src.geom, pd.grid, affine=A_init)
    fs, ms = sf(sm, mm, p); fd, md = df(pd.img, pd.mask, p)
    fs = fs[0] if isinstance(fs, list) else fs; fd = fd[0] if isinstance(fd, list) else fd

    def u8(f, m):
        g = np.clip((f + 3) / 6, 0, 1); g[~m] = 0.5
        return (g * 255).astype(np.uint8)
    sift = cv2.SIFT_create(nfeatures=3000)
    k1, d1 = sift.detectAndCompute(u8(fs, ms), (ms * 255).astype(np.uint8))
    k2, d2 = sift.detectAndCompute(u8(fd, md), (md * 255).astype(np.uint8))
    if d1 is None or d2 is None or len(k1) < 5 or len(k2) < 5:
        return {"n_matches": 0, "n_inliers": 0}
    matches = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [m for m, n in (x for x in matches if len(x) == 2) if m.distance < 0.8 * n.distance]
    if len(good) < 5:
        return {"n_matches": len(good), "n_inliers": 0}
    a = np.float32([k1[m.queryIdx].pt for m in good]); b = np.float32([k2[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    n_in = int(inl.sum()) if inl is not None else 0
    if M is None or n_in < 6:
        return {"n_matches": len(good), "n_inliers": n_in}
    # pixel transform on the common grid -> extra world shift at the src center
    cx, cy = src.center
    tx, ty = R.apply_affine(A_init, cx, cy)
    pc_, pr_ = pd.grid.to_pixel(tx, ty)
    qc = M[0, 0] * pc_ + M[0, 1] * pr_ + M[0, 2]; qr = M[1, 0] * pc_ + M[1, 1] * pr_ + M[1, 2]
    rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))); sc = float(np.hypot(M[0, 0], M[1, 0]))
    return {"n_matches": len(good), "n_inliers": n_in, "extra_shift_um": [float((qc - pc_) * p), float((qr - pr_) * p)],
            "rotation_deg": rot, "scale": sc}


# ============================================================================ figures

def _pct(a, m):
    v = a[m] if m is not None and m.any() else a[np.isfinite(a)]
    lo, hi = np.percentile(v, [1, 99])
    out = np.clip((a - lo) / (hi - lo + 1e-12), 0, 1)
    if m is not None:
        out = np.where(m, out, 0)
    return out


def composite(dst_img, dst_m, src_img, src_m):
    """Magenta = dst (reference), green = src; gray where they agree."""
    d = _pct(dst_img, dst_m); s = _pct(src_img, src_m)
    rgb = np.stack([d, s, d], -1)
    rgb[~src_m] = np.stack([d, d, d], -1)[~src_m] * 0.5
    return rgb


def checker(dst_img, dst_m, src_img, src_m, n=8):
    d = _pct(dst_img, dst_m); s = _pct(src_img, src_m)
    H, W = d.shape
    yy, xx = np.mgrid[0:H, 0:W]
    sq = ((yy * n // H) + (xx * n // W)) % 2 == 0
    out = np.where(sq & src_m, s, d)
    return out


def overlay_figure(fname, title, src: Src, dst: Src, src_disp, dst_disp, p, placements, surface=None,
                   markers=None, crop=None):
    """placements: list of (label, affine). Composites on dst's grid (cropped to src footprint)."""
    pd = R.prepare(dst.arr, dst.geom, p)
    dimg, dm = dst_disp(pd.img, pd.mask, p)
    dimg = dimg[0] if isinstance(dimg, list) else dimg
    n = len(placements) + 1 + (surface is not None)
    fig, axs = plt.subplots(1, n, figsize=(5.2 * n, 5.6))
    ext = pd.grid.extent
    imext = (ext[0] - p / 2, ext[1] + p / 2, ext[3] + p / 2, ext[2] - p / 2)
    last = None
    for ax, (lab, A) in zip(axs, placements):
        sm, smask = R.sample_on_grid(src.arr, src.geom, pd.grid, affine=A)
        simg, sm2 = src_disp(sm, smask, p)
        simg = simg[0] if isinstance(simg, list) else simg
        ax.imshow(composite(dimg, dm, simg, sm2), extent=imext, interpolation="nearest")
        ax.set_title(lab, fontsize=9)
        last = (simg, sm2)
    ax = axs[len(placements)]
    ax.imshow(checker(dimg, dm, *last), cmap="gray", extent=imext, interpolation="nearest")
    ax.set_title("checkerboard, last placement", fontsize=9)
    for a in axs[:len(placements) + 1]:
        if crop is not None:
            a.set_xlim(crop[0], crop[1]); a.set_ylim(crop[3], crop[2])
        a.set_xlabel("stage x (um)"); a.set_ylabel("stage y (um)")
    if surface is not None:
        ax = axs[-1]
        S, sext = surface
        ax.imshow(S, extent=(sext[0], sext[1], sext[3], sext[2]), cmap="viridis")
        ax.invert_yaxis()
        for (lab, xy, mk) in (markers or []):
            ax.plot(*xy, mk, ms=12, mew=2, label=lab)
        ax.legend(fontsize=7, loc="lower right"); ax.set_title("coarse NCC vs shift (um)", fontsize=9)
        ax.set_xlabel("dx (um)"); ax.set_ylabel("dy (um)")
    fig.suptitle(title + "\n[composite: reference in magenta, moved channel in green; white/gray/black = both agree, "
                 "colored fringes = mismatch]", fontsize=10)
    plt.tight_layout(); fig.savefig(OUT / fname, dpi=80); plt.close(fig)


def zoom_figure(fname, title, src: Src, dst: Src, src_disp, dst_disp, p, A, crop, A_alt=None, alt_label=None,
                contour_q=(5, 95)):
    """Side-by-side crops on a shared world grid: reference | moved channel (measured transform) |
    reference with the moved channel's dark/bright feature contours (red/cyan), optionally also for
    an alternative placement (e.g. the vendor landmark or nominal coordinates)."""
    x0, x1, y0, y1 = crop
    g = R.Grid(x0, y0, p, int(round((x1 - x0) / p)) + 1, int(round((y1 - y0) / p)) + 1)
    d, dm = R.sample_on_grid(dst.arr, dst.geom, g)
    dimg, dmm = dst_disp(d, dm, p); dimg = dimg[0] if isinstance(dimg, list) else dimg
    places = [("measured", A)] + ([(alt_label, A_alt)] if A_alt is not None else [])
    fig, axs = plt.subplots(1, 2 + len(places), figsize=(5.0 * (2 + len(places)), 5.3))
    ext = (g.extent[0], g.extent[1], g.extent[3], g.extent[2])
    axs[0].imshow(_pct(dimg, dmm), cmap="gray", extent=ext); axs[0].set_title(f"reference: {dst.label}", fontsize=9)
    for k, (lab, AA) in enumerate(places):
        sm, smm = R.sample_on_grid(src.arr, src.geom, g, affine=AA)
        simg, smm2 = src_disp(sm, smm, p); simg = simg[0] if isinstance(simg, list) else simg
        if k == 0:
            axs[1].imshow(_pct(simg, smm2), cmap="gray", extent=ext); axs[1].set_title(f"{src.label}, measured placement", fontsize=9)
        ax = axs[2 + k]
        ax.imshow(_pct(dimg, dmm), cmap="gray", extent=ext)
        sm_s = ndi.gaussian_filter(np.where(smm2, simg, np.median(simg[smm2]) if smm2.any() else 0), 1.0)
        if smm2.any():
            lo, hi = np.percentile(sm_s[smm2], contour_q)
            xs = np.linspace(g.extent[0], g.extent[1], g.nx); ys = np.linspace(g.extent[2], g.extent[3], g.ny)
            ax.contour(xs, ys, np.where(smm2, sm_s, np.nan), levels=[lo], colors="r", linewidths=0.7)
            ax.contour(xs, ys, np.where(smm2, sm_s, np.nan), levels=[hi], colors="c", linewidths=0.7)
        ax.set_title(f"reference + moved-channel contours ({lab})", fontsize=9)
    for ax in axs:
        ax.set_xticks(np.arange(np.ceil(x0), x1 + 1e-9, max(1, round((x1 - x0) / 5))))
        ax.set_yticks(np.arange(np.ceil(y0), y1 + 1e-9, max(1, round((y1 - y0) / 5))))
        ax.grid(True, color="y", lw=0.4, alpha=0.6)
        ax.set_xlabel("stage x (um)")
    axs[0].set_ylabel("stage y (um)")
    fig.suptitle(title + "  [red/cyan = dark/bright features of the moved channel; yellow grid shared by all panels]", fontsize=10)
    plt.tight_layout(); fig.savefig(OUT / fname, dpi=80); plt.close(fig)


def local_shift_figure(fname, title, tm, A_final, center):
    """Quiver of tile residuals after the final model + histogram of their magnitudes.
    Statistics in the histogram title for model inliers equal transforms.json's residual_local_shift;
    tiles rejected by the robust fit (>3 MAD) are drawn in red and counted separately."""
    P, Q, ok = tm["P"], tm["Q"], tm["ok"]
    inl = np.zeros(len(P), bool)
    if tm.get("sel") is not None:
        inl[np.flatnonzero(ok)] = np.asarray(tm["sel"]["inliers"], bool)
    else:
        inl = ok.copy()
    out_ = ok & ~inl
    r = R.residuals(A_final, P, Q)
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.4))
    mag = np.hypot(r[:, 0], r[:, 1])
    if inl.any():
        scale = max(np.percentile(mag[inl], 90), 1e-3)
        L = 0.08 * (P[:, 0].max() - P[:, 0].min() + 1e-6)
        k = L / scale
        ax = axs[0]
        ax.quiver(P[inl, 0], P[inl, 1], r[inl, 0] * k, r[inl, 1] * k, mag[inl], angles="xy", scale_units="xy", scale=1, cmap="viridis")
        if out_.any():
            ax.quiver(P[out_, 0], P[out_, 1], r[out_, 0] * k, r[out_, 1] * k, color="r", angles="xy", scale_units="xy", scale=1,
                      label="outlier tile (>3 MAD, not in fit)")
        ax.scatter(P[~ok, 0], P[~ok, 1], marker="x", c="r", s=15, label="tile failed to register")
        ax.set_aspect("equal"); ax.invert_yaxis(); ax.legend(fontsize=7)
        ax.set_title(f"residual local shift after model (arrow = {scale:.3f} um at length {L:.2f})", fontsize=9)
        ax.set_xlabel("nominal x (um)"); ax.set_ylabel("nominal y (um)")
        # displacement relative to the shift at the center, before model (raw distortion)
        D = Q - P - np.array(shift_at(A_final, center))
        ax = axs[1]
        dm = np.hypot(D[:, 0], D[:, 1]); s2 = max(np.percentile(dm[inl], 90), 1e-3); k2 = L / s2
        ax.quiver(P[inl, 0], P[inl, 1], D[inl, 0] * k2, D[inl, 1] * k2, dm[inl], angles="xy", scale_units="xy", scale=1, cmap="magma")
        ax.set_aspect("equal"); ax.invert_yaxis()
        ax.set_title(f"tile shift minus shift at center (pure-translation view; arrow = {s2:.3f} um)", fontsize=9)
        ax.set_xlabel("nominal x (um)")
        bins = np.linspace(0, max(mag[ok].max(), 1e-3), 21)
        axs[2].hist(mag[inl], bins=bins, color="0.4", label="model inliers")
        if out_.any():
            axs[2].hist(mag[out_], bins=bins, color="r", label="outliers (>3 MAD)")
        axs[2].legend(fontsize=7)
        axs[2].set_xlabel("|residual| (um)"); axs[2].set_ylabel("tiles")
        axs[2].set_title(f"inliers n={inl.sum()} rms={np.sqrt(np.mean(mag[inl] ** 2)):.3f} um, p90={np.percentile(mag[inl], 90):.3f}"
                         f" | all {ok.sum()} registered: rms={np.sqrt(np.mean(mag[ok] ** 2)):.3f}", fontsize=9)
    fig.suptitle(title, fontsize=10)
    plt.tight_layout(); fig.savefig(OUT / fname, dpi=80); plt.close(fig)


# ============================================================================ pair driver

def register_pair(cfg):
    """cfg keys: id, title, src (Src), reps [dict(name, dst Src, sf, df, role)], pc, pf, min_overlap,
    search, init, exclusion, tile (dict or None), models, display (src_disp, dst_disp, dst Src), crop."""
    log(f"--- {cfg['id']}")
    src: Src = cfg["src"]
    res = {"id": cfg["id"], "reps": []}
    prim = None
    for rep in cfg["reps"]:
        g = global_search(src, rep["dst"], rep["sf"], rep["df"], cfg["pc"], cfg["pf"], cfg.get("min_overlap", 0.3),
                          init=rep.get("init", cfg.get("init")), search=rep.get("search", cfg.get("search")),
                          exclusion=cfg.get("exclusion", 1.0), fine_search=cfg.get("fine_search"))
        if g is None:
            log(f"  {rep['name']}: no valid overlap"); continue
        item = {"name": rep["name"], "role": rep["role"], "dst": rep["dst"].label,
                "shift_um": [round(v, 4) for v in g["shift_um"]], "ncc": round(g["ncc"], 4),
                "peak_ratio": round(g["ratio"], 3), "peak_z": round(g["z"], 2),
                "coarse_shift_um": [round(v, 3) for v in g["coarse_shift_um"]],
                "src_feature": getattr(rep["sf"], "desc", ""), "dst_feature": getattr(rep["df"], "desc", ""),
                "_g": g, "_rep": rep}
        if cfg.get("tile") and rep["role"] in ("primary", "check"):
            t = cfg["tile"]
            tm = tiles_and_model(src, rep["dst"], rep["sf"], rep["df"], t["p"], g["affine"], t["tile_um"], t["step_um"],
                                 t["search_um"], t.get("min_ncc", 0.15), t.get("min_ratio", 1.05),
                                 models=cfg.get("models", ("translation", "similarity", "affine")))
            item["_tm"] = tm
            if tm["sel"] is not None:
                sel = tm["sel"]
                item["tiles_ok"] = int(tm["ok"].sum()); item["tiles_total"] = len(tm["tiles"])
                item["model"] = sel["model"]
                item["cv_rms_um"] = {k: round(v, 4) for k, v in sel["cv_rms_um"].items()}
                item["model_shift_um"] = [round(v, 4) for v in shift_at(sel["affine"], src.center)]
                item["decomp"] = {k: (round(v, 5) if not isinstance(v, list) else [round(x, 4) for x in v])
                                  for k, v in R.decompose_affine(sel["affine"], src.center).items()}
                item["residual"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sel["residual"].items()}
            else:
                item["tiles_ok"] = int(tm["ok"].sum()); item["tiles_total"] = len(tm["tiles"])
        log(f"  {rep['name']:28s} [{rep['role']}] shift=({g['shift_um'][0]:+.3f},{g['shift_um'][1]:+.3f}) ncc={g['ncc']:.3f} "
            f"ratio={g['ratio']:.2f} z={g['z']:.1f}" + (f" | tiles {item.get('tiles_ok')}/{item.get('tiles_total')} model={item.get('model')} "
                                                       f"at-center={item.get('model_shift_um')} cv={item.get('cv_rms_um')}" if "_tm" in item else ""))
        res["reps"].append(item)
        if rep["role"] == "primary":
            prim = item
    if prim is None:
        raise RuntimeError(f"{cfg['id']}: primary representation failed")
    # ---- final transform
    sel = prim.get("_tm", {}).get("sel") if "_tm" in prim else None
    if sel is not None and cfg.get("use_tile_model", True):
        A = sel["affine"]; model = sel["model"]
    else:
        A = prim["_g"]["affine"]; model = "translation" if cfg.get("init") is None else "init+translation"
    center = src.center
    t_c = shift_at(A, center)
    # ---- uncertainty: tile statistics (+) representation spread (+) floor
    if sel is not None:
        r = sel["residual_vectors"][sel["inliers"]]
        t = cfg["tile"]
        n_eff = max(len(r) * min(1.0, (t["step_um"] / t["tile_um"]) ** 2), 1.0)
        stat = np.std(r, axis=0) / np.sqrt(n_eff)
    else:
        stat = np.array([np.nan, np.nan])
    agree = []
    for it in res["reps"]:
        if it is prim or it["role"] == "info":
            continue
        tsel = it.get("_tm", {}).get("sel") if "_tm" in it else None
        if tsel is not None and int(it["_tm"]["ok"].sum()) >= 8 and model in tsel["fits"]:
            est = shift_at(tsel["fits"][model], center)   # same model fitted to this representation's tiles
            it["comparison"] = f"{model} fit to own tiles, evaluated at frame center"
        else:
            est = it["shift_um"]                           # global translation (biased if distortion is large)
            it["comparison"] = "global translation estimate"
        if it["peak_ratio"] < cfg.get("min_check_ratio", 1.3):
            it["agrees"] = False; it["excluded"] = "peak ratio below threshold (ambiguous match)"
            continue
        d = np.array(est) - np.array(t_c)
        it["delta_from_final_um"] = [round(float(v), 4) for v in d]
        it["agrees"] = bool(np.hypot(*d) <= cfg.get("agree_um", 0.5))
        _classify_precision(it, tsel, model, sel, cfg)
        if it["agrees"] and it["precise"]:
            agree.append(d)
    spread = np.sqrt(np.mean(np.square(agree), axis=0)) if agree else np.array([np.nan, np.nan])
    floor = 0.25 * max(src.native_px, cfg["reps"][0]["dst"].native_px)
    comps = [np.nan_to_num(stat), np.nan_to_num(spread), np.array([floor, floor])]
    sigma = np.sqrt(sum(c ** 2 for c in comps))
    if not agree and cfg.get("sigma_if_no_check") is not None:
        sigma = np.maximum(sigma, cfg["sigma_if_no_check"])
    resid = sel["residual"] if sel is not None else None
    budget = float(np.sqrt(np.sum(sigma ** 2) + (resid["rms_um"] ** 2 if resid else 0.0)))
    out = {
        "id": cfg["id"], "src_frame": cfg["src_frame"], "dst_frame": cfg["dst_frame"],
        "src": src.label, "dst": cfg["reps"][0]["dst"].label,
        "model": model, "affine_um": np.round(A, 8).tolist(), "center_um": [round(c, 4) for c in center],
        "dx_um": round(t_c[0], 4), "dy_um": round(t_c[1], 4),
        "decomposition": {k: (round(v, 5) if not isinstance(v, list) else [round(x, 4) for x in v])
                          for k, v in R.decompose_affine(A, center).items()},
        "sigma_um": [round(float(s), 4) for s in sigma],
        "sigma_components_um": {"tile_statistics": [round(float(v), 4) for v in comps[0]],
                                "representation_spread": [round(float(v), 4) for v in comps[1]],
                                "quarter_pixel_floor": round(floor, 4)},
        "residual_local_shift": resid, "pixelwise_error_budget_um": round(budget, 4),
        "n_agreeing_checks": len(agree),
        "n_imprecise_but_consistent_checks": sum(1 for it in res["reps"] if it.get("consistent_within_3_own_sigma")),
        "peak_ratio": prim["peak_ratio"], "peak_ncc": prim["ncc"], "peak_z": prim["peak_z"],
        "method": f"{prim['name']}: masked NCC, coarse {cfg['pc']} um grid full-range search, fine {cfg['pf']} um"
                  + (f"; {cfg['tile']['tile_um']} um tiles every {cfg['tile']['step_um']} um, model={model} chosen by spatial hold-out" if sel is not None else ""),
        "representations": [{k: v for k, v in it.items() if not k.startswith("_")} for it in res["reps"]],
    }
    if sel is not None:
        out["cv_rms_um"] = {k: round(v, 4) for k, v in sel["cv_rms_um"].items()}
        out["tiles_ok"] = int(prim["_tm"]["ok"].sum()); out["tiles_total"] = len(prim["_tm"]["tiles"])
    # nominal comparison
    out["nominal_offset_um"] = round(float(np.hypot(*t_c)), 4)
    log(f"  => {model} at center ({t_c[0]:+.3f},{t_c[1]:+.3f}) sigma=({sigma[0]:.3f},{sigma[1]:.3f}) budget={budget:.3f} "
        f"agree={len(agree)} resid={resid and round(resid['rms_um'], 3)}")
    out["_prim"] = prim; out["_A"] = A; out["_cfg"] = cfg; out["_t_prim"] = np.array(t_c)
    return out


def _own_sigma(tsel, tile_cfg):
    """Statistical 1-sigma (per axis) of a representation's own tile-based fit at the center."""
    r = tsel["residual_vectors"][tsel["inliers"]]
    n_eff = max(len(r) * min(1.0, (tile_cfg["step_um"] / tile_cfg["tile_um"]) ** 2), 1.0)
    return np.std(r, axis=0) / np.sqrt(n_eff)


def _classify_precision(it, tsel, model, prim_sel, cfg):
    """A check is 'precise' if its own tiles fit the model about as well as the primary's
    (held-out RMS <= 2x primary), or, without tiles, if its peak is distinct (ratio >= 1.5).
    Imprecise checks do not enter the spread; we only test that they agree within their own noise."""
    if tsel is not None and prim_sel is not None and model in tsel["cv_rms_um"]:
        own, prim = tsel["cv_rms_um"][model], prim_sel["cv_rms_um"][model]
        it["precise"] = bool(np.isfinite(own) and own <= 2 * prim)
        if not it["precise"]:
            s_i = _own_sigma(tsel, cfg["tile"])
            d = np.array(it["delta_from_final_um"])
            it["own_sigma_um"] = [round(float(v), 4) for v in s_i]
            it["consistent_within_3_own_sigma"] = bool(np.all(np.abs(d) <= 3 * np.sqrt(s_i ** 2 + 1e-6)))
            it["note"] = f"imprecise check (own held-out rms {own:.2f} um vs primary {prim:.2f}); not used for the spread"
    else:
        it["precise"] = bool(it["peak_ratio"] >= 1.5)


def add_local_field(o):
    """Smooth local displacement field from the primary's tile residuals; bandwidth chosen by
    leave-one-out (LOO) error. Recommended only if LOO rms < 0.8 x the residual rms after the model."""
    prim = o["_prim"]
    tm = prim.get("_tm") if "_tm" in prim else None
    if tm is None or tm["sel"] is None or tm["ok"].sum() < 9:
        return
    sel = tm["sel"]; A = o["_A"]
    P = tm["P"][tm["ok"]][sel["inliers"]]; Q = tm["Q"][tm["ok"]][sel["inliers"]]
    Ax, Ay = R.apply_affine(A, P[:, 0], P[:, 1])
    C = np.stack([Ax, Ay], 1); V = Q - C
    step = o["_cfg"]["tile"]["step_um"]
    best = None
    for k in (1.0, 1.5, 2.0):
        loo, _ = R.local_field_loo(C, V, k * step)
        if best is None or loo < best[0]:
            best = (loo, k * step)
    rr = float(np.sqrt(np.mean((V ** 2).sum(1))))
    rec = bool(best[0] < 0.8 * rr)
    o["local_field"] = {"centers_um": np.round(C, 4).tolist(), "vectors_um": np.round(V, 4).tolist(),
                        "bandwidth_um": best[1], "residual_rms_um": round(rr, 4), "loo_rms_um": round(best[0], 4),
                        "recommended": rec,
                        "note": "apply with registered(..., local=True); LOO = error predicting each tile from its neighbors"}
    if rec:
        o["pixelwise_error_budget_with_local_um"] = round(float(np.sqrt(np.sum(np.square(o["sigma_um"])) + best[0] ** 2)), 4)
    log(f"  local field: residual rms {rr:.3f} -> LOO {best[0]:.3f} (h={best[1]}) recommended={rec}")


def landmark_check(o, ref_pts, mov_pts, name, agree_um=None, min_n=30):
    """Independent check by blob-centroid matching (contrast-independent); appended as a representation."""
    A = o["_A"]
    m = R.match_landmarks(ref_pts, mov_pts, A, rmax_um=0.5)
    c = o["center_um"]
    base = shift_at(A, c)
    if not np.isfinite(m["extra_shift_um"][0]):
        o["representations"].append({"name": name, "role": "check", "method": "blob centroids", "n_matched": m["n_matched"],
                                     "agrees": False, "excluded": "too few matched landmarks"})
        return
    est = np.array(base) + np.array(m["extra_shift_um"])
    d = est - np.array([o["dx_um"], o["dy_um"]])
    it = {"name": name, "role": "check", "method": "blob centroids (nearest-neighbor matching, robust mean)",
          "shift_um": [round(float(v), 4) for v in est], "n_matched": m["n_matched"], "sem_um": [round(v, 4) for v in m["sem_um"]],
          "mad_um": [round(v, 4) for v in m["mad_um"]], "peak_ratio": None, "ncc": None,
          "delta_from_final_um": [round(float(v), 4) for v in d], "comparison": "landmark translation on top of the final model",
          "agrees": bool(np.hypot(*d) <= (agree_um or o["_cfg"].get("agree_um", 0.5))), "precise": bool(m["n_matched"] >= min_n)}
    o["representations"].append(it)
    log(f"  landmarks {name}: n={m['n_matched']} delta={np.round(d, 3)} sem={np.round(m['sem_um'], 3)}")
    _recompute_sigma(o, o["_cfg"])


def grade(out, good_um, usable_um, note_good="", force=None, why=None):
    """Grade from the error budget + evidence; `force` overrides after visual review (with `why`)."""
    add_local_field(out)
    b = out["pixelwise_error_budget_um"]
    if force:
        g = force
    elif out["peak_ratio"] < 1.3 or out["n_agreeing_checks"] == 0:
        g = "unreliable" if out["peak_ratio"] < 1.3 else ("usable" if b <= usable_um else "unreliable")
    elif b <= good_um:
        g = "good"
    elif b <= usable_um:
        g = "usable"
    else:
        g = "unreliable"
    out["grade"] = g
    out["grade_thresholds_um"] = {"good": good_um, "usable": usable_um}
    out["justification"] = why or (f"budget {b:.2f} um (sigma {out['sigma_um'][0]:.2f}/{out['sigma_um'][1]:.2f}, local rms "
                                   f"{(out['residual_local_shift'] or {}).get('rms_um', float('nan')):.2f}); peak ratio "
                                   f"{out['peak_ratio']:.2f}; {out['n_agreeing_checks']} independent check(s) agree. {note_good}").strip()
    lf = out.get("local_field")
    if lf and lf["recommended"] and not why:
        out["justification"] += (f" Optional local correction (registered(..., local=True)) cuts the local rms to "
                                 f"{lf['loo_rms_um']:.2f} um (leave-one-out).")
    return out


def figures_for(out, disp_src, disp_dst, p, title_extra="", extra_placements=(), markers=(), crop=None, dst_disp_src=None):
    cfg = out["_cfg"]; prim = out["_prim"]; src = cfg["src"]
    dst = dst_disp_src or cfg["reps"][0]["dst"]
    g = prim["_g"]
    S = g["coarse"]
    placements = [("nominal stage coordinates", R.identity_affine())] + list(extra_placements) + \
                 [(f"measured ({out['model']})", out["_A"])]
    mk = [("measured", tuple(g["coarse_shift_um"]), "r+")] + list(markers)
    if g.get("second_extra_um") is not None and cfg.get("init") is None:
        mk.append(("2nd peak", tuple(g["second_extra_um"]), "wx"))
    overlay_figure(f"{out['id']}_overlay.png", f"{out['id']}: {src.label} -> {dst.label} {title_extra}", src, dst, disp_src, disp_dst, p,
                   placements, surface=(S["surface"], S["surface_extent"]) if cfg.get("init") is None else None,
                   markers=mk, crop=crop)
    if "_tm" in prim and prim["_tm"]["sel"] is not None:
        local_shift_figure(f"{out['id']}_local_shifts.png", f"{out['id']}: tile shifts ({prim['name']})", prim["_tm"], out["_A"], src.center)


def clean(out):
    return {k: v for k, v in out.items() if not k.startswith("_")}


# ============================================================================ BRASS

def vendor_brass_landmark():
    d = SAMPLE_DIRS["brass"] / "metadata" / "cross_modal_registration.json"
    j = json.loads(d.read_text())["afm_to_sem"]
    return j["anchor_afm_xy_pixels"], j["anchor_sem_xy_pixels"]


def run_brass():
    s = load_sample("brass")
    se = Src.of(s["main/se"]); comp = Src.of(s["main/bsd_comp"]); hgt = Src.of(s["main/bsd_height"])
    q = {k: s[f"main/bsd_{k}"].data.astype(np.float64) for k in ("ne", "nw", "se", "sw")}
    gq = R.geom_of(s["main/bsd_ne"])
    bsum = Src(sum(q.values()), gq, "bsd quadrant sum")
    results = {}
    # ---- 1. BSD raster vs SE raster
    cfg = dict(id="brass_bsd_to_se", src=comp, src_frame="bsd", dst_frame="se", pc=0.06, pf=0.028, min_overlap=0.5,
               exclusion=0.5, fine_search=0.2,
               reps=[dict(name="bsd_comp~se (LN)", dst=se, sf=F("raw", 0.06, 2.0, 1.0), df=F("raw", 0.06, 2.0, 1.0), role="primary"),
                     dict(name="bsd_sum~se", dst=se, sf=F("raw", 0.06, 2.0), df=F("raw", 0.06, 2.0), role="check", src=bsum),
                     dict(name="bsd_comp~se", dst=se, sf=F("raw", 0.06, 2.0), df=F("raw", 0.06, 2.0), role="check")],
               tile=dict(p=0.028, tile_um=4.0, step_um=3.0, search_um=0.4), models=("translation", "affine"))
    o = register_pair_multi_src(cfg)
    grade(o, 0.05, 0.3)
    figures_for(o, F("raw", 0.03, 2.0), F("raw", 0.03, 2.0), 0.028, crop=(523, 531, -262, -254))
    results["bsd_to_se"] = o
    A_bsd = o["_A"]
    gse = se.geom
    # BSD-derived images placed in the SE (reference) frame with the measured BSD transform
    hgt_r = hgt.placed(A_bsd, gse); comp_r = comp.placed(A_bsd, gse)
    dqx = (q["ne"] + q["se"]) - (q["nw"] + q["sw"]); dqy = (q["se"] + q["sw"]) - (q["ne"] + q["nw"])
    bsd_x = Src(dqx, gq, "BSD (NE+SE)-(NW+SW)").placed(A_bsd, gse)
    bsd_y = Src(dqy, gq, "BSD (SE+SW)-(NE+NW)").placed(A_bsd, gse)
    bsd_mag = Src(np.hypot(dqx, dqy), gq, "BSD |quadrant difference|").placed(A_bsd, gse)
    # ---- 2. AFM trace -> SE
    afm = Src.of(s["main/afm_trace"])
    reps = [dict(name="afm_curvature~se (LN)", dst=se, sf=F("log", 0.1, None, 1.0), df=F("raw", 0.1, 2.0, 1.0), role="primary"),
            dict(name="afm_height~bsd_height (LN)", dst=hgt_r, sf=F("raw", 0.1, 2.0, 1.0), df=F("raw", 0.1, 2.0, 1.0), role="check"),
            dict(name="afm_d/dy~bsd_y (LN)", dst=bsd_y, sf=F("gy", 0.1, 2.0, 1.0), df=F("raw", 0.1, 2.0, 1.0), role="check"),
            dict(name="afm_d/dx~bsd_x (LN)", dst=bsd_x, sf=F("gx", 0.1, 2.0, 1.0), df=F("raw", 0.1, 2.0, 1.0), role="check"),
            dict(name="afm_|grad|~bsd_|diff| (LN)", dst=bsd_mag, sf=F("gmag", 0.1, 2.0, 1.0), df=F("raw", 0.1, 2.0, 1.0), role="check"),
            dict(name="afm_height~bsd_height (inclusion-dominated)", dst=hgt_r, sf=F("raw", 0.1, 3.0), df=F("raw", 0.1, 3.0), role="info"),
            dict(name="afm_|grad|~se (LN)", dst=se, sf=F("gmag", 0.1, 2.0, 1.0), df=F("raw", 0.1, 2.0, 1.0), role="info")]
    cfg = dict(id="brass_afm_trace_to_se", src=afm, src_frame="afm_trace", dst_frame="se", pc=0.15, pf=0.05, min_overlap=0.3,
               exclusion=1.0, fine_search=1.0, reps=reps, agree_um=0.5,
               tile=dict(p=0.05, tile_um=4.0, step_um=2.0, search_um=1.5, min_ncc=0.1, min_ratio=1.1))
    o = register_pair(cfg)
    # independent checks: mutual information (raw AFM height vs raw SE) and SIFT keypoints
    mi_shift, _, _ = mi_check(afm, se, o["_A"], 0.1, 1.0, 0.1, src_smooth_um=0.1, dst_smooth_um=0.1)
    o["mutual_information_check"] = {"extra_shift_um": mi_shift, "note": "MI(AFM height, SE intensity) maximized over +-1 um extra translation on top of the measured transform"}
    sc = sift_check(afm, se, F("log", 0.1, None, 1.0), F("raw", 0.1, 2.0, 1.0), 0.05, R.shift_affine(o["dx_um"], o["dy_um"]))
    o["sift_check"] = sc
    log(f"  MI extra shift {mi_shift}; SIFT {sc}")
    # vendor landmark comparison
    (ac, ar), (sc_, sr) = vendor_brass_landmark()
    ga = R.geom_of(s["main/afm_trace"]); gs = R.geom_of(s["main/se"])
    P = np.array(ga.pixel_to_world(ac, ar), float); Qv = np.array(gs.pixel_to_world(sc_, sr), float)
    vendor_shift = Qv - P
    mine_at_anchor = np.array(R.apply_affine(o["_A"], P[0], P[1]))
    o["vendor_landmark"] = {"afm_px": [ac, ar], "se_px": [sc_, sr], "vendor_shift_um": [round(float(v), 3) for v in vendor_shift],
                            "measured_shift_at_anchor_um": [round(float(v), 3) for v in (mine_at_anchor - P)],
                            "vendor_minus_measured_at_anchor_um": [round(float(v), 3) for v in (Qv - mine_at_anchor)],
                            "vendor_minus_measured_at_center_um": [round(float(vendor_shift[0] - o["dx_um"]), 3), round(float(vendor_shift[1] - o["dy_um"]), 3)]}
    log(f"  vendor landmark shift {vendor_shift}, measured at anchor {mine_at_anchor - P}")
    grade(o, 0.25, 1.0)
    vend_A = R.shift_affine(*vendor_shift)
    figures_for(o, F("raw", 0.05, 3.0), F("raw", 0.05, 3.0), 0.05,
                extra_placements=[("vendor single landmark", vend_A)],
                markers=[("vendor landmark", tuple(vendor_shift), "wx"), ("nominal", (0, 0), "w+")])
    # zoomed overlay on scratches (curvature vs SE) for the visual check
    zoom_figure("brass_afm_trace_to_se_zoom.png", "brass AFM trace -> SE (inclusion + scratches)", afm, se,
                F("raw", 0.04, 1.5), F("raw", 0.04, 1.5), 0.03, o["_A"], crop=(519, 531, -262, -250),
                A_alt=vend_A, alt_label="vendor single landmark")
    zoom_figure("brass_afm_trace_to_se_zoom2.png", "brass AFM trace -> SE (scratches, lower left of the AFM field)", afm, se,
                F("raw", 0.04, 1.0), F("raw", 0.04, 1.0), 0.03, o["_A"], crop=(518, 528, -250, -240),
                A_alt=vend_A, alt_label="vendor single landmark", contour_q=(3, 97))
    results["afm_trace_to_se"] = o
    A_tr = o["_A"]
    # ---- 3. AFM retrace: direct to trace (same scan), plus independent route to SE
    afm_r = Src.of(s["main/afm_retrace"])
    cfg = dict(id="brass_afm_retrace_to_afm_trace", src=afm_r, src_frame="afm_retrace", dst_frame="afm_trace", pc=0.05, pf=0.02,
               min_overlap=0.5, exclusion=0.3, fine_search=0.15,
               reps=[dict(name="height~height (LN)", dst=Src.of(s["main/afm_trace"]), sf=F("raw", 0.05, 2.0, 1.0), df=F("raw", 0.05, 2.0, 1.0), role="primary"),
                     dict(name="height~height", dst=Src.of(s["main/afm_trace"]), sf=F("raw", 0.05, 2.0), df=F("raw", 0.05, 2.0), role="check")],
               tile=dict(p=0.048, tile_um=3.0, step_um=2.0, search_um=0.4), models=("translation", "affine"))
    o = register_pair(cfg)
    grade(o, 0.05, 0.25)
    figures_for(o, F("raw", 0.05, 2.0), F("raw", 0.05, 2.0), 0.048)
    results["afm_retrace_to_afm_trace"] = o
    A_rt_tr = o["_A"]
    A_rt = R.compose_affine(A_tr, A_rt_tr)
    cfg = dict(id="brass_afm_retrace_to_se", src=afm_r, src_frame="afm_retrace", dst_frame="se", pc=0.15, pf=0.05, min_overlap=0.3,
               exclusion=1.0, fine_search=1.0, agree_um=0.5,
               reps=[dict(name="afm_curvature~se (LN)", dst=se, sf=F("log", 0.1, None, 1.0), df=F("raw", 0.1, 2.0, 1.0), role="primary"),
                     dict(name="afm_height~bsd_height (LN)", dst=hgt_r, sf=F("raw", 0.1, 2.0, 1.0), df=F("raw", 0.1, 2.0, 1.0), role="check")],
               tile=dict(p=0.05, tile_um=4.0, step_um=2.0, search_um=1.5, min_ncc=0.1, min_ratio=1.1))
    o = register_pair(cfg)
    # closure: retrace->SE direct vs (trace->SE) o (retrace->trace), compared over the AFM field, using the same
    # model class for the direct fit as for the chain (affine fitted to the direct fit's own tiles)
    xs, ys = np.meshgrid(np.linspace(*afm_r.geom.extent[:2], 5), np.linspace(*afm_r.geom.extent[2:], 5))
    A_direct = o["_prim"]["_tm"]["sel"]["fits"][results["afm_trace_to_se"]["model"]]
    d = np.hypot(*(np.array(R.apply_affine(A_direct, xs, ys)) - np.array(R.apply_affine(A_rt, xs, ys))))
    o["closure_vs_trace_chain_um"] = {"rms": round(float(np.sqrt(np.mean(d ** 2))), 4), "max": round(float(d.max()), 4),
                                      "model_compared": results["afm_trace_to_se"]["model"]}
    log(f"  closure retrace direct vs via trace: {o['closure_vs_trace_chain_um']}")
    grade(o, 0.25, 1.0)
    figures_for(o, F("raw", 0.05, 3.0), F("raw", 0.05, 3.0), 0.05)
    results["afm_retrace_to_se"] = o
    # ---- 4. EDS -> SE (cube total counts and L-line window, and Cu/Zn maps)
    cube, E, ext = s.eds_cube()
    cube = np.asarray(cube)
    eg = R.Geom(tuple(ext), cube.shape[:2])
    tot = Src(cube.sum(2), eg, "EDS cube total counts", 0.449)
    win = (E >= 850) & (E < 1100)
    lwin = Src(cube[:, :, win].sum(2), eg, "EDS Cu+Zn L-line counts", 0.449)
    del cube
    cu = Src.of(s["main/eds_Cu"]); zn = Src.of(s["main/eds_Zn"])
    cuzn = Src(cu.arr / cu.arr.mean() + zn.arr / zn.arr.mean(), cu.geom, "EDS Cu+Zn maps (normalized sum)")
    # AFM height registered onto the SE grid (true topography in the reference frame)
    afm_on_se = Src(R.registered(s["main/afm_trace"], s["main/se"], "brass",
                                 transforms=_partial_transforms({"afm_trace": A_tr}, "brass"), order=1),
                    R.geom_of(s["main/se"]), "AFM height on SE grid (registered)", 0.048)
    reps = [dict(name="eds_total~se", dst=se, sf=F("raw", 0.45, 8.0), df=F("raw", 0.45, 8.0), role="primary"),
            dict(name="eds_total~bsd_height", dst=hgt_r, sf=F("raw", 0.45, 8.0), df=F("raw", 0.45, 8.0), role="check"),
            dict(name="eds_total~bsd_comp", dst=comp_r, sf=F("raw", 0.45, 8.0), df=F("raw", 0.45, 8.0), role="check"),
            dict(name="eds_total~afm_height(registered)", dst=afm_on_se, sf=F("raw", 0.45, 8.0), df=F("raw", 0.45, 8.0), role="check"),
            dict(name="eds_L-lines~se", dst=se, sf=F("raw", 0.45, 8.0), df=F("raw", 0.45, 8.0), role="check", src=lwin),
            dict(name="eds_Cu+Zn maps~se", dst=se, sf=F("raw", 0.45, 8.0), df=F("raw", 0.45, 8.0), role="check", src=cuzn),
            dict(name="eds_Cu map~se", dst=se, sf=F("raw", 0.45, 8.0), df=F("raw", 0.45, 8.0), role="info", src=cu),
            dict(name="eds_Zn map~se", dst=se, sf=F("raw", 0.45, 8.0), df=F("raw", 0.45, 8.0), role="info", src=zn)]
    cfg = dict(id="brass_eds_to_se", src=tot, src_frame="eds", dst_frame="se", pc=0.45, pf=0.15, min_overlap=0.3, exclusion=2.0,
               fine_search=0.9, reps=reps, tile=None, agree_um=1.5, min_check_ratio=1.3, consensus=True)
    o = register_pair_multi_src(cfg)
    grade(o, 0.25, 1.5, force="usable",
          why="one dominant landmark (the inclusion, a pit): its X-ray shadow and its SE/BSD/AFM appearance differ, so representations "
              "disagree by ~1 um in x (2 EDS pixels); gross offset from nominal (~4 um) is certain, sub-2-um assignment is not")
    figures_for(o, F("raw", 0.45, 8.0), F("raw", 0.15, 8.0), 0.15, markers=[("nominal = vendor", (0, 0), "w+")])
    zoom_figure("brass_eds_to_se_zoom.png", "brass EDS total counts -> SE (the one shared landmark)", tot, se,
                F("raw", 0.45, 8.0), F("raw", 0.1, 8.0), 0.05, o["_A"], crop=(520, 536, -265, -251),
                A_alt=R.identity_affine(), alt_label="nominal = vendor", contour_q=(8, 99.5))
    results["eds_to_se"] = o
    frames = {
        "se": {"channels": ["main/se"], "reference": True},
        "bsd": {"channels": ["main/bsd_*", "main/vendor_bsd_height_on_afm"], "from": results["bsd_to_se"]},
        "afm_trace": {"channels": ["main/afm_trace", "main/afm_trace_raw"], "from": results["afm_trace_to_se"]},
        "afm_retrace": {"channels": ["main/afm_retrace", "main/afm_retrace_raw"], "affine_um": A_rt,
                        "chain": [results["afm_retrace_to_afm_trace"], results["afm_trace_to_se"]], "from": results["afm_trace_to_se"],
                        "note": "trace->SE affine composed with the (very precise) retrace->trace shift; the direct retrace->SE fit "
                                "is kept as a closure check (pairs.brass.afm_retrace_to_se)"},
        "eds": {"channels": ["main/eds_*", "main/vendor_eds_*_on_se"], "from": results["eds_to_se"],
                "note": "vendor_eds_*_on_se are EDS maps resampled by nominal stage coords, so they inherit this transform"},
    }
    return results, frames, {"main": "se"}


def register_pair_multi_src(cfg):
    """register_pair where individual reps may override the source image (rep['src'])."""
    base_src = cfg["src"]
    outs = []
    for rep in cfg["reps"]:
        if rep.get("src") is not None and rep["src"] is not base_src:
            sub = dict(cfg); sub["src"] = rep["src"]; sub["reps"] = [dict(rep, role="primary")]; sub["id"] = cfg["id"] + "__" + rep["name"]
            o = register_pair(sub)
            outs.append((rep, o))
    main_cfg = dict(cfg); main_cfg["reps"] = [r for r in cfg["reps"] if r.get("src") is None or r["src"] is base_src]
    o = register_pair(main_cfg)
    # fold the other-source reps into the representation list and agreement
    prim_sel = o["_prim"].get("_tm", {}).get("sel") if "_tm" in o["_prim"] else None
    for rep, so in outs:
        item = dict(so["representations"][0]); item["role"] = rep["role"]; item["src"] = rep["src"].label
        item["comparison"] = f"own {so['model']} fit at its frame center"
        item["_shift"] = np.array([so["dx_um"], so["dy_um"]])
        sub_sel = so["_prim"].get("_tm", {}).get("sel") if "_tm" in so["_prim"] else None
        if rep["role"] != "info" and item["peak_ratio"] >= cfg.get("min_check_ratio", 1.3):
            item["delta_from_final_um"] = [round(float(v), 4) for v in item["_shift"] - o["_t_prim"]]
            item["agrees"] = True
            _classify_precision(item, sub_sel, o["model"] if sub_sel and o["model"] in sub_sel["cv_rms_um"] else "translation",
                                prim_sel, cfg)
        elif rep["role"] != "info":
            item["agrees"] = False; item["excluded"] = "peak ratio below threshold (ambiguous match)"
        o["representations"].append(item)
    if cfg.get("consensus"):
        # several references with physically different contrast: take the mean of the distinct-reference
        # estimates as the transform, and their scatter (sample std) as the systematic uncertainty
        est = {}
        for it in o["representations"]:
            if it["role"] == "info" or it["peak_ratio"] < cfg.get("min_check_ratio", 1.3) or it.get("src"):
                continue
            est.setdefault(it["dst"], np.array(it["shift_um"]))
        E = np.array(list(est.values()))
        mean = E.mean(0)
        o["consensus"] = {"references": list(est.keys()), "estimates_um": E.round(4).tolist(),
                          "mean_um": mean.round(4).tolist(), "sample_std_um": E.std(0, ddof=1).round(4).tolist()}
        o["_A"] = R.shift_affine(*mean); o["affine_um"] = np.round(o["_A"], 8).tolist()
        o["dx_um"], o["dy_um"] = round(float(mean[0]), 4), round(float(mean[1]), 4)
        o["decomposition"]["shift_at_center_um"] = [o["dx_um"], o["dy_um"]]
        o["method"] = "consensus (mean) of translation estimates against " + ", ".join(est.keys()) + "; " + o["method"]
        o["nominal_offset_um"] = round(float(np.hypot(*mean)), 4)
    t_c = np.array([o["dx_um"], o["dy_um"]])
    for it in o["representations"]:
        s_ = it.pop("_shift", None)
        if "delta_from_final_um" not in it:
            continue
        # other-source reps carry their own estimate; main-source deltas were relative to register_pair's result
        est = s_ if s_ is not None else np.array(it["delta_from_final_um"]) + o["_t_prim"]
        d = est - t_c
        it["delta_from_final_um"] = [round(float(v), 4) for v in d]
        it["agrees"] = bool(np.hypot(*d) <= cfg.get("agree_um", 0.5))
        if "own_sigma_um" in it:
            s_i = np.array(it["own_sigma_um"])
            it["consistent_within_3_own_sigma"] = bool(np.all(np.abs(d) <= 3 * np.sqrt(s_i ** 2 + 1e-6)))
    if cfg.get("consensus"):
        o["_consensus_std"] = np.array(o["consensus"]["sample_std_um"])
    _recompute_sigma(o, cfg)
    return o


def _recompute_sigma(o, cfg):
    t_c = np.array([o["dx_um"], o["dy_um"]])
    ds = [np.array(it["delta_from_final_um"]) for it in o["representations"] if it.get("agrees") and it.get("precise", True)]
    spread = np.sqrt(np.mean(np.square(ds), axis=0)) if ds else np.array([np.nan, np.nan])
    if "_consensus_std" in o:
        spread = np.maximum(np.nan_to_num(spread), o["_consensus_std"])
    floor = o["sigma_components_um"]["quarter_pixel_floor"]
    stat = np.nan_to_num(np.array(o["sigma_components_um"]["tile_statistics"], float))
    sigma = np.sqrt(stat ** 2 + np.nan_to_num(spread) ** 2 + floor ** 2)
    o["sigma_components_um"]["representation_spread"] = [round(float(v), 4) for v in np.nan_to_num(spread)]
    o["sigma_um"] = [round(float(v), 4) for v in sigma]
    o["n_agreeing_checks"] = len(ds)
    rr = (o["residual_local_shift"] or {}).get("rms_um", 0.0)
    o["pixelwise_error_budget_um"] = round(float(np.sqrt(np.sum(sigma ** 2) + rr ** 2)), 4)
    log(f"  => (multi-source) sigma=({sigma[0]:.3f},{sigma[1]:.3f}) agree={len(ds)} budget={o['pixelwise_error_budget_um']}")


def _partial_transforms(affines: dict, sample: str):
    """Minimal transforms dict for use inside this script before the json is written."""
    fr = {"_ref": {"channels": ["main/se", "fine/sem_se_7p5kV", "broad/sem_se", "60um/se"], "affine_um": R.identity_affine().tolist(), "grade": "good"}}
    pats = {"afm_trace": ["main/afm_trace"], "fine_afm_trace": ["fine/afm_topography_trace*"]}
    for k, A in affines.items():
        fr[k] = {"channels": pats[k], "affine_um": np.asarray(A).tolist(), "grade": "good"}
    return {"samples": {sample: {"frames": fr}}}


# ============================================================================ POLYMER

def run_polymer():
    s = load_sample("polymer")
    results = {}
    se7 = Src.of(s["fine/sem_se_7p5kV"]); se15 = Src.of(s["fine/sem_se_15kV"])
    comp = Src.of(s["fine/bsd_composition"])
    q = {k: s[f"fine/bsd_{k}"].data.astype(np.float64) for k in ("ne", "nw", "se", "sw")}
    gq = R.geom_of(s["fine/bsd_ne"])
    # ---- 1. BSD raster vs SE 7.5 kV raster
    cfg = dict(id="polymer_fine_bsd_to_se7p5", src=comp, src_frame="fine_bsd", dst_frame="fine_se7p5", pc=0.08, pf=0.04,
               min_overlap=0.5, exclusion=0.8, fine_search=0.3,
               reps=[dict(name="bsd_comp~se7.5", dst=se7, sf=F("raw", 0.08, 3.0), df=F("raw", 0.08, 3.0), role="primary"),
                     dict(name="bsd_comp~se7.5 (LN)", dst=se7, sf=F("raw", 0.08, 3.0, 1.5), df=F("raw", 0.08, 3.0, 1.5), role="check"),
                     dict(name="bsd_|grad|~se7.5_|grad|", dst=se7, sf=F("gmag", 0.08, 3.0), df=F("gmag", 0.08, 3.0), role="check")],
               tile=dict(p=0.04, tile_um=6.0, step_um=4.0, search_um=0.8), models=("translation", "affine"))
    o = register_pair(cfg)
    se7_dark = R.blob_centroids(se7.arr, se7.geom, dark=True)
    se7_bright = R.blob_centroids(se7.arr, se7.geom, dark=False)
    landmark_check(o, se7_dark, R.blob_centroids(comp.arr, comp.geom, dark=True), "dark round-domain centroids, bsd_comp vs se7.5")
    landmark_check(o, se7_bright, R.blob_centroids(comp.arr, comp.geom, dark=False), "bright-blob centroids (particles, shaded relief), bsd_comp vs se7.5")
    grade(o, 0.1, 0.4)
    figures_for(o, F("raw", 0.04, 3.0), F("raw", 0.04, 3.0), 0.04, crop=(-520, -510, -64, -54))
    results["fine_bsd_to_se7p5"] = o
    A_bsd = o["_A"]
    comp_r = comp.placed(A_bsd, se7.geom)
    # ---- 2. SE 15 kV -> SE 7.5 kV
    cfg = dict(id="polymer_fine_se15_to_se7p5", src=se15, src_frame="fine_se15", dst_frame="fine_se7p5", pc=0.15, pf=0.04,
               min_overlap=0.3, exclusion=1.0, fine_search=0.5,
               reps=[dict(name="se15~se7.5", dst=se7, sf=F("raw", 0.08, 3.0), df=F("raw", 0.08, 3.0), role="primary"),
                     dict(name="se15~se7.5 (LN)", dst=se7, sf=F("raw", 0.08, 3.0, 1.5), df=F("raw", 0.08, 3.0, 1.5), role="check"),
                     dict(name="se15~bsd_comp(shifted)", dst=comp_r, sf=F("raw", 0.08, 3.0), df=F("raw", 0.08, 3.0), role="check")],
               tile=dict(p=0.04, tile_um=6.0, step_um=4.0, search_um=0.8), models=("translation", "similarity", "affine"))
    o = register_pair(cfg)
    landmark_check(o, se7_dark, R.blob_centroids(se15.arr, se15.geom, dark=True), "dark round-domain centroids, se15 vs se7.5")
    grade(o, 0.1, 0.4)
    figures_for(o, F("raw", 0.04, 3.0), F("raw", 0.04, 3.0), 0.04, crop=(-525, -505, -70, -50))
    zoom_figure("polymer_fine_se15_to_se7p5_zoom.png", "polymer SE 15 kV -> SE 7.5 kV", se15, se7, F("raw", 0.15, 3.0), F("raw", 0.1, 3.0),
                0.04, o["_A"], crop=(-522, -512, -62, -52), A_alt=R.identity_affine(), alt_label="nominal")
    results["fine_se15_to_se7p5"] = o
    # ---- 3. AFM topography (trace) -> SEM: slope magnitude vs BSD slope/edge magnitude
    afm = Src.of(s["fine/afm_topography_trace_processed"])
    reps = [dict(name="afm_|grad|~bsd_|grad|", dst=comp_r, sf=F("gmag", 0.08, 3.0, 1.5), df=F("gmag", 0.08, 3.0, 1.5), role="primary"),
            dict(name="afm_|grad|~se7.5_|grad|", dst=se7, sf=F("gmag", 0.08, 3.0, 1.5), df=F("gmag", 0.08, 3.0, 1.5), role="check"),
            dict(name="afm_|grad|~bsd_|quadrant diff|", dst=Src(np.hypot((q["ne"] + q["se"]) - (q["nw"] + q["sw"]), (q["se"] + q["sw"]) - (q["ne"] + q["nw"])), gq, "BSD |quadrant difference|").placed(A_bsd, se7.geom),
                 sf=F("gmag", 0.08, 3.0, 1.5), df=F("raw", 0.08, 3.0, 1.5), role="check"),
            dict(name="afm_height~bsd_comp (LN)", dst=comp_r, sf=F("raw", 0.08, 3.0, 1.5), df=F("raw", 0.08, 3.0, 1.5), role="info")]
    cfg = dict(id="polymer_fine_afm_trace_to_se7p5", src=afm, src_frame="fine_afm_trace", dst_frame="fine_se7p5", pc=0.15, pf=0.044,
               min_overlap=0.3, exclusion=1.0, fine_search=0.6, reps=reps, agree_um=0.4,
               tile=dict(p=0.044, tile_um=5.0, step_um=3.0, search_um=1.0, min_ncc=0.15, min_ratio=1.1))
    o = register_pair(cfg)
    sc = sift_check(afm, comp_r, F("gmag", 0.08, 3.0, 1.5), F("gmag", 0.08, 3.0, 1.5), 0.044, R.shift_affine(o["dx_um"], o["dy_um"]))
    o["sift_check"] = sc; log(f"  SIFT {sc}")
    grade(o, 0.25, 1.0)
    figures_for(o, F("raw", 0.044, 3.0), F("raw", 0.044, 3.0), 0.044, markers=[("nominal", (0, 0), "w+")], dst_disp_src=comp_r)
    zoom_figure("polymer_fine_afm_trace_to_se7p5_zoom.png", "polymer AFM topography (trace) -> SEM (BSD composition, registered)", afm, comp_r,
                F("raw", 0.05, 2.0), F("raw", 0.04, 3.0), 0.04, o["_A"], crop=(-518, -506, -64, -52), A_alt=R.identity_affine(), alt_label="nominal")
    zoom_figure("polymer_fine_afm_trace_to_se7p5_zoom_bottom.png", "polymer AFM topography (trace) -> SEM, bottom rows (largest residual)", afm, comp_r,
                F("raw", 0.05, 2.0), F("raw", 0.04, 3.0), 0.04, o["_A"], crop=(-522, -510, -62, -52))
    results["fine_afm_trace_to_se7p5"] = o
    A_afm = o["_A"]
    # ---- 4. AFM retrace -> AFM trace (same scan)
    afm_r = Src.of(s["fine/afm_topography_retrace_processed"])
    cfg = dict(id="polymer_fine_afm_retrace_to_afm_trace", src=afm_r, src_frame="fine_afm_retrace", dst_frame="fine_afm_trace", pc=0.044,
               pf=0.022, min_overlap=0.5, exclusion=0.3, fine_search=0.15,
               reps=[dict(name="height~height", dst=afm, sf=F("raw", 0.05, 3.0), df=F("raw", 0.05, 3.0), role="primary"),
                     dict(name="height~height (LN)", dst=afm, sf=F("raw", 0.05, 3.0, 1.0), df=F("raw", 0.05, 3.0, 1.0), role="check")],
               tile=dict(p=0.044, tile_um=4.0, step_um=3.0, search_um=0.6), models=("translation", "affine"))
    o = register_pair(cfg)
    grade(o, 0.08, 0.3)
    figures_for(o, F("raw", 0.05, 3.0), F("raw", 0.05, 3.0), 0.044)
    results["fine_afm_retrace_to_afm_trace"] = o
    A_afm_r = R.compose_affine(A_afm, o["_A"])
    # ---- 5. FIRE (trace) -> SEM
    fst = Src.of(s["fine/fire_stiffness_trace"])
    reps = [dict(name="fire_stiffness~bsd_comp", dst=comp_r, sf=F("raw", 0.08, 3.0), df=F("raw", 0.08, 3.0), role="primary"),
            dict(name="fire_stiffness~bsd_comp (LN)", dst=comp_r, sf=F("raw", 0.08, 3.0, 1.5), df=F("raw", 0.08, 3.0, 1.5), role="check"),
            dict(name="fire_stiffness~se7.5 (LN)", dst=se7, sf=F("raw", 0.08, 3.0, 1.5), df=F("raw", 0.08, 3.0, 1.5), role="check"),
            dict(name="fire_adhesion~bsd_comp", dst=comp_r, sf=F("raw", 0.08, 3.0), df=F("raw", 0.08, 3.0), role="check", src=Src.of(s["fine/fire_adhesion_trace"])),
            dict(name="fire_topography_|grad|~bsd_|grad|", dst=comp_r, sf=F("gmag", 0.08, 3.0, 1.5), df=F("gmag", 0.08, 3.0, 1.5), role="check",
                 src=Src.of(s["fine/fire_topography_trace_processed"]))]
    cfg = dict(id="polymer_fine_fire_trace_to_se7p5", src=fst, src_frame="fine_fire_trace", dst_frame="fine_se7p5", pc=0.15, pf=0.044,
               min_overlap=0.3, exclusion=1.0, fine_search=0.6, reps=reps, agree_um=0.4,
               tile=dict(p=0.044, tile_um=5.0, step_um=3.0, search_um=1.0, min_ncc=0.15, min_ratio=1.1))
    o = register_pair_multi_src(cfg)
    landmark_check(o, se7_dark, R.blob_centroids(fst.arr, fst.geom, dark=True), "soft-domain centroids, fire_stiffness vs se7.5 dark domains")
    grade(o, 0.25, 1.0)
    figures_for(o, F("raw", 0.044, 3.0), F("raw", 0.044, 3.0), 0.044, markers=[("nominal", (0, 0), "w+")], dst_disp_src=comp_r)
    zoom_figure("polymer_fine_fire_trace_to_se7p5_zoom.png", "polymer FIRE stiffness (trace) -> SE 7.5 kV", fst, se7,
                F("raw", 0.05, 3.0), F("raw", 0.04, 3.0), 0.04, o["_A"], crop=(-518, -506, -64, -52), A_alt=R.identity_affine(), alt_label="nominal")
    results["fine_fire_trace_to_se7p5"] = o
    A_fire = o["_A"]
    # ---- 6. FIRE topography -> AFM topography directly (two separate scans), closure check
    cfg = dict(id="polymer_fine_fire_to_afm", src=Src.of(s["fine/fire_topography_trace_processed"]), src_frame="fine_fire_trace",
               dst_frame="fine_afm_trace", pc=0.088, pf=0.044, min_overlap=0.5, exclusion=0.8, fine_search=0.3,
               reps=[dict(name="fire_topo~afm_topo", dst=afm, sf=F("raw", 0.06, 3.0), df=F("raw", 0.06, 3.0), role="primary"),
                     dict(name="fire_topo~afm_topo (LN)", dst=afm, sf=F("raw", 0.06, 3.0, 1.0), df=F("raw", 0.06, 3.0, 1.0), role="check")],
               tile=dict(p=0.044, tile_um=4.0, step_um=3.0, search_um=0.8), models=("translation", "similarity", "affine"))
    o = register_pair(cfg)
    chain = R.compose_affine(R.invert_affine(A_afm), A_fire)  # FIRE nominal -> AFM nominal via SEM
    xs, ys = np.meshgrid(np.linspace(*fst.geom.extent[:2], 5), np.linspace(*fst.geom.extent[2:], 5))
    d = np.hypot(*(np.array(R.apply_affine(o["_A"], xs, ys)) - np.array(R.apply_affine(chain, xs, ys))))
    o["closure_vs_sem_chain_um"] = {"rms": round(float(np.sqrt(np.mean(d ** 2))), 4), "max": round(float(d.max()), 4)}
    log(f"  closure FIRE->AFM direct vs via SEM: {o['closure_vs_sem_chain_um']}")
    grade(o, 0.1, 0.5)
    figures_for(o, F("raw", 0.044, 3.0), F("raw", 0.044, 3.0), 0.044)
    results["fine_fire_to_afm"] = o
    # FIRE retrace -> FIRE trace
    cfg = dict(id="polymer_fine_fire_retrace_to_fire_trace", src=Src.of(s["fine/fire_stiffness_retrace"]), src_frame="fine_fire_retrace",
               dst_frame="fine_fire_trace", pc=0.044, pf=0.022, min_overlap=0.5, exclusion=0.3, fine_search=0.15,
               reps=[dict(name="stiffness~stiffness", dst=fst, sf=F("raw", 0.05, 3.0), df=F("raw", 0.05, 3.0), role="primary"),
                     dict(name="topography~topography", dst=Src.of(s["fine/fire_topography_trace_processed"]), sf=F("raw", 0.05, 3.0),
                          df=F("raw", 0.05, 3.0), role="check", src=Src.of(s["fine/fire_topography_retrace_processed"]))],
               tile=dict(p=0.044, tile_um=4.0, step_um=3.0, search_um=0.6), models=("translation", "affine"))
    o = register_pair_multi_src(cfg)
    grade(o, 0.08, 0.3)
    figures_for(o, F("raw", 0.05, 3.0), F("raw", 0.05, 3.0), 0.044)
    results["fine_fire_retrace_to_fire_trace"] = o
    A_fire_r = R.compose_affine(A_fire, o["_A"])
    # ---- 7. EDS -> SE (fine field)
    cube, E, ext = s.eds_cube()
    cube = np.asarray(cube)
    eg = R.Geom(tuple(ext), cube.shape[:2])
    tot = Src(cube.sum(2), eg, "EDS cube total counts", 0.444)
    si = Src(cube[:, :, (E >= 1640) & (E < 1840)].sum(2), eg, "EDS Si K counts", 0.444)
    ck = Src(cube[:, :, (E >= 200) & (E < 360)].sum(2), eg, "EDS C K counts", 0.444)
    del cube
    reps = [dict(name="eds_total~bsd_comp", dst=comp_r, sf=F("raw", 0.9, 8.0), df=F("raw", 0.9, 8.0), role="primary"),
            dict(name="eds_total~se7.5", dst=se7, sf=F("raw", 0.9, 8.0), df=F("raw", 0.9, 8.0), role="check"),
            dict(name="eds_SiK~bsd_comp", dst=comp_r, sf=F("raw", 0.9, 8.0), df=F("raw", 0.9, 8.0), role="check", src=si),
            dict(name="eds_CK~bsd_comp", dst=comp_r, sf=F("raw", 0.9, 8.0), df=F("raw", 0.9, 8.0), role="check", src=ck)]
    cfg = dict(id="polymer_fine_eds_to_se7p5", src=tot, src_frame="fine_eds", dst_frame="fine_se7p5", pc=0.444, pf=0.15, min_overlap=0.5,
               exclusion=2.0, fine_search=0.9, reps=reps, tile=None, agree_um=1.0, min_check_ratio=1.3)
    o = register_pair_multi_src(cfg)
    grade(o, 0.25, 1.5)
    if o["grade"] != "unreliable" and (o["peak_ratio"] < 1.5 or o["n_agreeing_checks"] < 2):
        grade(o, 0.25, 1.5, force="unreliable",
              why=f"weak, noisy EDS contrast (peak ratio {o['peak_ratio']:.2f}, {o['n_agreeing_checks']} agreeing checks): no trustworthy match")
    figures_for(o, F("raw", 0.9, 8.0), F("raw", 0.3, 8.0), 0.15, dst_disp_src=comp_r)
    results["fine_eds_to_se7p5"] = o
    # ---- broad field
    bse = Src.of(s["broad/sem_se"]); bcomp = Src.of(s["broad/bsd_composition"])
    cfg = dict(id="polymer_broad_bsd_to_se", src=bcomp, src_frame="broad_bsd", dst_frame="broad_se", pc=0.068, pf=0.034, min_overlap=0.5,
               exclusion=0.8, fine_search=0.3,
               reps=[dict(name="bsd_comp~se (LN)", dst=bse, sf=F("raw", 0.07, 3.0, 1.5), df=F("raw", 0.07, 3.0, 1.5), role="primary"),
                     dict(name="bsd_|grad|~se_|grad|", dst=bse, sf=F("gmag", 0.07, 3.0), df=F("gmag", 0.07, 3.0), role="check")],
               tile=dict(p=0.034, tile_um=6.0, step_um=4.0, search_um=0.8), models=("translation", "affine"))
    o = register_pair(cfg)
    grade(o, 0.1, 0.4)
    figures_for(o, F("raw", 0.04, 3.0), F("raw", 0.04, 3.0), 0.034, crop=(-702, -684, 44, 62))
    results["broad_bsd_to_se"] = o
    bcomp_r = bcomp.placed(o["_A"], bse.geom)
    bafm = Src.of(s["broad/afm_topography_trace"])
    reps = [dict(name="afm_|grad|~se_|grad|", dst=bse, sf=F("gmag", 0.15, 4.0, 1.5), df=F("gmag", 0.15, 4.0, 1.5), role="primary"),
            dict(name="afm_|grad|~bsd_|grad|", dst=bcomp_r, sf=F("gmag", 0.15, 4.0, 1.5), df=F("gmag", 0.15, 4.0, 1.5), role="check"),
            dict(name="fire_stiffness_|grad|~se_|grad|", dst=bse, sf=F("gmag", 0.15, 4.0, 1.5), df=F("gmag", 0.15, 4.0, 1.5), role="check",
                 src=Src.of(s["broad/fire_stiffness_trace"])),
            dict(name="afm_height~bsd_comp (boundary-dominated)", dst=bcomp_r, sf=F("raw", 0.2, None), df=F("raw", 0.2, None), role="info")]
    cfg = dict(id="polymer_broad_afm_trace_to_se", src=bafm, src_frame="broad_afm_trace", dst_frame="broad_se", pc=0.15, pf=0.044,
               min_overlap=0.3, exclusion=1.5, fine_search=0.6, reps=reps, agree_um=0.5,
               tile=dict(p=0.044, tile_um=6.0, step_um=3.0, search_um=1.2, min_ncc=0.15, min_ratio=1.1))
    o = register_pair_multi_src(cfg)
    grade(o, 0.25, 1.0)
    figures_for(o, F("raw", 0.088, 4.0), F("raw", 0.088, 4.0), 0.044, markers=[("nominal", (0, 0), "w+")])
    zoom_figure("polymer_broad_afm_trace_to_se_zoom.png", "polymer broad: AFM topography -> SE", bafm, bse, F("raw", 0.06, 4.0),
                F("raw", 0.05, 4.0), 0.044, o["_A"], crop=(-700, -686, 48, 62), A_alt=R.identity_affine(), alt_label="nominal")
    results["broad_afm_trace_to_se"] = o
    # FIRE vs AFM in the broad field: same scan?
    cfg = dict(id="polymer_broad_fire_to_afm", src=Src.of(s["broad/fire_stiffness_trace"]), src_frame="broad_afm_trace", dst_frame="broad_afm_trace",
               pc=0.088, pf=0.044, min_overlap=0.5, exclusion=0.8, fine_search=0.3,
               reps=[dict(name="fire_stiffness_|grad|~afm_|grad|", dst=bafm, sf=F("gmag", 0.1, 3.0, 1.5), df=F("gmag", 0.1, 3.0, 1.5), role="primary"),
                     dict(name="fire_adhesion_|grad|~afm_|grad|", dst=bafm, sf=F("gmag", 0.1, 3.0, 1.5), df=F("gmag", 0.1, 3.0, 1.5), role="check",
                          src=Src.of(s["broad/fire_adhesion_trace"]))],
               tile=None)
    o = register_pair_multi_src(cfg)
    grade(o, 0.1, 0.5)
    figures_for(o, F("raw", 0.088, 4.0), F("raw", 0.088, 4.0), 0.088)
    results["broad_fire_to_afm"] = o
    cfg = dict(id="polymer_broad_afm_retrace_to_afm_trace", src=Src.of(s["broad/afm_topography_retrace"]), src_frame="broad_afm_retrace",
               dst_frame="broad_afm_trace", pc=0.044, pf=0.022, min_overlap=0.5, exclusion=0.3, fine_search=0.15,
               reps=[dict(name="height~height", dst=bafm, sf=F("raw", 0.05, 3.0), df=F("raw", 0.05, 3.0), role="primary"),
                     dict(name="height~height (LN)", dst=bafm, sf=F("raw", 0.05, 3.0, 1.0), df=F("raw", 0.05, 3.0, 1.0), role="check")],
               tile=dict(p=0.044, tile_um=4.0, step_um=3.0, search_um=0.6), models=("translation", "affine"))
    o = register_pair(cfg)
    grade(o, 0.08, 0.3)
    figures_for(o, F("raw", 0.05, 3.0), F("raw", 0.05, 3.0), 0.044)
    results["broad_afm_retrace_to_afm_trace"] = o
    A_bafm = results["broad_afm_trace_to_se"]["_A"]
    frames = {
        "fine_se7p5": {"channels": ["fine/sem_se_7p5kV"], "reference": True},
        "fine_bsd": {"channels": ["fine/bsd_*"], "from": results["fine_bsd_to_se7p5"]},
        "fine_se15": {"channels": ["fine/sem_se_15kV"], "from": results["fine_se15_to_se7p5"]},
        "fine_afm_trace": {"channels": ["fine/afm_topography_trace*"], "from": results["fine_afm_trace_to_se7p5"]},
        "fine_afm_retrace": {"channels": ["fine/afm_topography_retrace*"], "affine_um": A_afm_r,
                             "chain": [results["fine_afm_retrace_to_afm_trace"], results["fine_afm_trace_to_se7p5"]], "from": results["fine_afm_trace_to_se7p5"]},
        "fine_fire_trace": {"channels": ["fine/fire_*_trace*"], "from": results["fine_fire_trace_to_se7p5"]},
        "fine_fire_retrace": {"channels": ["fine/fire_*_retrace*"], "affine_um": A_fire_r,
                              "chain": [results["fine_fire_retrace_to_fire_trace"], results["fine_fire_trace_to_se7p5"]], "from": results["fine_fire_trace_to_se7p5"]},
        "fine_eds": {"channels": ["fine/eds_*"], "from": results["fine_eds_to_se7p5"]},
        "broad_se": {"channels": ["broad/sem_se"], "reference": True},
        "broad_bsd": {"channels": ["broad/bsd_*"], "from": results["broad_bsd_to_se"]},
        "broad_afm_trace": {"channels": ["broad/afm_topography_trace", "broad/fire_*_trace"], "from": results["broad_afm_trace_to_se"],
                            "note": "FIRE stiffness/adhesion share the AFM raster in the broad field (measured FIRE->AFM offset, see pairs)"},
        "broad_afm_retrace": {"channels": ["broad/afm_topography_retrace", "broad/fire_*_retrace"],
                              "affine_um": R.compose_affine(A_bafm, results["broad_afm_retrace_to_afm_trace"]["_A"]),
                              "chain": [results["broad_afm_retrace_to_afm_trace"], results["broad_afm_trace_to_se"]], "from": results["broad_afm_trace_to_se"]},
    }
    return results, frames, {"fine": "fine_se7p5", "broad": "broad_se"}


# ============================================================================ WIRE

def run_wire():
    w = load_sample("wire")
    results = {}
    se_full = Src.of(w["60um/se"])
    se = se_full.binned(2)   # 2000 x 2000, 30 nm pixels: plenty for 60-120 nm partners
    se.label = "60um/se (2x2 binned)"
    del se_full
    nb = Src.of(w["60um/eds_Nb"]); sn = Src.of(w["60um/eds_Sn"]); cu = Src.of(w["60um/eds_Cu"])
    # ---- 1. EDS -> SE
    reps = [dict(name="eds_Nb~se", dst=se, sf=F("raw", 0.15, 8.0), df=F("raw", 0.15, 8.0), role="primary"),
            dict(name="eds_Sn~se", dst=se, sf=F("raw", 0.15, 8.0), df=F("raw", 0.15, 8.0), role="check", src=sn),
            dict(name="-eds_Cu~se", dst=se, sf=F("raw", 0.15, 8.0, neg=True), df=F("raw", 0.15, 8.0), role="check", src=cu),
            dict(name="eds_Nb~se (LN)", dst=se, sf=F("raw", 0.15, 8.0, 3.0), df=F("raw", 0.15, 8.0, 3.0), role="check")]
    cfg = dict(id="wire_60um_eds_to_se", src=nb, src_frame="60um_eds", dst_frame="60um_se", pc=0.3, pf=0.06, min_overlap=0.3,
               exclusion=1.5, fine_search=0.6, reps=reps, agree_um=0.3,
               tile=dict(p=0.06, tile_um=8.0, step_um=5.0, search_um=1.0, min_ncc=0.2, min_ratio=1.05))
    o = register_pair_multi_src(cfg)
    grade(o, 0.25, 1.0)
    figures_for(o, F("raw", 0.12, 8.0), F("raw", 0.12, 8.0), 0.06, crop=(-20, 0, -45, -25))
    zoom_figure("wire_60um_eds_to_se_zoom.png", "wire EDS Nb -> SE", nb, se, F("raw", 0.1, 8.0), F("raw", 0.06, 8.0), 0.06, o["_A"],
                crop=(-15, -3, -40, -28), A_alt=R.identity_affine(), alt_label="nominal")
    results["eds_to_se"] = o
    # ---- 2. AFM "60um" file -> SE: scale scan (the file claims 60 um; test 1/4 .. 1.15)
    afm60 = Src.of(w["60um/afm_topography_retrace"])
    scan = []
    for sc in [0.25, 0.3, 0.32, 0.333, 0.345, 0.36, 0.4, 0.5, 0.7, 0.85, 1.0, 1.15]:
        r = R.estimate_translation(afm60.arr, afm60.geom, se.arr, se.geom, max(0.06, 0.3 * min(sc, 0.5) * 2), F("gmag", 0.3, 8.0), F("gmag", 0.3, 8.0),
                                   min_overlap=0.3, src_scale=sc, exclusion_um=1.5)
        scan.append({"scale": sc, "ncc": round(r["value"], 4), "ratio": round(r["ratio"], 3), "shift_um": [round(v, 3) for v in r["shift_um"]]})
        log(f"  scale {sc:.3f}: ncc {r['value']:.3f} ratio {r['ratio']:.2f} shift {np.round(r['shift_um'], 2)}")
    best = max(scan, key=lambda d: d["ncc"])
    cx, cy = afm60.center
    sc = best["scale"]
    init = R.compose_affine(R.shift_affine(*best["shift_um"]), np.array([[sc, 0, cx * (1 - sc)], [0, sc, cy * (1 - sc)]]))
    reps = [dict(name="afm_|grad|~se_|grad|", dst=se, sf=F("gmag", 0.1, 4.0, 1.5), df=F("gmag", 0.1, 4.0, 1.5), role="primary"),
            dict(name="afm_height~se", dst=se, sf=F("raw", 0.1, 4.0), df=F("raw", 0.1, 4.0), role="check"),
            dict(name="afm_height~eds_Nb(registered)", dst=nb.placed(o["_A"], nb.geom),
                 sf=F("raw", 0.1, 4.0), df=F("raw", 0.1, 4.0), role="check")]
    cfg = dict(id="wire_afm60file_to_se", src=afm60, src_frame="60um_afm", dst_frame="60um_se", pc=0.12, pf=0.04, min_overlap=0.3,
               exclusion=1.0, fine_search=0.5, search=1.5, init=init, reps=reps, agree_um=0.3,
               tile=dict(p=0.04, tile_um=4.0, step_um=2.5, search_um=0.8, min_ncc=0.15, min_ratio=1.05),
               models=("similarity", "affine"))
    o = register_pair(cfg)
    o["scale_scan"] = scan
    o["scale_scan_best"] = best
    # uniqueness of the match is judged on the full-range search at the best scale (the refinement window has no 2nd peak)
    o["peak_ratio"] = best["ratio"]; o["peak_ratio_source"] = "full-range search at the best scale of the scale scan"
    grade(o, 0.25, 1.0, note_good="File metadata claims a 60 um scan; it only matches the SE at ~1/3 scale (see scale_scan).")
    figures_for(o, F("raw", 0.08, 4.0), F("raw", 0.08, 4.0), 0.04, crop=None)
    _scale_scan_figure(scan, "wire_afm60file_scale_scan.png")
    results["afm60file_to_se"] = o
    A60 = o["_A"]
    # ---- 3. AFM "20um" file -> AFM "60um" file (expect the same scan, scale 3), and -> SE directly
    afm20 = Src.of(w["20um/afm_topography_retrace"])
    c20 = afm20.center
    r3 = R.estimate_translation(afm20.arr, afm20.geom, afm60.arr, afm60.geom, 0.12, F("raw", 0.1, 5.0), F("raw", 0.1, 5.0), min_overlap=0.3, src_scale=3.0)
    init3 = r3["affine"]
    cfg = dict(id="wire_afm20file_to_afm60file", src=afm20, src_frame="20um_afm", dst_frame="60um_afm", pc=0.12, pf=0.04, min_overlap=0.3,
               exclusion=1.0, fine_search=0.5, search=1.5, init=init3,
               reps=[dict(name="height~height", dst=afm60, sf=F("raw", 0.1, 5.0), df=F("raw", 0.1, 5.0), role="primary"),
                     dict(name="height~height (LN)", dst=afm60, sf=F("raw", 0.1, 5.0, 2.0), df=F("raw", 0.1, 5.0, 2.0), role="check")],
               tile=dict(p=0.12, tile_um=12.0, step_um=7.5, search_um=1.5, min_ncc=0.2), models=("similarity", "affine"))
    o = register_pair(cfg)
    o["peak_ratio"] = round(r3["ratio"], 3); o["peak_ratio_source"] = "full-range search with the 20 um file scaled x3"
    o["raw_pixel_correlation_same_grid"] = round(float(np.corrcoef(afm20.arr.ravel(), afm60.arr.ravel())[0, 1]), 4)
    grade(o, 0.25, 1.0)
    figures_for(o, F("raw", 0.1, 5.0), F("raw", 0.1, 5.0), 0.1)
    results["afm20file_to_afm60file"] = o
    A20_via60 = R.compose_affine(A60, o["_A"])
    # direct AFM20 -> SE at nominal scale (independent route)
    cfg = dict(id="wire_afm20file_to_se", src=afm20, src_frame="20um_afm", dst_frame="60um_se", pc=0.12, pf=0.04, min_overlap=0.3,
               exclusion=1.0, fine_search=0.5,
               reps=[dict(name="afm_|grad|~se_|grad|", dst=se, sf=F("gmag", 0.1, 4.0, 1.5), df=F("gmag", 0.1, 4.0, 1.5), role="primary"),
                     dict(name="afm_height~se", dst=se, sf=F("raw", 0.1, 4.0), df=F("raw", 0.1, 4.0), role="check")],
               tile=dict(p=0.04, tile_um=4.0, step_um=2.5, search_um=0.8, min_ncc=0.15, min_ratio=1.05))
    o = register_pair(cfg)
    xs, ys = np.meshgrid(np.linspace(*afm20.geom.extent[:2], 5), np.linspace(*afm20.geom.extent[2:], 5))
    d = np.hypot(*(np.array(R.apply_affine(o["_A"], xs, ys)) - np.array(R.apply_affine(A20_via60, xs, ys))))
    o["closure_vs_afm60_chain_um"] = {"rms": round(float(np.sqrt(np.mean(d ** 2))), 4), "max": round(float(d.max()), 4)}
    log(f"  closure AFM20->SE direct vs via AFM60: {o['closure_vs_afm60_chain_um']}")
    grade(o, 0.25, 1.0)
    figures_for(o, F("raw", 0.08, 4.0), F("raw", 0.08, 4.0), 0.04)
    zoom_figure("wire_afm20file_to_se_zoom.png", "wire AFM topography ('20um' file) -> SE", afm20, se, F("raw", 0.05, 4.0), F("raw", 0.05, 4.0),
                0.04, o["_A"], crop=(-12, 0, -44, -32))
    results["afm20file_to_se"] = o
    # ---- 4. speculative: where could the 60 um field sit in the separate 700 um overview?
    results["speculative_700um"] = speculative_700(w, nb)
    frames = {
        "60um_se": {"channels": ["60um/se"], "reference": True},
        "60um_eds": {"channels": ["60um/eds_*"], "from": results["eds_to_se"]},
        "60um_afm": {"channels": ["60um/afm_topography_retrace"], "from": results["afm60file_to_se"],
                     "note": "the file's nominal 60 um extent is wrong: the scan is ~20 um; the affine contains the ~1/3 scale"},
        "20um_afm": {"channels": ["20um/afm_*"], "from": results["afm20file_to_se"]},
    }
    return results, frames, {"60um": "60um_se"}


def _scale_scan_figure(scan, fname):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([d["scale"] for d in scan], [d["ncc"] for d in scan], "o-")
    ax.set_xlabel("assumed AFM scale factor (1 = 60 um as in file metadata, 1/3 = 20 um)")
    ax.set_ylabel("best NCC over all shifts (|grad| AFM vs SE)")
    ax.axvline(1 / 3, color="r", ls="--", lw=0.8); ax.axvline(1.0, color="k", ls=":", lw=0.8)
    ax.set_title("wire: which scan size fits the SE image?", fontsize=10)
    plt.tight_layout(); fig.savefig(OUT / fname, dpi=90); plt.close(fig)


def speculative_700(w, nb60):
    """Template-match the 60 um Nb map (downsampled to 0.7 um) inside the 700 um Nb map."""
    big = Src.of(w["700um/eds_Nb"])
    p = abs(big.geom.pixel_size[0])
    tmp = R.prepare(nb60.arr, nb60.geom, p)
    ftmp, mt = R.feature(tmp.img, tmp.mask, "raw", p, sigma_um=p, hp_um=15.0)
    pb = R.prepare(big.arr, big.geom, p)
    fb, mb = R.feature(pb.img, pb.mask, "raw", p, sigma_um=p, hp_um=15.0)
    ncc, off = R.masked_ncc(fb, ftmp, mb, mt, min_overlap=0.95)
    pk = R.peak_stats(ncc, 10.0 / p)
    r, c = pk["rc"]
    x = pb.grid.x0 + (c - off[1]) * p; y = pb.grid.y0 + (r - off[0]) * p
    out = {"label": "SPECULATIVE - separate experiment, no shared coordinates",
           "best_match_top_left_um_in_700um_frame": [round(float(x), 2), round(float(y), 2)],
           "ncc": round(pk["value"], 3), "peak_ratio": round(pk["ratio"], 3),
           "verdict": "plausible" if pk["ratio"] > 1.3 and pk["value"] > 0.4 else "not established (filament-bundle pattern is quasi-periodic; peak not unique)"}
    log(f"  700um speculative: {out}")
    return out


# ============================================================================ assemble & write

def build_frames(frames, refs):
    outf = {}
    for name, fr in frames.items():
        d = {"channels": fr["channels"]}
        if fr.get("reference"):
            d.update({"reference": True, "affine_um": R.identity_affine().tolist(), "dx_um": 0.0, "dy_um": 0.0, "grade": "good",
                      "justification": "reference frame (nominal stage coordinates of this raster define the field's world frame)"})
        else:
            src = fr["from"]
            A = fr.get("affine_um", src["_A"])
            A = np.asarray(A, float)
            c = src["center_um"]
            t = shift_at(A, c)
            d.update({"affine_um": np.round(A, 8).tolist(), "center_um": c, "dx_um": round(t[0], 4), "dy_um": round(t[1], 4),
                      "model": src["model"], "sigma_um": src["sigma_um"], "pixelwise_error_budget_um": src["pixelwise_error_budget_um"],
                      "residual_local_shift": src["residual_local_shift"], "grade": src["grade"], "justification": src["justification"],
                      "measured_by": [src["id"]]})
            if fr.get("chain"):
                objs = fr["chain"]
                rank = {"good": 2, "usable": 1, "unreliable": 0}
                d["measured_by"] = [o["id"] for o in objs]
                d["model"] = "+".join(o["model"] for o in objs)
                d["sigma_um"] = [round(float(np.sqrt(sum(o["sigma_um"][i] ** 2 for o in objs))), 4) for i in (0, 1)]
                d["pixelwise_error_budget_um"] = round(float(np.sqrt(sum(o["pixelwise_error_budget_um"] ** 2 for o in objs))), 4)
                worst = min(objs, key=lambda o: rank[o["grade"]])
                d["grade"] = worst["grade"]
                d["justification"] = "chained: " + " | ".join(f"{o['id']}: {o['grade']}" for o in objs) + f" -> {worst['justification']}"
            lf = src.get("local_field")
            if lf and lf["recommended"]:
                d["local_field"] = {k: lf[k] for k in ("centers_um", "vectors_um", "bandwidth_um", "residual_rms_um", "loo_rms_um")}
                d["local_field"]["use"] = "registered(..., local=True)"
                if not fr.get("chain"):
                    d["pixelwise_error_budget_with_local_um"] = src.get("pixelwise_error_budget_with_local_um")
            if fr.get("note"):
                d["note"] = fr["note"]
            if src["grade"] == "unreliable":
                d["affine_um"] = None
                d["unreliable_estimate_affine_um"] = np.round(A, 8).tolist()
        outf[name] = d
    return outf


def summary_rows(sample, results):
    rows = []
    for k, o in results.items():
        if not isinstance(o, dict) or "dx_um" not in o:
            continue
        resid = o.get("residual_local_shift") or {}
        dec = o.get("decomposition", {})
        rows.append(f"| {sample} | {o['src']} -> {o['dst']} | {o['model']} | {o['dx_um']:+.3f} | {o['dy_um']:+.3f} | "
                    f"{o['sigma_um'][0]:.3f} / {o['sigma_um'][1]:.3f} | "
                    f"{resid.get('rms_um', float('nan')):.3f} / {resid.get('p90_um', float('nan')):.3f} | "
                    f"{o['pixelwise_error_budget_um']:.3f} | {o['peak_ratio']:.2f} | {o['n_agreeing_checks']} | "
                    f"{dec.get('rotation_deg', 0):+.2f} / {dec.get('scale_x', 1):.4f} / {dec.get('scale_y', 1):.4f} / {dec.get('shear', 0):+.4f} | {o['grade']} |")
    return rows


def main(which):
    path = OUT / "transforms.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    doc = {
        "description": "Measured registration transforms (fimi.registration). Each frame's affine_um maps the frame's NOMINAL stage "
                       "coordinates (um) to its measured position in the nominal coordinates of the field's reference raster: "
                       "[x', y'] = A[:, :2] @ [x, y] + A[:, 2]. For translation models dx_um/dy_um equal fimi.io.resample's shift_um "
                       "(src -> reference). Use fimi.registration.registered(src, dst, sample).",
        "sigma_um": "1-sigma uncertainty of the global transform at the frame center (x, y): tile statistics (+) spread of independent "
                    "representations (+) quarter-pixel floor, combined in quadrature",
        "residual_local_shift": "local shifts of independently registered tiles after the global model (distortion the model does not remove)",
        "pixelwise_error_budget_um": "sqrt(sigma_x^2 + sigma_y^2 + residual_rms^2): radial 1-sigma error to budget for pixelwise comparisons",
        "generated_by": "scripts/run_registration.py",
        "samples": old.get("samples", {}), "pairs": old.get("pairs", {}),
    }
    runners = {"brass": run_brass, "polymer": run_polymer, "wire": run_wire}
    md_rows = {}
    for name in which:
        results, frames, refs = runners[name]()
        doc["samples"][name] = {"references": refs, "frames": build_frames(frames, refs)}
        doc["pairs"][name] = {k: clean(v) for k, v in results.items()}
        md_rows[name] = summary_rows(name, results)
        path.write_text(json.dumps(doc, indent=1, default=_np_default))
        log(f"wrote {path}")
    # summary table for the findings doc (all samples in the json)
    lines = ["| sample | pair (src -> dst) | model | dx um | dy um | sigma x / y um | local rms / p90 um | budget um | peak ratio | checks agree | rot deg / sx / sy / shear | grade |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("brass", "polymer", "wire"):
        if name in doc["pairs"]:
            lines += summary_rows(name, doc["pairs"][name])
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    log("wrote summary.md")


def _np_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    which = sys.argv[1:] or ["brass", "polymer", "wire"]
    main(which)
