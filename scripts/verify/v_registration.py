"""Independent re-estimate of the headline registrations (claim A2) with an own tile-wise NCC
(cv2.matchTemplate) and an own affine fit; compares with outputs/registration/transforms.json.
Writes outputs/verify/registration.json.    .venv/bin/python -I scripts/verify/v_registration.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
import vlib as V  # noqa: E402

T = json.loads((V.ROOT / "outputs" / "registration" / "transforms.json").read_text())


def frame_affine(sample, frame):
    return np.asarray(T["samples"][sample]["frames"][frame]["affine_um"], float)


def apply(A, x, y):
    return A[0, 0] * x + A[0, 1] * y + A[0, 2], A[1, 0] * x + A[1, 1] * y + A[1, 2]


def norm(a):
    a = np.nan_to_num(a.astype(float), nan=np.nanmedian(a))
    return ((a - a.mean()) / (a.std() + 1e-12)).astype(np.float32)


def resample_to(src_img, src_px, dst_px):
    """Zoom an image from pixel size src_px to dst_px (isotropic)."""
    return ndi.zoom(src_img, src_px / dst_px, order=1)


def match(template, image):
    """Normalized cross-correlation; returns (best (x, y) top-left px, peak, peak ratio vs runner-up >= 8 px away)."""
    r = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(r)
    r2 = r.copy()
    y0, x0 = loc[1], loc[0]
    r2[max(0, y0 - 8):y0 + 9, max(0, x0 - 8):x0 + 9] = -1
    # sub-pixel by parabola
    def sub(a, i, n):
        if 0 < i < n - 1:
            d = a[i - 1] - 2 * a[i] + a[i + 1]
            return i + 0.5 * (a[i - 1] - a[i + 1]) / d if d != 0 else i
        return i
    xs = sub(r[y0, :], x0, r.shape[1])
    ys = sub(r[:, x0], y0, r.shape[0])
    return (xs, ys), float(mx), float(mx / max(r2.max(), 1e-6))


def fit_affine(src_xy, dst_xy):
    A = np.c_[src_xy, np.ones(len(src_xy))]
    cx, *_ = np.linalg.lstsq(A, dst_xy[:, 0], rcond=None)
    cy, *_ = np.linalg.lstsq(A, dst_xy[:, 1], rcond=None)
    M = np.vstack([cx, cy])
    res = dst_xy - (A @ M.T)
    return M, res


def tile_register(src_img, src_ch, dst_img, dst_ch, A_guess, tile_um, search_um, src_mask=None, min_ncc=0.2):
    """Tiles of the source (in its own pixel grid, resampled to dst pixel size) matched in dst around the
    position predicted by A_guess (src nominal -> dst nominal um). Returns arrays of (src world center, dst world center, ncc)."""
    sp = abs(src_ch.pixel_size[0])
    dp = abs(dst_ch.pixel_size[0])
    ny, nx = src_img.shape
    tpx = int(round(tile_um / sp))
    out = []
    for r0 in range(0, ny - tpx + 1, max(1, tpx // 2)):
        for c0 in range(0, nx - tpx + 1, max(1, tpx // 2)):
            if src_mask is not None and src_mask[r0:r0 + tpx, c0:c0 + tpx].mean() < 0.9:
                continue
            tile = src_img[r0:r0 + tpx, c0:c0 + tpx]
            tz = norm(resample_to(tile, sp, dp))
            cx_s, cy_s = src_ch.pixel_to_world(c0 + (tpx - 1) / 2, r0 + (tpx - 1) / 2)
            gx, gy = apply(A_guess, cx_s, cy_s)
            gc, gr = dst_ch.world_to_pixel(gx, gy)
            half = tz.shape[0] / 2 + search_um / dp
            rr0, rr1 = int(gr - half), int(gr + half)
            cc0, cc1 = int(gc - half), int(gc + half)
            if rr0 < 0 or cc0 < 0 or rr1 > dst_img.shape[0] or cc1 > dst_img.shape[1]:
                continue
            win = norm(dst_img[rr0:rr1, cc0:cc1])
            (xs, ys), pk, ratio = match(tz, win)
            if pk < min_ncc:
                continue
            mc = cc0 + xs + (tz.shape[1] - 1) / 2
            mr = rr0 + ys + (tz.shape[0] - 1) / 2
            wx, wy = dst_ch.pixel_to_world(mc, mr)
            out.append((cx_s, cy_s, float(wx), float(wy), pk, ratio))
    return np.array(out)


def summarize(name, arr, A_claim, src_center):
    src_xy, dst_xy = arr[:, :2], arr[:, 2:4]
    keep = np.ones(len(arr), bool)
    for _ in range(3):                                  # robust: drop > 3 MAD
        M, res = fit_affine(src_xy[keep], dst_xy[keep])
        rall = dst_xy - (np.c_[src_xy, np.ones(len(src_xy))] @ M.T)
        mag = np.hypot(*rall.T)
        med = np.median(mag[keep])
        mad = 1.4826 * np.median(np.abs(mag[keep] - med))
        keep = mag < med + 3 * max(mad, 1e-3)
    M, res = fit_affine(src_xy[keep], dst_xy[keep])
    cxs, cys = src_center
    own = apply(M, cxs, cys)
    cl = apply(A_claim, cxs, cys)
    # leave-one-out style scatter of the center prediction: bootstrap over tiles
    rng = np.random.default_rng(0)
    bs = []
    idx = np.flatnonzero(keep)
    for _ in range(300):
        b = rng.choice(idx, idx.size)
        Mb, _ = fit_affine(src_xy[b], dst_xy[b])
        bs.append(apply(Mb, cxs, cys))
    bs = np.array(bs)
    out = {"n_tiles": int(len(arr)), "n_kept": int(keep.sum()),
           "own_affine": M.tolist(), "claimed_affine": A_claim.tolist(),
           "own_shift_at_center_um": [own[0] - cxs, own[1] - cys],
           "claimed_shift_at_center_um": [cl[0] - cxs, cl[1] - cys],
           "own_minus_claimed_at_center_um": [own[0] - cl[0], own[1] - cl[1]],
           "bootstrap_sigma_center_um": bs.std(0).tolist(),
           "tile_residual_rms_um": float(np.sqrt(np.mean(np.sum(res ** 2, 1)))),
           "median_ncc": float(np.median(arr[keep, 4])), "median_peak_ratio": float(np.median(arr[keep, 5])),
           "claimed_tiles_vs_own_fit_rms_um": float(np.sqrt(np.mean(np.sum(
               (dst_xy[keep] - np.c_[apply(A_claim, *src_xy[keep].T)]) ** 2, 1))))}
    print(name, json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, (list, np.ndarray)) else round(v, 4) if isinstance(v, float) else v)
                            for k, v in out.items() if k not in ("own_affine", "claimed_affine")}), flush=True)
    return out


res = {}
# ------------------------------------------------------------------ brass AFM trace -> SE
B = V.S("brass")
afm = V.level_afm(B["main/afm_trace_raw"].data.astype(float))
curv = -ndi.gaussian_laplace(afm, 1.5)                 # valleys (scratches, pit) positive
se = B["main/se"].data.astype(float)
se_hp = se - ndi.gaussian_filter(se, 20)
A_b = frame_affine("brass", "afm_trace")
mask = np.ones_like(afm, bool)
mask[:40] = False
best = None
for sgn in (+1, -1):
    arr = tile_register(curv, B["main/afm_trace_raw"], sgn * ndi.gaussian_filter(se_hp, 1.0), B["main/se"], A_b,
                        tile_um=6.0, search_um=1.5, src_mask=mask)
    if len(arr) and (best is None or np.median(arr[:, 4]) > np.median(best[1][:, 4])):
        best = (sgn, arr)
res["brass_afm_to_se"] = summarize("brass AFM->SE", best[1], A_b, (517.0064, -244.7595))
res["brass_afm_to_se"]["se_sign"] = best[0]
# vendor landmark: AFM px (col 280, row 70) -> SE px (col 360, row 270)
Mo = np.asarray(res["brass_afm_to_se"]["own_affine"])
ax, ay = B["main/afm_trace_raw"].pixel_to_world(280, 70)
sx, sy = B["main/se"].pixel_to_world(360, 270)
own = apply(Mo, ax, ay)
cl = apply(A_b, ax, ay)
res["vendor_landmark"] = {"vendor_shift_um": [sx - ax, sy - ay], "own_shift_um": [own[0] - ax, own[1] - ay],
                          "claimed_shift_um": [cl[0] - ax, cl[1] - ay],
                          "vendor_minus_own_um": [sx - own[0], sy - own[1]],
                          "vendor_minus_own_norm_um": float(np.hypot(sx - own[0], sy - own[1]))}
print("vendor landmark", res["vendor_landmark"], flush=True)
# nominal offset magnitude
res["brass_afm_offset_from_nominal_um"] = float(np.hypot(*res["brass_afm_to_se"]["own_shift_at_center_um"]))

# ------------------------------------------------------------------ polymer fine SE 15 kV -> 7.5 kV
P = V.S("polymer")
s15 = P["fine/sem_se_15kV"].data.astype(float)
s75 = P["fine/sem_se_7p5kV"].data.astype(float)
f = lambda a: ndi.gaussian_filter(a - ndi.gaussian_filter(a, 25), 1.5)
A_p = frame_affine("polymer", "fine_se15")
# global search first (no prior): center 20 um crop of 15 kV anywhere in 7.5 kV
c15 = norm(f(s15)[250:750, 250:750])
(xs, ys), pk_, ratio = match(c15, norm(f(s75)))
gx, gy = P["fine/sem_se_7p5kV"].pixel_to_world(xs + 249.5, ys + 249.5)
cx, cy = P["fine/sem_se_15kV"].pixel_to_world(499.5, 499.5)
res["polymer_se15_global_translation"] = {"shift_um": [float(gx - cx), float(gy - cy)], "ncc": pk_, "peak_ratio": ratio,
                                          "offset_norm_um": float(np.hypot(gx - cx, gy - cy))}
print("se15 global", res["polymer_se15_global_translation"], flush=True)
A0 = np.array([[1, 0, gx - cx], [0, 1, gy - cy]], float)
arr = tile_register(f(s15), P["fine/sem_se_15kV"], f(s75), P["fine/sem_se_7p5kV"], A0, tile_um=6.0, search_um=1.0)
r = summarize("polymer SE15->SE7.5", arr, A_p, (cx, cy))
Mo = np.asarray(r["own_affine"])
r["own_rotation_deg"] = float(np.degrees(np.arctan2(Mo[1, 0] - Mo[0, 1], Mo[0, 0] + Mo[1, 1])))
r["own_offset_norm_um"] = float(np.hypot(*r["own_shift_at_center_um"]))
res["polymer_se15_to_se75"] = r
print(" rotation", r["own_rotation_deg"], flush=True)

# ------------------------------------------------------------------ polymer fine FIRE stiffness -> BSD composition (in SE 7.5 frame)
stf = np.log10(np.clip(P["fine/fire_stiffness_trace"].data.astype(float), 1, None))
comp = P["fine/bsd_composition"].data.astype(float)
comp_on_se = V.registered(P["fine/bsd_composition"], P["fine/sem_se_7p5kV"], P, data=comp)
A_f = frame_affine("polymer", "fine_fire_trace")
cfx, cfy = P["fine/fire_stiffness_trace"].pixel_to_world(249.5, 249.5)
arr = tile_register(ndi.gaussian_filter(stf, 1), P["fine/fire_stiffness_trace"],
                    ndi.gaussian_filter(np.nan_to_num(comp_on_se, nan=np.nanmedian(comp_on_se)), 1.5), P["fine/sem_se_7p5kV"],
                    A_f, tile_um=6.0, search_um=1.0, min_ncc=0.3)
res["polymer_fire_to_se"] = summarize("polymer FIRE->SE7.5 (via BSD comp)", arr, A_f, (cfx, cfy))

# ------------------------------------------------------------------ wire: "60um" AFM file scale scan against SE
W = V.S("wire")
a60 = W["60um/afm_topography_retrace"].data.astype(float)
a60 = a60 - V.plane_fit(a60)
gm = np.hypot(*np.gradient(ndi.gaussian_filter(a60, 1.5)))
sew = W["60um/se"].data.astype(float)
sew = sew[: sew.shape[0] // 4 * 4, : sew.shape[1] // 4 * 4].reshape(1000, 4, 1000, 4).mean((1, 3))   # 60 nm px
sg = np.hypot(*np.gradient(ndi.gaussian_filter(sew, 2)))
scan = {}
for s in (0.25, 0.30, 0.32, 0.333, 0.345, 0.36, 0.40, 0.5, 1.0):
    # stored extent 60 um / 500 px = 0.12 um px; true px = 0.12 * s; SE binned px = 0.06 um
    tpl = norm(ndi.zoom(gm, 0.12 * s / 0.06, order=1))
    if tpl.shape[0] >= sg.shape[0]:
        scan[str(s)] = None
        continue
    (xs, ys), pk_, ratio = match(tpl, norm(sg))
    scan[str(s)] = {"ncc": pk_, "peak_ratio": ratio,
                    "center_um": [float(-34.76 + (xs + (tpl.shape[1] - 1) / 2) * 0.06), float(-66.81 + (ys + (tpl.shape[0] - 1) / 2) * 0.06)]}
res["wire_60um_afm_scale_scan"] = scan
print("wire scale scan", {k: (round(v["ncc"], 3) if v else None) for k, v in scan.items()}, scan.get("0.333"), flush=True)
w20 = W["20um/afm_topography_retrace"].data.astype(float)
res["wire_20um_vs_60um_pixel_corr"] = V.corr(w20 - V.plane_fit(w20), a60)
c20 = W["20um/afm_topography_retrace"].pixel_to_world(249.5, 249.5)
res["wire_20um_nominal_center"] = [float(c20[0]), float(c20[1])]
if scan.get("0.333"):
    res["wire_20um_true_center_minus_nominal_um"] = float(np.hypot(scan["0.333"]["center_um"][0] - c20[0],
                                                                   scan["0.333"]["center_um"][1] - c20[1]))
print("wire 20um nominal center", res["wire_20um_nominal_center"], "offset", res.get("wire_20um_true_center_minus_nominal_um"))
V.save_json(res, V.OUT / "registration.json")
