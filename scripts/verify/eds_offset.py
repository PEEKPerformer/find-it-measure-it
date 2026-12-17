"""Brass EDS -> SE offset, measured independently three ways (no fimi.registration, no fimi.eds):
 (a) inclusion centroid in SE vs inclusion centroid in EDS total counts (landmark-free of the vendor's pick);
 (b) NCC grid search of EDS total counts against SE / BSD composition averaged over the EDS pixel footprint;
 (c) NCC of the EDS Zn K fraction (alpha/beta map, inclusion masked) against the BSD composition image --
     a phase-boundary match that does not use the pit at all.
Run: .venv/bin/python -I scripts/verify/eds_offset.py -> outputs/verify/eds/offset.json, offset.png"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eds_common import fit_sum, pixel_amplitudes  # noqa: E402
from fimi.io import load_sample  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "outputs" / "verify" / "eds"
R = {}
s = load_sample("brass")
cube, e, ext = s.eds_cube(); cube = np.asarray(cube, np.float32)
ny, nx, _ = cube.shape
tot = cube.sum(2)
sp = cube.sum((0, 1)).astype(float)
x0, x1, y0, y1 = ext
pxe, pye = (x1 - x0) / (nx - 1), (y1 - y0) / (ny - 1)
XE, YE = np.meshgrid(x0 + np.arange(nx) * pxe, y0 + np.arange(ny) * pye)

se = s["main/se"]; S = se.data.astype(float)
bc = s["main/bsd_comp"].data.astype(float); bc = np.where(np.isfinite(bc), bc, np.nanmedian(bc))
sx0, sx1, sy0, sy1 = se.extent
psx, psy = se.pixel_size
R["se_pixel_um"] = [psx, psy]

# ---------------- (a) inclusion centroid in SE
Ss = ndi.gaussian_filter(S, 6)
lm = (526.9, -258.9)
lc, lr = se.world_to_pixel(*lm)
med, mad = np.median(Ss), np.median(np.abs(Ss - np.median(Ss)))
res_a = {}
for k in (3, 4, 5, 6):
    lab, _ = ndi.label(Ss < med - k * 1.4826 * mad)
    # component with most pixels within 3 um of the landmark
    yy, xx = np.ogrid[:S.shape[0], :S.shape[1]]
    near = (yy - lr) ** 2 + (xx - lc) ** 2 < (3 / psx) ** 2
    ids = lab[near & (lab > 0)]
    if ids.size == 0:
        continue
    m = lab == np.bincount(ids).argmax()
    r_, c_ = np.argwhere(m).mean(0)
    cxw, cyw = se.pixel_to_world(c_, r_)
    res_a[f"k{k}"] = {"area_um2": float(m.sum() * psx * psy), "centroid_se_stage": [float(cxw), float(cyw)]}
R["se_inclusion"] = res_a
# EDS inclusion (same rule as eds_brass.py)
tsm = ndi.gaussian_filter(tot, 0.7)
ci, ri = np.argmin(abs(XE[0] - 524.0)), np.argmin(abs(YE[:, 0] + 262.0))
best = None
for thr in np.arange(0.80, 0.96, 0.005):
    lab, _ = ndi.label(tsm < thr * np.median(tsm))
    lid = lab[ri, ci]
    if lid == 0:
        continue
    n = int((lab == lid).sum())
    if best is None or abs(n - 89) < abs(best[1] - 89):
        best = (thr, n, lab == lid)
inc_e = best[2]
er, ec = np.argwhere(inc_e).mean(0)
ecx, ecy = x0 + ec * pxe, y0 + er * pye
R["eds_inclusion_centroid"] = [float(ecx), float(ecy)]
R["offset_centroids_by_threshold"] = {k: [v["centroid_se_stage"][0] - ecx, v["centroid_se_stage"][1] - ecy]
                                      for k, v in res_a.items()}
R["vendor_landmark_minus_se_centroid_k4"] = [lm[0] - res_a["k4"]["centroid_se_stage"][0], lm[1] - res_a["k4"]["centroid_se_stage"][1]] if "k4" in res_a else None

# ---------------- (b), (c) NCC grid search of EDS maps against SEM images averaged over the EDS footprint
def footprint_avg(img):
    # box average over one EDS pixel (0.449 um), then sample at shifted EDS pixel centers
    k = int(round(pxe / psx))
    return ndi.uniform_filter(img, k)

Sb = footprint_avg(S); Bb = footprint_avg(bc)

def sample(img, dx, dy):
    c, r = se.world_to_pixel(XE + dx, YE + dy)
    inside = (c >= 0) & (c <= S.shape[1] - 1) & (r >= 0) & (r <= S.shape[0] - 1)
    v = ndi.map_coordinates(img, [r, c], order=1, mode="nearest")
    return np.where(inside, v, np.nan)

def ncc_grid(eds_map, img, mask=None, rng_x=(-1, 8), rng_y=(-3, 7), step=0.1):
    dxs = np.arange(rng_x[0], rng_x[1] + 1e-9, step); dys = np.arange(rng_y[0], rng_y[1] + 1e-9, step)
    Z = np.full((dys.size, dxs.size), np.nan)
    for i, dy in enumerate(dys):
        for j, dx in enumerate(dxs):
            v = sample(img, dx, dy)
            ok = np.isfinite(v) & (mask if mask is not None else True)
            if ok.sum() < 0.3 * nx * ny * 0.4:
                continue
            Z[i, j] = np.corrcoef(eds_map[ok], v[ok])[0, 1]
    i, j = np.unravel_index(np.nanargmax(Z), Z.shape)
    # second peak > 1 um away
    D = np.hypot(*np.meshgrid(dxs - dxs[j], dys - dys[i]))
    Z2 = np.where(D > 1.0, Z, np.nan)
    i2, j2 = np.unravel_index(np.nanargmax(Z2), Z2.shape)
    # half-max-ish width of the peak: region where Z > peak - 0.05*(peak - median)
    return {"best": [float(dxs[j]), float(dys[i])], "ncc": float(Z[i, j]), "second": [float(dxs[j2]), float(dys[i2])],
            "ncc_second": float(Z2[i2, j2]), "peak_ratio": float(Z[i, j] / Z2[i2, j2]) if Z2[i2, j2] > 0 else None}, (dxs, dys, Z)

R["ncc_total_vs_se"], g1 = ncc_grid(tot, Sb)
R["ncc_total_vs_bsdcomp"], g2 = ncc_grid(tot, Bb)

# Zn K fraction (alpha/beta) vs BSD composition, inclusion + 2 um margin + low-yield pixels masked
Kfam = {"CuK": [(8041, 1.0), (8905, 0.1355)], "ZnK": [(8631, 1.0), (9572, 0.1274)], "NiK": [(7478, 1), (8265, 0.13)]}
fk = fit_sum(e, sp, 7300, 10200, Kfam, npoly=2)
A, *_ = pixel_amplitudes(cube, fk)
fr = A["ZnK"] / (A["CuK"] + A["ZnK"])
frs = ndi.gaussian_filter(fr, 0.6)
keep = (ndi.distance_transform_edt(~inc_e) * pxe > 2.0) & (tot > 0.95 * np.median(tot))
R["ncc_znfrac_vs_bsdcomp_incl_masked"], g3 = ncc_grid(frs, Bb, mask=keep)
R["ncc_znfrac_vs_se_incl_masked"], g4 = ncc_grid(frs, Sb, mask=keep)
R["published"] = {"registration_md": [3.984, 2.225], "registration_sigma": [0.56, 0.148],
                  "eds_md_add": [2.9, 3.1], "eds_md_inclusion_centroid": [524.06, -261.99]}
json.dump(R, open(OUT / "offset.json", "w"), indent=1)
print(json.dumps(R, indent=1))

fig, ax = plt.subplots(1, 4, figsize=(19, 4.5))
for a, (nm, (dxs, dys, Z)) in zip(ax, [("EDS total vs SE", g1), ("EDS total vs BSD comp", g2),
                                      ("Zn frac vs BSD comp (pit masked)", g3), ("Zn frac vs SE (pit masked)", g4)]):
    im = a.imshow(Z, origin="lower", extent=(dxs[0], dxs[-1], dys[0], dys[-1]), cmap="magma"); plt.colorbar(im, ax=a)
    a.plot(3.984, 2.225, "c+", ms=12, label="registration.md"); a.plot(2.9, 3.1, "gx", ms=10, label="eds.md")
    a.set_title(nm); a.set_xlabel("dx um"); a.set_ylabel("dy um")
ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "offset.png", dpi=90)
