"""Independent brass EDS checks: Zn K fraction bimodality, the dark inclusion, vendor maps vs L/K lines.

Run: .venv/bin/python -I scripts/verify/eds_brass.py   -> outputs/verify/eds/brass.json + figures.
Uses only fimi.io.load_sample and numpy/scipy/sklearn (helpers in scripts/verify/eds_common.py)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from sklearn.mixture import GaussianMixture
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eds_common import fit_sum, pixel_amplitudes, morans_i, window  # noqa: E402
from fimi.io import load_sample  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "outputs" / "verify" / "eds"
OUT.mkdir(parents=True, exist_ok=True)
R = {}

s = load_sample("brass")
cube, e, ext = s.eds_cube()
cube = np.asarray(cube, dtype=np.float32)
ny, nx, nE = cube.shape
tot = cube.sum(2)
sp = cube.sum((0, 1)).astype(float)
R["counts_per_px"] = float(tot.mean())

# ---------------------------------------------------------------- K lines (7.3-10.2 keV)
Klines_free = {"CuKa": [(8041, 1)], "CuKb": [(8905, 1)], "ZnKa": [(8631, 1)], "ZnKb": [(9572, 1)],
               "NiK": [(7478, 1), (8265, 0.13)]}
fk = fit_sum(e, sp, 7300, 10200, Klines_free, npoly=2)
kb_cu = fk["amp_sum"]["CuKb"] / fk["amp_sum"]["CuKa"]
kb_zn = fk["amp_sum"]["ZnKb"] / fk["amp_sum"]["ZnKa"]
R["kbeta_over_kalpha_measured"] = {"Cu": float(kb_cu), "Zn": float(kb_zn), "claimed": {"Cu": 0.1333, "Zn": 0.1274}}
R["K_sumfit"] = {"offset_eV": float(fk["offset"]), "wscale": float(fk["wscale"]), "chi2red": fk["chi2red"]}
Kfam = {"CuK": [(8041, 1.0), (8905, kb_cu)], "ZnK": [(8631, 1.0), (9572, kb_zn)], "NiK": [(7478, 1), (8265, 0.13)]}
fk2 = fit_sum(e, sp, 7300, 10200, Kfam, npoly=2)
Kamp, Ksig, *_ = pixel_amplitudes(cube, fk2)
cuK, znK = Kamp["CuK"], Kamp["ZnK"]
# alternative: Ka only (template excluding kb) to check definition sensitivity
fr = znK / (cuK + znK)
# Poisson sigma of the fraction (ignoring covariance; the shared-background covariance is small)
fr_sig = np.sqrt((cuK ** 2 * Ksig["ZnK"] ** 2 + znK ** 2 * Ksig["CuK"] ** 2)) / (cuK + znK) ** 2
R["K_maps"] = {"CuK_median_counts": float(np.median(cuK)), "ZnK_median_counts": float(np.median(znK)),
               "CuK_rel_sigma_median": float(np.median(Ksig["CuK"] / cuK)),
               "ZnK_rel_sigma_median": float(np.median(Ksig["ZnK"] / znK)),
               "zn_fraction_median": float(np.median(fr)), "zn_fraction_sigma_median": float(np.median(fr_sig)),
               "claimed": {"CuK": 572, "ZnK": 286, "rel_sig": [0.047, 0.073], "frac_sigma": 0.018}}

# naive window check (Ka +- 130 eV, side-band background) as a definition-independent cross-check
def win_net(lo, hi, bl, bh):
    w = window(e, lo, hi); b1 = window(e, *bl); b2 = window(e, *bh)
    g = cube[:, :, w].sum(2)
    bk = (cube[:, :, b1].mean(2) + cube[:, :, b2].mean(2)) / 2 * w.sum()
    return g - bk
cuw = win_net(7910, 8170, (7600, 7700), (8250, 8350))
znw = win_net(8500, 8760, (8250, 8350), (9050, 9150))
frw = znw / (cuw + znw)
R["naive_window_fraction_median"] = float(np.median(frw))
R["corr_fit_vs_window_fraction"] = float(np.corrcoef(fr.ravel(), frw.ravel())[0, 1])

# ---------------------------------------------------------------- GMM on the K fraction
def gmm_scan(x, label):
    x = x[np.isfinite(x)].reshape(-1, 1)
    res = {}
    for k in (1, 2, 3):
        g = GaussianMixture(k, n_init=8, random_state=0).fit(x)
        o = np.argsort(g.means_.ravel())
        res[k] = {"bic": float(g.bic(x)), "means": g.means_.ravel()[o].tolist(),
                  "sd": np.sqrt(g.covariances_.ravel()[o]).tolist(), "weights": g.weights_[o].tolist()}
    return {"n": int(x.size), "dBIC_K1_minus_K2": res[1]["bic"] - res[2]["bic"],
            "dBIC_K3_minus_K2": res[3]["bic"] - res[2]["bic"], "fits": res}

low_yield = tot < 0.95 * np.median(tot)
R["gmm_all_pixels"] = gmm_scan(fr, "all")
R["gmm_excl_low_yield"] = gmm_scan(np.where(low_yield, np.nan, fr), "excl")
# 2x2 pooled counts
def pool(a):
    return a[:ny // 2 * 2, :nx // 2 * 2].reshape(ny // 2, 2, nx // 2, 2).sum((1, 3))
frp = pool(znK) / (pool(cuK) + pool(znK))
R["gmm_2x2_pooled"] = gmm_scan(frp, "pooled")
# simple deconvolution: subtract the median per-pixel measurement variance from each fitted component variance
g2 = R["gmm_excl_low_yield"]["fits"][2]
mv = float(np.median(fr_sig[~low_yield]) ** 2)
R["gmm2_intrinsic_sd_after_subtracting_median_meas_var"] = [float(np.sqrt(max(s_ ** 2 - mv, 0))) for s_ in g2["sd"]]
R["claimed_gmm"] = {"means": [0.3091, 0.3780], "intrinsic_sd": [0.0083, 0.0044], "weights": [0.64, 0.36],
                    "dBIC_K1_minus_K2": 1853, "dBIC_K3_minus_K2": 24}

# spatial structure of the two classes
gm = GaussianMixture(2, n_init=8, random_state=0).fit(fr[~low_yield].reshape(-1, 1))
o = np.argsort(gm.means_.ravel())
post = gm.predict_proba(fr.reshape(-1, 1))[:, o].reshape(ny, nx, 2)
lab = (post[:, :, 1] > 0.5).astype(float)
R["class_map"] = {"beta_fraction": float(lab.mean()), "morans_I_labels": morans_i(lab),
                  "morans_I_fraction": morans_i(np.where(low_yield, np.median(fr), fr)),
                  "n_beta_components_ge5px": int(sum(np.bincount(ndi.label(lab > 0.5)[0].ravel())[1:] >= 5)),
                  "largest_beta_component_px": int(np.bincount(ndi.label(lab > 0.5)[0].ravel())[1:].max())}
# permutation null for Moran's I of labels
rng = np.random.default_rng(0)
R["class_map"]["morans_I_labels_null_sd"] = float(np.std([morans_i(rng.permutation(lab.ravel()).reshape(ny, nx)) for _ in range(50)]))
# row drift: per-row mean fraction and per-row beta share
rowf = fr.mean(1)
R["row_drift"] = {"row_mean_fraction_sd": float(rowf.std()), "expected_sd_if_random": float(fr.std() / np.sqrt(nx)),
                  "corr_rowmean_fraction_vs_row": float(np.corrcoef(np.arange(ny), rowf)[0, 1]),
                  "corr_rowmean_fraction_vs_row_total": float(np.corrcoef(tot.mean(1), rowf)[0, 1])}

# ---------------------------------------------------------------- L lines (0.70-1.25 keV)
Lfam = {"CuL": [(929.7, 1.0), (949.8, 0.12), (811.1, 0.05)], "ZnL": [(1011.7, 1.0), (1034.7, 0.12), (884.0, 0.05)],
        "NiL": [(851.5, 1.0)]}
fl = fit_sum(e, sp, 700, 1250, Lfam, npoly=2)
Lamp, Lsig, *_ = pixel_amplitudes(cube, fl)
cuL, znL = Lamp["CuL"], Lamp["ZnL"]
R["L_sumfit"] = {"offset_eV": float(fl["offset"]), "wscale": float(fl["wscale"]), "chi2red": fl["chi2red"]}

# ---------------------------------------------------------------- vendor maps vs L/K
vcu = s["main/eds_Cu"].data.astype(float); vzn = s["main/eds_Zn"].data.astype(float)
cc = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
R["vendor_corr"] = {"Cu_vs_CuL": cc(vcu, cuL), "Cu_vs_CuK": cc(vcu, cuK), "Cu_vs_total": cc(vcu, tot),
                    "Zn_vs_ZnL": cc(vzn, znL), "Zn_vs_ZnK": cc(vzn, znK), "Zn_vs_total": cc(vzn, tot),
                    "Znfrac_vs_Lfrac": cc(vzn / (vcu + vzn), znL / (cuL + znL)),
                    "Znfrac_vs_Kfrac": cc(vzn / (vcu + vzn), fr),
                    "claimed": {"Cu_L": 0.988, "Cu_K": 0.739, "Zn_L": 0.994, "Zn_K": 0.744, "frac_L": 0.995, "frac_K": 0.851}}

# ---------------------------------------------------------------- the dark inclusion
x0, x1, y0, y1 = ext
px = (x1 - x0) / (nx - 1)
XX = x0 + np.arange(nx) * px
YY = y0 + np.arange(ny) * (y1 - y0) / (ny - 1)
tsm = ndi.gaussian_filter(tot, 0.7)
ci, ri = np.argmin(abs(XX - 524.0)), np.argmin(abs(YY + 262.0))
best = None
for thr in np.arange(0.80, 0.96, 0.005):
    labs, _ = ndi.label(tsm < thr * np.median(tsm))
    # component nearest the seed
    if labs[ri, ci] == 0:
        win = labs[max(ri - 3, 0):ri + 4, max(ci - 3, 0):ci + 4]
        ids = win[win > 0]
        if ids.size == 0:
            continue
        lid = np.bincount(ids).argmax()
    else:
        lid = labs[ri, ci]
    n = int((labs == lid).sum())
    if best is None or abs(n - 89) < abs(best[1] - 89):
        best = (thr, n, labs == lid)
thr, n_inc, inc = best
dist = ndi.distance_transform_edt(~inc) * px
alpha = (post[:, :, 0] > 0.9)
ring = (dist >= 1.0) & (dist <= 2.0) & alpha & ~low_yield
cy, cx = np.argwhere(inc).mean(0)
R["inclusion"] = {"threshold_x_median": float(thr), "n_px": n_inc, "area_um2": float(n_inc * px * px),
                  "centroid_eds_stage_um": [float(x0 + cx * px), float(y0 + cy * (y1 - y0) / (ny - 1))],
                  "n_ring_px": int(ring.sum()), "zn_fraction_inside": float(np.sum(znK[inc]) / np.sum(cuK[inc] + znK[inc])),
                  "zn_fraction_ring": float(np.sum(znK[ring]) / np.sum(cuK[ring] + znK[ring])),
                  "total_ratio": float(tot[inc].mean() / tot[ring].mean())}

def ratio(m, sg):
    a, b = m[inc].mean(), m[ring].mean()
    sa = np.sqrt(np.sum(sg[inc] ** 2)) / inc.sum(); sb = np.sqrt(np.sum(sg[ring] ** 2)) / ring.sum()
    rr = a / b
    return [float(rr), float(rr * np.hypot(sa / a, sb / b))]

rat = {"CuK": ratio(cuK, Ksig["CuK"]), "ZnK": ratio(znK, Ksig["ZnK"]), "CuL": ratio(cuL, Lsig["CuL"]),
       "ZnL": ratio(znL, Lsig["ZnL"])}
for lo, hi in [(1150, 1400), (2500, 3300), (3800, 5600), (10300, 12000), (12000, 14500)]:
    b = cube[:, :, window(e, lo, hi)].sum(2)
    rat[f"cont_{lo/1000:g}-{hi/1000:g}keV"] = ratio(b, np.sqrt(b))
R["inclusion"]["ratios_inside_over_ring"] = rat
R["inclusion"]["claimed"] = {"CuK": 0.942, "ZnK": 0.977, "CuL": 0.760, "ZnL": 0.84, "cont": [0.81, 0.81, 0.88, 0.91, 0.94],
                              "n_px": 89, "area_um2": 18.0, "centroid": [524.06, -261.99], "zn_frac": 0.317, "total": 0.84}

# minor lines: window net counts with side-band background; inside rate vs ring rate scaled by the
# inclusion's own continuum loss in the nearest band (so "no excess" = ratio ~ local continuum ratio)
minors = {"C_K": (277, (200, 240), (330, 380)), "O_K": (525, (440, 470), (600, 640)),
          "Al_K": (1487, (1380, 1420), (1560, 1600)), "Si_K": (1740, (1620, 1660), (1820, 1850)),
          "P_K": (2013, (1890, 1930), (2110, 2150)), "S_K": (2308, (2180, 2220), (2460, 2500)),
          "Pb_M": (2345, (2180, 2220), (2460, 2500)), "Mn_K": (5899, (5700, 5760), (6060, 6120)),
          "Fe_K": (6400, (6200, 6260), (6560, 6600))}
mz = {}
for nm, (E0, bl, bh) in minors.items():
    hw = 0.5 * np.sqrt(60 ** 2 + 2.355 ** 2 * 3.71 * 0.115 * E0) * 1.2
    w = window(e, E0 - hw, E0 + hw); b1 = window(e, *bl); b2 = window(e, *bh)
    def net(mask):
        g = cube[mask][:, w].sum(); bk = (cube[mask][:, b1].sum() / b1.sum() + cube[mask][:, b2].sum() / b2.sum()) / 2 * w.sum()
        vb = (cube[mask][:, b1].sum() / b1.sum() ** 2 + cube[mask][:, b2].sum() / b2.sum() ** 2) / 4 * w.sum() ** 2
        return g - bk, g + vb
    ni, vi = net(inc); nr, vr = net(ring)
    a, b = ni / inc.sum(), nr / ring.sum()
    sa, sb = np.sqrt(vi) / inc.sum(), np.sqrt(vr) / ring.sum()
    # local continuum ratio (inside / ring) in the background windows: the "no new element" expectation
    cr = (cube[inc][:, b1 | b2].sum() / inc.sum()) / (cube[ring][:, b1 | b2].sum() / ring.sum())
    z = (a - cr * b) / np.hypot(sa, cr * sb)
    mz[nm] = {"net_per_px_inside": float(a), "net_per_px_ring": float(b), "ratio": float(a / b) if b > 0 else None,
              "local_continuum_ratio": float(cr), "z_excess_over_continuum_scaled_ring": float(z)}
R["inclusion"]["minor_lines"] = mz

json.dump(R, open(OUT / "brass.json", "w"), indent=1)

fig, ax = plt.subplots(1, 4, figsize=(17, 4))
ax[0].hist(fr[~low_yield].ravel(), 120, color="0.4"); ax[0].set_title("Zn K fraction (per px, excl low yield)")
xs = np.linspace(0.2, 0.5, 400)
for mu_, sd_, w_ in zip(g2["means"], g2["sd"], g2["weights"]):
    ax[0].plot(xs, w_ * (~low_yield).sum() * (xs[1] - xs[0]) * 120 / 120 * np.exp(-0.5 * ((xs - mu_) / sd_) ** 2) / (sd_ * np.sqrt(2 * np.pi)) * (np.ptp(fr[~low_yield]) / 120) / (xs[1] - xs[0]))
ax[1].imshow(fr, cmap="viridis", extent=(x0, x1, y1, y0)); ax[1].set_title("Zn K fraction map")
ax[2].imshow(lab, cmap="gray", extent=(x0, x1, y1, y0)); ax[2].set_title("GMM beta (P>0.5)")
ax[3].imshow(tot, cmap="gray", extent=(x0, x1, y1, y0)); ax[3].contour(XX, YY, inc, [0.5], colors="r")
ax[3].contour(XX, YY, ring, [0.5], colors="c"); ax[3].set_title("total counts, inclusion (r), ring (c)")
for a in ax[1:]:
    a.invert_yaxis()
fig.tight_layout(); fig.savefig(OUT / "brass_checks.png", dpi=90)
print(json.dumps(R, indent=1))
