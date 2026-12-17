"""Independent polymer EDS checks: C K and O K maps vs a Poisson null; vendor Al/Si maps vs the Si K peak.

Run: .venv/bin/python -I scripts/verify/eds_polymer.py -> outputs/verify/eds/polymer.json.
Method: fixed-shape linear least-squares fits in local windows (eds_common.fit_sum), applied per pixel;
predicted per-pixel variance from the field-mean spectrum (w^2 . mu); null = 30 simulated Poisson cubes
drawn from the field-mean spectrum, pushed through the same estimator."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eds_common import fit_sum, morans_i  # noqa: E402
from fimi.io import load_sample  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "outputs" / "verify" / "eds"
OUT.mkdir(parents=True, exist_ok=True)
R = {}
s = load_sample("polymer")
cube, e, ext = s.eds_cube()
cube = np.asarray(cube, dtype=np.float32)
ny, nx, _ = cube.shape
tot = cube.sum(2)
sp = cube.sum((0, 1)).astype(float)
mean_sp = sp / (ny * nx)
R["counts_per_px"] = float(tot.mean())
rng = np.random.default_rng(1)


def analyze(fit, names, detrend_rows=False, nsim=30):
    m, D = fit["mask"], fit["D"]
    P = np.linalg.pinv(D)
    Y = cube[:, :, m].reshape(-1, m.sum()).astype(float)
    A = Y @ P.T
    mu = mean_sp[m]
    var_pred = (P ** 2) @ mu
    out = {}
    for i, nm in enumerate(names):
        a = A[:, i].reshape(ny, nx)
        if detrend_rows:
            a = a - a.mean(1, keepdims=True) + a.mean()
        obs = {"mean_net_per_px": float(a.mean()), "sd": float(a.std()), "var_ratio": float(a.var() / var_pred[i]),
               "morans_I": morans_i(a)}
        sims_v, sims_i = [], []
        for _ in range(nsim):
            Ys = rng.poisson(np.broadcast_to(mu, Y.shape)).astype(float)
            As = (Ys @ P.T)[:, i].reshape(ny, nx)
            if detrend_rows:
                As = As - As.mean(1, keepdims=True) + As.mean()
            sims_v.append(As.var() / var_pred[i]); sims_i.append(morans_i(As))
        obs["null_var_ratio"] = [float(np.mean(sims_v)), float(np.std(sims_v))]
        obs["null_morans_I"] = [float(np.mean(sims_i)), float(np.std(sims_i))]
        obs["z_var"] = (obs["var_ratio"] - obs["null_var_ratio"][0]) / obs["null_var_ratio"][1]
        obs["z_moran"] = (obs["morans_I"] - obs["null_morans_I"][0]) / obs["null_morans_I"][1]
        out[nm] = obs
    return out, A


low = {"CK": [(277, 1.0)], "NK": [(392, 1.0)], "OK": [(525, 1.0)]}
fl = fit_sum(e, sp, 150, 750, low, npoly=3)
R["lowE_sumfit"] = {"amp_sum": {k: float(v) for k, v in fl["amp_sum"].items()}, "chi2red": fl["chi2red"], "offset": float(fl["offset"])}
res_low, _ = analyze(fl, list(low))
R["C_O_vs_poisson"] = res_low
R["claimed"] = {"C": {"var_ratio": 0.989, "null": [0.995, 0.016], "moran": 0.012, "moran_null": [0.003, 0.009]},
                "O": {"var_ratio": 0.982, "null": [0.996, 0.015], "moran": -0.009, "moran_null": [-0.002, 0.011]},
                "Si_detrended": {"var_ratio": 1.034, "null": [0.998, 0.014], "moran": 0.019, "moran_null": [-0.001, 0.009]}}

si = {"SiK": [(1740, 1.0), (1836, 0.039)], "AlK": [(1487, 1.0)]}
fs = fit_sum(e, sp, 1350, 2150, si, npoly=3)
res_si, Asi = analyze(fs, list(si), detrend_rows=True, nsim=20)
R["Si_window"] = res_si
R["Si_sumfit_chi2red"] = fs["chi2red"]
si_net = Asi[:, 0].reshape(ny, nx)
# simple gross window too
gw = cube[:, :, (e >= 1660) & (e <= 1820)].sum(2)
cc = lambda a, b: float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])
vend = {}
for k in sorted(x for x in s if x.startswith("fine/eds_")):
    v = s[k].data.astype(float)
    vend[k.split("_")[-1]] = {"mean": float(v.mean()), "r_with_Si_net": cc(v, si_net), "r_with_Si_gross_window": cc(v, gw),
                              "r_with_total": cc(v, tot)}
R["vendor_maps"] = vend
R["claimed_vendor"] = {"Al_vs_Si_net": 0.91, "Al_vs_total": 0.84, "Si_vs_true_Si": -0.105}
json.dump(R, open(OUT / "polymer.json", "w"), indent=1)
print(json.dumps(R, indent=1))

# Higher-power check: gross window counts (line + its background), expected per pixel = total counts of the
# pixel x field-mean window fraction (absorbs beam-current drift). Pure Poisson -> dispersion 1, Moran ~ 0.
gross = {}
for nm, (lo, hi) in {"C_window_240-320eV": (240, 320), "O_window_480-570eV": (480, 570)}.items():
    w = (e >= lo) & (e <= hi)
    g = cube[:, :, w].sum(2).astype(float)
    expv = tot * (sp[w].sum() / sp.sum())
    resid = (g - expv) / np.sqrt(expv)
    sims_d, sims_i = [], []
    for _ in range(200):
        gs = rng.poisson(expv)
        rs = (gs - expv) / np.sqrt(expv)
        sims_d.append(rs.var()); sims_i.append(morans_i(rs))
    gross[nm] = {"mean_counts_per_px": float(g.mean()), "dispersion": float(resid.var()),
                 "null_dispersion": [float(np.mean(sims_d)), float(np.std(sims_d))], "morans_I": morans_i(resid),
                 "null_morans_I": [float(np.mean(sims_i)), float(np.std(sims_i))]}
R["gross_window_tests"] = gross
json.dump(R, open(OUT / "polymer.json", "w"), indent=1)
print(json.dumps(gross, indent=1))
