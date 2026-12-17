"""Synthetic tests for fimi.eds (no sponsor data needed).

    .venv/bin/python -m pytest tests/test_eds.py -q
    uv run --with xraydb pytest tests/test_eds.py -q     # also checks the line table against xraydb
"""
import numpy as np
import pytest

from fimi import eds

DE = 9.998
E = np.arange(1100) * DE            # 0 - 11 keV, 10 eV bins (the real cubes use the same bin width)
TRUE_CAL = eds.Calibration(offset=-2.0, gain=1.0006, noise=49.0, fano=0.109)
KB = {"Cu": 0.1333, "Zn": 0.1274}   # measured-like K-beta/K-alpha ratios (not the tabulated ones)


def _families():
    cu = eds.register_k_ratio("Cu_K", KB["Cu"], "Cu_K_test")
    zn = eds.register_k_ratio("Zn_K", KB["Zn"], "Zn_K_test")
    return [("Cu_K", eds.LINES[cu]), ("Zn_K", eds.LINES[zn])]


def _continuum(scale=1.0):
    """Smooth brass-like continuum (counts/bin/pixel) with Cu and Zn K-edge drops."""
    c = 3.0 * np.exp(-E / 4000.0) * (E > 500)
    c *= 1 - 0.25 * eds.edge_step(E, 8979.0, TRUE_CAL) - 0.15 * eds.edge_step(E, 9659.0, TRUE_CAL)
    return scale * c


def _simulate(cu_counts, zn_counts, cal=TRUE_CAL, rng=None, cont_scale=1.0):
    """Poisson cube (H, W, nE) from per-pixel expected Cu K and Zn K line counts."""
    rng = rng or np.random.default_rng(0)
    fams = _families()
    tcu = eds.family_template(E, fams[0][1], cal)
    tzn = eds.family_template(E, fams[1][1], cal)
    mu = cu_counts[..., None] * tcu + zn_counts[..., None] * tzn + _continuum(cont_scale)
    return rng.poisson(mu).astype(float), fams


def test_two_phase_cube_recovered():
    rng = np.random.default_rng(1)
    H = W = 40
    beta = (np.add.outer(np.arange(H), np.arange(W)) // 10) % 2 == 1     # diagonal stripes
    f_true = np.where(beta, 0.378, 0.309)
    tot = 860.0
    cu, zn = tot * (1 - f_true), tot * f_true
    cube, fams = _simulate(cu, zn, rng=rng)
    nm = eds.net_maps(cube, E, fams, (7350.0, 10300.0), TRUE_CAL, bg_order=2, edges=(8979.0, 9659.0))
    # unbiased amplitudes and correct Poisson errors
    for name, truth in (("Cu_K", cu), ("Zn_K", zn)):
        pull = (nm.net[name] - truth) / nm.sigma[name]
        assert abs(np.mean(nm.net[name] - truth)) < 3 * np.mean(nm.sigma[name]) / np.sqrt(H * W)
        assert 0.9 < np.std(pull) < 1.1
    r, rs = eds.ratio_map(nm, "Zn_K", ("Cu_K", "Zn_K"))
    pull = (r - f_true) / rs
    assert abs(np.mean(pull)) < 0.1
    assert 0.9 < np.std(pull) < 1.1
    # mixture: bimodality detected, means recovered, labels mostly right, posteriors honest
    pm1 = eds.phase_probability(r, rs, 1)
    pm2 = eds.phase_probability(r, rs, 2)
    assert pm1.bic - pm2.bic > 100
    assert abs(pm2.means[0] - 0.309) < 0.003 and abs(pm2.means[1] - 0.378) < 0.003
    assert pm2.sds.max() < 0.006                     # no intrinsic spread was simulated
    pred = pm2.posterior.argmax(-1) == 1
    err = np.mean(pred != beta)
    expected_err = np.mean(1 - pm2.posterior.max(-1))
    assert err < 0.08
    assert abs(err - expected_err) < 0.02


BROAD = eds.Calibration(offset=0.0, gain=1.0, noise=250.0, fano=0.115)   # FWHM ~ 290 eV at 8.6 keV


def test_overlap_is_real_in_broad_regime():
    """At FWHM ~290 eV a +-FWHM/2 window on Zn K-alpha collects a few % of the Cu K-beta line."""
    fams = _families()
    t_cu = eds.family_template(E, fams[0][1], BROAD)
    zc = 8631.0
    hw = BROAD.fwhm(zc) / 2
    win = (E >= zc - hw) & (E <= zc + hw)
    assert t_cu[win].sum() > 0.005           # > 0.5 % of all Cu K counts land in the Zn window


def test_overlap_correction_recovers_zn():
    """Strong overlap: pure Cu gives Zn ~ 0, and a Cu/Zn mixture is recovered without bias."""
    rng = np.random.default_rng(2)
    for zn_true in (0.0, 300.0):
        cu = np.full((30, 30), 900.0)
        zn = np.full((30, 30), zn_true)
        cube, fams = _simulate(cu, zn, cal=BROAD, rng=rng)
        nm = eds.net_maps(cube, E, fams, (7350.0, 10300.0), BROAD, bg_order=2, edges=(8979.0, 9659.0))
        zn_se = nm.sigma["Zn_K"].mean() / np.sqrt(cu.size)
        assert abs(nm.net["Zn_K"].mean() - zn_true) < 4 * zn_se
        cu_se = nm.sigma["Cu_K"].mean() / np.sqrt(cu.size)
        assert abs(nm.net["Cu_K"].mean() - 900.0) < 4 * cu_se
        # errors are honest even with strongly correlated amplitudes
        assert 0.85 < np.std(nm.net["Zn_K"]) / nm.sigma["Zn_K"].mean() < 1.15


def test_wrong_kbeta_ratio_biases_zn():
    """Noise-free check: a Cu K-beta/K-alpha ratio 10 % off biases the fitted Zn by ~0.7 % of the Cu
    counts (50x the model error with the right ratio): the fixed line ratio carries the overlap
    correction, which is why fimi.eds measures it on the sum spectrum instead of using tables."""
    fams = _families()
    mu = 5000.0 * eds.family_template(E, fams[0][1], BROAD) + _continuum(50.0)
    wrong = eds.register_k_ratio("Cu_K", KB["Cu"] * 1.10, "Cu_K_wrong")
    right_fit, _ = eds.fit_window(mu, E, eds.WindowModel(fams, (7350.0, 10300.0), 2, (8979.0, 9659.0)), BROAD)
    wrong_fit, _ = eds.fit_window(mu, E, eds.WindowModel([("Cu_K", eds.LINES[wrong]), fams[1]], (7350.0, 10300.0), 2,
                                                         (8979.0, 9659.0)), BROAD)
    assert abs(right_fit.amp("Zn_K")[0]) < 1e-3 * 5000
    assert abs(wrong_fit.amp("Zn_K")[0]) > 20 * abs(right_fit.amp("Zn_K")[0])


def test_calibration_recovered_from_sum_spectrum():
    rng = np.random.default_rng(4)
    cu = np.full((20, 20), 600.0)
    zn = np.full((20, 20), 300.0)
    cube, fams = _simulate(cu, zn, rng=rng)
    spec = cube.sum(axis=(0, 1))
    fams_k = [*eds.split_k("Cu_K"), *eds.split_k("Zn_K")]
    wm = eds.WindowModel(fams_k, (7350.0, 10300.0), 2, (8979.0, 9659.0))
    fr, cal = eds.fit_window(spec, E, wm, eds.Calibration(), free=("offset", "gain", "noise"))
    # energy scale correct to ~2 eV at Cu/Zn K, resolution to ~2 eV
    for e in (8041.0, 8631.0):
        assert abs((cal.offset + cal.gain * e) - (TRUE_CAL.offset + TRUE_CAL.gain * e)) < 2.0
    assert abs(cal.fwhm(8041.0) - TRUE_CAL.fwhm(8041.0)) < 2.0
    a = dict(zip(fr.names, fr.coef))
    assert abs(a["Cu_Kb"] / a["Cu_Ka"] - KB["Cu"]) < 0.005


def test_ratio_error_matches_monte_carlo():
    rng = np.random.default_rng(5)
    cu = np.full((60, 60), 500.0)
    zn = np.full((60, 60), 250.0)
    cube, fams = _simulate(cu, zn, rng=rng)
    nm = eds.net_maps(cube, E, fams, (7350.0, 10300.0), TRUE_CAL, bg_order=2, edges=(8979.0, 9659.0))
    r, rs = eds.ratio_map(nm, "Zn_K", ("Cu_K", "Zn_K"))
    assert abs(np.std(r) / np.mean(rs) - 1) < 0.06


def test_extreme_deconvolution_intrinsic_width():
    rng = np.random.default_rng(6)
    n = 20000
    k = rng.random(n) < 0.4
    s_meas = rng.uniform(0.01, 0.03, n)
    x = np.where(k, 0.38, 0.31) + np.where(k, 0.004, 0.008) * rng.normal(size=n) + s_meas * rng.normal(size=n)
    pm = eds.phase_probability(x, s_meas, 2)
    assert abs(pm.sds[0] - 0.008) < 0.002 and abs(pm.sds[1] - 0.004) < 0.002
    assert abs(pm.weights[1] - 0.4) < 0.02


def test_outlier_probability_and_pooling():
    rng = np.random.default_rng(7)
    z = rng.normal(size=10000)
    z[:150] = rng.uniform(-30, -6, 150)
    p, eps = eds.outlier_probability(z, one_sided="low")
    assert abs(eps - 0.015) < 0.005
    assert (p[:150] > 0.99).mean() > 0.97 and (p[150:] > 0.5).mean() < 0.002
    req = eds.pooling_requirement(delta=0.07, sigma1=0.07, intrinsic=0.0)
    assert req["n_sep"] == pytest.approx(4.0) and req["n_call"] == pytest.approx(16.0)
    assert np.isinf(eds.pooling_requirement(0.07, 0.02, intrinsic=0.02)["n_call"])


def test_classification_to_channel_resamples():
    from fimi.io import Channel, resample
    lab = np.zeros((10, 10), np.int16)
    lab[:, 5:] = 1
    cl = eds.Classification("synthetic", "f", lab, np.zeros((2, 10, 10), np.float32), ["a", "b"], (0.0, 9.0, 0.0, 9.0))
    dst = Channel("synthetic", "f", "dst", "derived", None, extent=(0.0, 9.0, 0.0, 9.0))
    dst.__dict__["data"] = np.zeros((19, 19))
    out = resample(cl.to_channel(), dst, order=0)
    assert out.shape == (19, 19) and out[0, 0] == 0 and out[0, -1] == 1


def test_line_table_against_xraydb():
    xraydb = pytest.importorskip("xraydb")
    checks = {"C_K": ("C", "Ka1"), "O_K": ("O", "Ka1"), "Al_K": ("Al", "Ka1"), "Si_K": ("Si", "Ka1"),
              "S_K": ("S", "Ka1"), "Mn_K": ("Mn", "Ka1"), "Fe_K": ("Fe", "Ka1"), "Co_K": ("Co", "Ka1"),
              "Ni_K": ("Ni", "Ka1"), "Cu_K": ("Cu", "Ka1"), "Zn_K": ("Zn", "Ka1"), "Cu_L3": ("Cu", "La1"),
              "Zn_L3": ("Zn", "La1"), "Sn_L": ("Sn", "La1"), "Pb_M": ("Pb", "Ma"), "Pb_L": ("Pb", "La1"),
              "Nb_L": ("Nb", "La1"), "Ta_M": ("Ta", "Ma"), "Rh_L": ("Rh", "La1"), "Xe_L": ("Xe", "La1"),
              "Sc_K": ("Sc", "Ka1")}
    for fam, (el, line) in checks.items():
        ref = xraydb.xray_lines(el)[line].energy
        mine = eds.LINES[fam][0][1]
        assert abs(mine - ref) < 1.0, (fam, mine, ref)
    for fam, el in (("Cu_K", "Cu"), ("Zn_K", "Zn"), ("Fe_K", "Fe")):
        ref = xraydb.xray_lines(el)["Kb1"].energy
        mine = [l[1] for l in eds.LINES[fam] if l[0] == "Kb"][0]
        assert abs(mine - ref) < 1.0
    assert abs(eds.EDGE_K["Cu"] - xraydb.xray_edge("Cu", "K").energy) < 1
    assert abs(eds.OMEGA_K["Zn"] - xraydb.xray_edge("Zn", "K").fyield) < 0.005
