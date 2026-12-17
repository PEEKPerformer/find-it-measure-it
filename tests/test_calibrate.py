"""Synthetic tests for fimi.calibrate (no data/ access; runs in a few seconds)."""
import numpy as np
import pytest

from fimi import calibrate as C


def _plane(shape, pixel, a0=0.0, tx=0.0, ty=0.0, mask=None):
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    m = np.ones(shape, bool) if mask is None else mask
    rr, cc = np.nonzero(m)
    xc = (xx - cc.mean()) * pixel
    yc = (yy - rr.mean()) * pixel
    return a0 + tx * xc + ty * yc, xc, yc


def _rough(shape, sigma_px, seed=0):
    from scipy import ndimage as ndi
    f = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(shape), sigma_px, mode="wrap")
    return f / f.std()


def test_band_names():
    assert C.band_names((0.1, 0.5, 2, 8)) == ["0.1-0.5", "0.5-2", "2-8", ">8"]


def test_band_split_sums_to_first_lowpass():
    px = 0.05
    a = _rough((96, 96), 3, 1) * 0.01
    m = np.ones(a.shape, bool)
    m[:10, :30] = False
    bands = C.band_split(a, m, px)
    total = sum(bands.values())
    ref = C.lowpass(a, m, C.SIGMA_PER_WAVELENGTH * C.BAND_EDGES_UM[0] / px)
    ok = m & np.isfinite(total)
    assert np.allclose(total[ok], ref[ok], atol=1e-12)


def test_band_split_separates_wavelengths():
    """A 1 um sinusoid lands mostly in the 0.5-2 band, a 16 um one in >8 (Gaussian bands are soft:
    expected power fractions 0.61 and 0.71)."""
    px = 0.05
    ny, nx = 64, 640
    x = np.arange(nx) * px
    short = np.tile(np.sin(2 * np.pi * x / 1.0), (ny, 1))
    long_ = np.tile(np.sin(2 * np.pi * x / 16.0), (ny, 1))
    m = np.ones((ny, nx), bool)
    inner = (slice(10, -10), slice(160, -160))
    bs = C.band_split(short, m, px)
    bl = C.band_split(long_, m, px)
    e = lambda d, k: float(np.mean(d[k][inner] ** 2))
    assert e(bs, "0.5-2") == pytest.approx(0.61 * np.mean(short[inner] ** 2), rel=0.05)
    assert e(bl, ">8") == pytest.approx(0.71 * np.mean(long_[inner] ** 2), rel=0.05)
    assert e(bs, ">8") < 1e-3 and e(bl, "0.1-0.5") < 1e-3


def test_nuisance_fit_recovers_gain_and_plane():
    px = 0.1
    pred = _rough((60, 80), 2, 2)
    pl, xc, yc = _plane(pred.shape, px, 0.3, 0.01, -0.02)
    afm = 1.7 * pred + pl
    sel = np.ones(pred.shape, bool)
    p = C._nuisance_fit(afm, pred, sel, xc, yc, "gain+plane")
    assert p["gain"] == pytest.approx(1.7, abs=1e-9)
    assert p["offset"] == pytest.approx(0.3, abs=1e-9)
    assert p["tilt_x_per_um"] == pytest.approx(0.01, abs=1e-9)
    assert p["tilt_y_per_um"] == pytest.approx(-0.02, abs=1e-9)
    # fixed-gain fit, zero baseline, multi-regressor
    assert C._nuisance_fit(afm, pred, sel, xc, yc, "plane")["gain"] == 1.0
    assert C._nuisance_fit(afm, np.zeros_like(pred), sel, xc, yc, "gain+plane")["gain"] == 0.0
    q = _rough(pred.shape, 4, 3)
    p2 = C._nuisance_fit(1.7 * pred - 0.4 * q + pl, np.stack([pred, q]), sel, xc, yc, "gain+plane")
    assert np.allclose(p2["gains"], [1.7, -0.4], atol=1e-9)


def test_folds_partition_mask():
    m = np.zeros((50, 70), bool)
    m[5:45, 10:65] = True
    folds = C._folds(m)
    assert [f[0] for f in folds] == ["left", "right", "top", "bottom"]
    for fn, fit, sn, score in folds:
        assert not (fit & score).any()
        assert ((fit | score) == m).all()
        assert abs(int(fit.sum()) - int(score.sum())) <= max(m.shape) * 2


def test_score_once_holdout_on_perfect_prediction():
    px = 0.05
    pred = _rough((120, 120), 4, 4) * 0.01
    pl, *_ = _plane(pred.shape, px, 0.1, 0.002, 0.001)
    noise = 1e-4 * np.random.default_rng(5).standard_normal(pred.shape)
    afm = 2.0 * pred + pl + noise
    m = np.ones(pred.shape, bool)
    res, ceil = C._score_once(afm, {"p": pred, "zero": np.zeros_like(pred)}, m, px, C.BAND_EDGES_UM, "gain+plane", "spatial",
                              diff=2 * noise)
    folds = res["p"]
    assert len(folds) == 4
    for f in folds:
        assert f["gain"] == pytest.approx(2.0, rel=0.02)
        assert f["r"] > 0.99
        assert f["r_datum_free"] > 0.99
        assert f["rmse_nm_datum_free"] < 0.5
    agg = C._mean_over_folds(folds, C.band_names())
    zero = C._mean_over_folds(res["zero"], C.band_names())
    assert agg["rmse_nm"] < 0.2 * zero["rmse_nm"]
    assert all(np.isnan(f["r"]) for f in res["zero"])
    assert ceil[0]["rmse_nm"] == pytest.approx(0.1, rel=0.1)


def test_band_gains_recover_transfer_function():
    px = 0.05
    pred = _rough((128, 128), 6, 6)
    afm = 3.0 * pred
    bg = C.band_gains(pred, afm, np.ones(pred.shape, bool), px)
    assert bg["0.5-8"]["gain"] == pytest.approx(3.0, rel=1e-6)
    assert bg["0.5-8"]["gain_reverse"] == pytest.approx(3.0, rel=1e-6)
    assert bg["0.5-2"]["r"] == pytest.approx(1.0, abs=1e-9)


def test_slope_gains_per_label():
    px = 0.05
    pred = _rough((160, 160), 5, 7)
    labels = np.zeros(pred.shape, int)
    labels[:, :80] = 1
    labels[:, 80:] = 2
    afm = np.where(labels == 1, 1.0, 2.5) * pred      # piecewise gain (sharp seam, so test away from it)
    out = C.slope_gains(pred, afm, np.ones(pred.shape, bool), np.where(np.abs(np.arange(160) - 80)[None, :] > 20, labels, 0), px,
                        n_boot=50)
    assert out[1]["gain"] == pytest.approx(1.0, rel=0.1)
    assert out[2]["gain"] == pytest.approx(2.5, rel=0.1)
    assert out[1]["gain_p16"] <= out[1]["gain"] <= out[1]["gain_p84"]


def test_structure_function_white_noise():
    sd = 0.003
    e = sd * np.random.default_rng(8).standard_normal((200, 200))
    sf = C.structure_function(e, np.ones(e.shape, bool), 0.05, lags_um=(0.25, 1.0))
    for v in sf.values():
        assert v["rms_nm"] == pytest.approx(sd * np.sqrt(2) * 1e3, rel=0.03)


def test_error_model_recovers_heteroscedastic_sigma():
    rng = np.random.default_rng(9)
    F = rng.standard_normal((2, 150, 150))
    beta_true = np.array([np.log(1e-6), 0.8, -0.3])
    sig = C.predict_sigma(F, beta_true)
    e = sig * rng.standard_normal(sig.shape)
    sel = np.ones(e.shape, bool)
    fit = C.fit_error_model(F, e, sel, stride=1, ridge=0.0)
    assert fit["converged"]
    assert np.allclose(fit["beta"][1:], beta_true[1:], atol=0.05)
    st = C.calibration_stats(e, C.predict_sigma(F, fit["beta"]), sel)
    assert st["coverage_68"] == pytest.approx(0.683, abs=0.02)
    assert st["coverage_95"] == pytest.approx(0.95, abs=0.01)
    assert st["spearman_abs_e_sigma"] > 0.3
    rel = st["reliability"]
    assert all(abs(b["rms_obs_nm"] / b["sigma_pred_nm"] - 1) < 0.15 for b in rel)


def test_harmonic_fill_reproduces_linear_field_from_border():
    ny, nx = 40, 50
    yy, xx = np.mgrid[0:ny, 0:nx]
    v = 0.5 + 0.02 * xx - 0.01 * yy
    known = np.zeros((ny, nx), bool)
    known[0], known[-1], known[:, 0], known[:, -1] = True, True, True, True
    out = C._harmonic_fill(np.where(known, v, 0.0), known)
    assert np.allclose(out, v, atol=1e-8)


def test_fuse_sparse_afm_recovers_surface():
    px = 0.05
    ny, nx = 120, 120
    bsd = _rough((ny, nx), 3, 10) * 0.01                 # BSD height (arbitrary units)
    yy, xx = np.mgrid[0:ny, 0:nx]
    drift = 0.02 * np.sin(2 * np.pi * yy / ny) + 0.01 * xx / nx   # low-frequency error the BSD does not see
    truth = 2.0 * bsd + drift
    line_id = yy.copy()
    measured = np.isin(yy, np.arange(5, ny, 15))
    fused = C.fuse_sparse_afm(bsd, truth, measured, px, line_id=line_id)
    assert fused["gain"] == pytest.approx(2.0, rel=0.05)
    held = ~measured & (yy > 5) & (yy < 110)             # between the outermost lines (no extrapolation)
    e_fused = C._plane_free_rms(truth - fused["height"], held)
    e_bsd = C._plane_free_rms(truth - 2.0 * bsd, held)
    e_afm_only = C._plane_free_rms(truth - C.fuse_sparse_afm(None, truth, measured, px, line_id=line_id)["height"], held)
    assert e_fused < 0.2 * e_bsd
    assert e_fused < 0.5 * e_afm_only


def test_choose_lines():
    rows = np.arange(10, 110)
    u = C.choose_lines(4, rows, "uniform")
    assert len(u) == 4 and np.allclose(np.diff(u), np.diff(u)[0], atol=1)
    r = C.choose_lines(7, rows, "random", rng=np.random.default_rng(0))
    assert len(set(r)) == 7 and set(r) <= set(rows.tolist())
    score = {int(k): 0.0 for k in rows}
    score[42] = 5.0
    score[43] = 4.0
    score[90] = 3.0
    s = C.choose_lines(2, rows, "sigma", row_score=score)
    assert s == [42, 90]                                  # 43 is excluded by the spacing rule
    assert C.choose_lines(0, rows, "uniform") == []


def test_registration_draws_and_warp():
    reg = {"global_sigma_um": [0.1, 0.05], "local_rms_um": 0.0, "local_corr_length_um": 2.0}
    shifts = np.array([[ux.mean(), uy.mean()] for ux, uy in C.registration_draws((40, 40), 0.05, reg, 400, seed=1)])
    assert shifts[:, 0].std() == pytest.approx(2.0, rel=0.15)
    assert shifts[:, 1].std() == pytest.approx(1.0, rel=0.15)
    a = np.tile(np.arange(30.0), (20, 1))
    out, v = C.warp(a, np.ones(a.shape, bool), np.full(a.shape, 2.0), np.zeros(a.shape))
    assert np.allclose(out[v][:5], a[v][:5] + 2.0)
    assert not v[:, -1].any()


# ----------------------------------------------------------------------------- audit fixes (2026-12)

def _fake_afm_summary(tmp_path, monkeypatch, z):
    d = tmp_path / "afm"
    d.mkdir()
    (d / "summary.json").write_text(__import__("json").dumps({"provenance": {"z_scale_check": z}}))
    monkeypatch.setattr(C, "AFM_OUT", d)


def test_z_scale_bracket_direction(tmp_path, monkeypatch):
    """Topography reading 20-24 % below the z-sensor (slope < 1) means true = topography / slope:
    k in [1, 1/slope], not [slope, 1] (docs/findings/verification.md problem 6)."""
    _fake_afm_summary(tmp_path, monkeypatch, {"brass_main": {"slope_topography_vs_zsensor": 0.76,
                                                             "slope_reverse_regression": 0.81, "corr": 0.97}})
    lo, hi = C.afm_z_scale_bracket("brass", "main")
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1 / 0.76)
    assert hi > 1.2


def test_z_scale_bracket_fails_loudly(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "AFM_OUT", tmp_path / "nowhere")
    with pytest.raises(RuntimeError):
        C.afm_z_scale_bracket("brass", "main")


def _fake_task2(tmp_path, monkeypatch, cal):
    d = tmp_path / "task2"
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(__import__("json").dumps({"calibration": cal}))
    monkeypatch.setattr(C, "OUT", d)


def _rec(g, prior, tot, leak=False):
    return {"gain": g, "prior_1_over_K": prior, "gain_over_prior": g / prior, "gain_rel_sigma_total": tot,
            "gain_rel_sigma_stat": 0.05, "gain_rel_sigma_eiv": 0.05, "gain_rel_sigma_z_scale": 0.1,
            "leak_correction": leak}


def test_gain_record_single_source_fails_loudly(tmp_path, monkeypatch):
    _fake_task2(tmp_path, monkeypatch, {})
    with pytest.raises(C.CalibrationMissing):
        C.gain_record("brass", "main")
    _fake_task2(tmp_path / "b", monkeypatch, {"brass/main": {"gain": 1.7}})
    with pytest.raises(C.CalibrationMissing):                       # incomplete record
        C.gain_record("brass", "main")
    _fake_task2(tmp_path / "c", monkeypatch, {"brass/main": _rec(1.7, 2.3, 0.2, leak=True)})
    with pytest.raises(C.CalibrationMissing):                       # made with a leak setting the rule no longer gives
        C.gain_record("brass", "main")


def test_prior_gain_sigma_uses_other_fields_only(tmp_path, monkeypatch):
    base = {"brass/main": _rec(1.7, 2.3, 0.2), "polymer/fine": _rec(3.9, 2.2, 0.2), "polymer/broad": _rec(1.2, 2.2, 0.3)}
    _fake_task2(tmp_path, monkeypatch, base)
    a = C.prior_gain_rel_sigma("brass", "main")
    assert "brass/main" not in a["from_fields"]
    changed = dict(base, **{"brass/main": _rec(9.9, 2.3, 0.9)})
    _fake_task2(tmp_path / "x", monkeypatch, changed)
    assert C.prior_gain_rel_sigma("brass", "main")["rel_sigma"] == pytest.approx(a["rel_sigma"])


def test_leak_rule_uses_no_afm(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("AFM read while choosing the leak setting")
    for name in ("afm_on_grid", "_summary", "_ground_truth", "afm_array_to_grid"):
        monkeypatch.setattr(C, name, boom)
    assert all(C.default_leak_correction(s, f) is False for s, f in C.FIELDS)


def test_fusion_benefit_gate():
    curve = [(0, 0, 10.0), (3, 6, 7.3), (6, 12, 7.3), (12, 24, 6.0)]
    ao_same = [(3, 6, 7.4), (6, 12, 7.2), (12, 24, 6.1)]
    ao_worse = [(3, 6, 15.0), (6, 12, 12.0), (12, 24, 9.0)]
    assert not C.fusion_benefit(curve, ao_same)["beneficial"]
    b = C.fusion_benefit(curve, ao_worse)
    assert b["beneficial"] and b["median_ratio"] > 1.5


def test_effective_n_and_slope_ci():
    from scipy import ndimage as ndi
    from fimi import spatial_stats as SS
    rng = np.random.default_rng(3)
    shape = (160, 160)
    white_x, white_y = rng.standard_normal(shape), rng.standard_normal(shape)
    m = np.ones(shape, bool)
    assert SS.effective_n(white_x, white_y, m) == pytest.approx(m.sum(), rel=0.1)
    sx = ndi.gaussian_filter(white_x, 6, mode="wrap"); sy = ndi.gaussian_filter(white_y, 6, mode="wrap")
    ne = SS.effective_n(sx, sy, m)
    assert ne < 0.02 * m.sum()                                      # smooth maps: far fewer independent samples
    # coverage of the n_eff interval for a slope between independent smooth maps (true slope 0)
    hits = 0
    for k in range(40):
        a = ndi.gaussian_filter(rng.standard_normal(shape), 6, mode="wrap")
        b = ndi.gaussian_filter(rng.standard_normal(shape), 6, mode="wrap")
        fit = SS.slope_ci_neff(a.ravel(), b.ravel(), SS.effective_n(a, b, m))
        hits += fit["ci"][0] <= 0 <= fit["ci"][1]
    assert hits >= 32                                               # ~95 % nominal; iid intervals give ~20 %


def test_effective_n_does_not_depend_on_sampling():
    from scipy import ndimage as ndi
    from fimi import spatial_stats as SS
    rng = np.random.default_rng(0)
    x = ndi.gaussian_filter(rng.standard_normal((240, 240)), 5, mode="wrap")
    y = ndi.gaussian_filter(rng.standard_normal((240, 240)), 5, mode="wrap")
    m = np.ones(x.shape, bool)
    assert SS.effective_n(x, y, m, stride=2) == pytest.approx(SS.effective_n(x, y, m), rel=0.05)


def test_fusion_lookup_gates_on_independent_check(tmp_path, monkeypatch):
    """A fusion benefit measured by one implementation only (brass: the independent check finds none)
    does not reach the planner as 'beneficial'."""
    import json
    res = lambda errs: [{"n": n, "time_s": 2.0 * n, "rms_nm": e} for n, e in errs]
    fused = res([(0, 10.0), (3, 4.8), (4, 4.3), (6, 4.0), (8, 3.8), (12, 3.6), (16, 3.7)])
    alone = res([(3, 5.7), (4, 5.5), (6, 5.0), (8, 4.9), (12, 4.5), (16, 4.4)])
    rec = {"results": {"uniform": fused}, "afm_only": {"uniform": alone}, "line_period_s": 2.0,
           "full_frame_time_s": 880.0, "error_definition": "x",
           "dominant_feature_excluded": {"results": {"uniform": fused}, "afm_only": {"uniform": alone}, "feature": "f"}}
    d = tmp_path / "task2"
    d.mkdir()
    (d / "summary.json").write_text(json.dumps({"q6_fusion": {"brass/main": rec, "polymer/fine": rec}}))
    monkeypatch.setattr(C, "OUT", d)
    fine = C.fusion_lookup("polymer", "fine")
    assert fine["benefit"]["beneficial"] and fine["benefit"]["median_ratio"] > 1.15
    brass = C.fusion_lookup("brass", "main")
    assert brass["benefit"]["median_ratio_task2"] > 1.15
    assert not brass["benefit"]["beneficial"] and "independent" in brass["benefit"]["note"]
