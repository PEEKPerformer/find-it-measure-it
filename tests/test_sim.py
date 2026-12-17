"""Synthetic tests for fimi.sim (no sponsor data). Conventions as in fimi.bsd: x = column (right),
y = row (down), azimuths CCW from +x with image-up positive, facets tilted toward a quadrant's
azimuth are brighter in it."""
import json

import numpy as np
import pytest

from fimi import bsd, sim

CFG = sim.load_config()


def _quiet_params(rng, **kw):
    """Parameters with every nuisance switched off (for exact forward-model checks)."""
    P = sim.sample_params(CFG, rng)
    P.update(rotation_deg=0.0, azimuth_deg=dict(CFG["detector"]["azimuth_table_deg"]), working_distance_mm=15.9,
             r_in_mm=3.0, r_out_mm=9.35, detector_height_mm=13.1, emission_exponent=1.0, tilt_yield_power=0.0,
             extra_cos_power=0.0, common_directional=0.0, edge_brightening=0.0, offsets={q: 0.048 for q in bsd.QUADRANTS},
             amplitude=0.5, gains={q: 1.0 for q in bsd.QUADRANTS}, snr=1e9, common_noise_fraction=0.0, fast_axis_ma=0.0,
             line_noise=0.0, psf_sigma_px=0.0, quadrant_noise_factor={q: 1.0 for q in bsd.QUADRANTS}, comp_blur_px=0.0, leak_w=[0.0, 0.0], frame_start=False, quantum=0.0,
             azimuth_estimate_error_deg={q: 0.0 for q in bsd.QUADRANTS})
    P.update(kw)
    return P


def _scene(h, p=0.03, eta=None):
    n = h.shape
    return sim.Scene("test", p, h, np.ones(n) if eta is None else eta, np.zeros(n, np.uint8), np.zeros(n, np.int32), [])


def _bump(n=96, sigma=10.0, amp=0.03):
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    return amp * np.exp(-((xx - n / 2) ** 2 + (yy - n / 2) ** 2) / (2 * sigma ** 2))


def test_config_is_plain_numbers_without_data_paths():
    txt = json.dumps(CFG)
    assert "data/" not in txt and "data\\" not in txt
    for kind in sim.SCENE_KINDS:
        assert kind in CFG["scene"]["mix"]


def test_small_slope_sensitivity_matches_lambertian_prior():
    az = CFG["detector"]["azimuth_table_deg"]
    lut = sim.response_lut(az, 3.0, 9.35, 13.14, 1.0)
    assert lut["K"] == pytest.approx(bsd.detector_slope_sensitivity(3.0, 9.35, 13.14), rel=0.02)


def test_response_saturates_at_steep_slopes():
    az = CFG["detector"]["azimuth_table_deg"]
    D, W, _ = sim._directions(az, 3.0, 9.35, 13.1, 8, 10)
    u = bsd._azimuth_vec(az["nw"])
    g = np.array([0.05, 0.5, 2.0, 5.0])
    R = sim._response(-g * u[0], -g * u[1], D, W, 1.0)[0]      # facet tilted toward nw
    lin = 1 + 0.435 * g
    assert R[0] == pytest.approx(lin[0], rel=0.01)
    assert R[-1] < 0.6 * lin[-1] and np.all(np.diff(R[1:]) < np.diff(lin[1:]))


def test_flat_surface_balanced_and_noise_level():
    rng = np.random.default_rng(0)
    h = np.zeros((128, 128))
    q, aux = sim.render_bsd(_scene(h), _quiet_params(rng), CFG, rng)
    assert np.allclose(q, 0.048 + 0.5, atol=1e-6)
    P = _quiet_params(rng, snr=50.0, shot_fraction=1.0)
    q, _ = sim.render_bsd(_scene(h), P, CFG, rng)
    sig = np.std(q[0])
    assert sig == pytest.approx(0.5 / 50, rel=0.05)


def test_polarity_and_linear_recovery_match_bsd_convention():
    rng = np.random.default_rng(1)
    h = _bump()
    P = _quiet_params(rng)
    q, aux = sim.render_bsd(_scene(h), P, CFG, rng)
    i = {n: k for k, n in enumerate(bsd.QUADRANTS)}
    # vendor table: nw at 45 deg (up-right). The bump's upper-right flank faces nw.
    assert q[i["nw"]][38, 58] > q[i["ne"]][38, 58]
    geo = bsd.geometry_from_azimuths(P["azimuth_deg"], "custom")
    sx, sy = bsd.slopes_from_quadrants(q.astype(float), geo, gain=1 / aux["K_true"], offset=0.048)
    gy, gx = np.gradient(h, 0.03)
    assert np.corrcoef(sx.ravel(), gx.ravel())[0, 1] > 0.995
    assert np.std(sx) == pytest.approx(np.std(gx), rel=0.05)


def test_shadowing_only_behind_steep_walls():
    n, p = 96, 0.03
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - n / 2, yy - n / 2) * p
    steep = np.where(r < 0.6, -0.5, 0.0)
    steep = np.asarray(sim.ndi.gaussian_filter(steep, 0.7))
    gentle = -0.05 * np.exp(-(r / 0.6) ** 2)
    az = CFG["detector"]["azimuth_table_deg"]
    a = (12.9, 35.5)
    assert sim.shadow_visibility(gentle, p, az, a).min() == 1.0
    V = sim.shadow_visibility(steep, p, az, a)
    assert V.min() < 0.5
    # nw looks up-right (azimuth 45): floor pixels just below the up-right wall cannot see it,
    # floor pixels far from that wall (lower left) can
    i = bsd.QUADRANTS.index("nw")
    assert V[i][n // 2 - 12, n // 2 + 12] < 0.5 < V[i][n // 2 + 12, n // 2 - 12]


def test_leak_gives_contrast_proportional_slope_and_none_without():
    rng = np.random.default_rng(2)
    n = 128
    eta = np.ones((n, n)); eta[:, n // 2:] = 1.2
    h = np.zeros((n, n))
    for w, expect in (([0.0, 0.0], 0.0), ([0.2, 0.0], 0.2)):
        P = _quiet_params(rng, leak_w=w)
        q, aux = sim.render_bsd(_scene(h, eta=eta), P, CFG, rng)
        geo = bsd.geometry_from_azimuths(P["azimuth_deg"], "custom")
        qm = bsd.quadrant_model(q.astype(float), 0.048)
        sx, sy = bsd.slopes_from_quadrants(qm, geo, gain=1 / aux["K_true"])
        c = qm.contrast
        d_sx = sx[:, n // 2 + 10:].mean() - sx[:, : n // 2 - 10].mean()
        d_c = c[:, n // 2 + 10:].mean() - c[:, : n // 2 - 10].mean()
        assert d_sx / d_c == pytest.approx(expect, abs=0.01)
        assert abs(sy).max() < 1e-3


def test_frame_start_rows_are_nan_and_spiky():
    rng = np.random.default_rng(3)
    P = _quiet_params(rng, frame_start=True, fs_nan_rows=4, fs_amplitude=0.05, fs_decay_rows=5.0, fs_spikes=3, snr=200.0)
    q, _ = sim.render_bsd(_scene(np.zeros((64, 64))), P, CFG, rng)
    assert np.isnan(q[:, :4]).all() and np.isfinite(q[:, 4:]).all()
    assert np.nanmean(q[:, 5]) > np.nanmean(q[:, 40]) + 0.01


@pytest.mark.parametrize("kind", sim.SCENE_KINDS)
def test_scene_generators_return_consistent_truth(kind):
    rng = np.random.default_rng(4)
    s = sim.make_scene(kind, 160, 0.035, CFG, rng)
    assert s.height.shape == s.eta.shape == s.cause.shape == s.feature_id.shape == (160, 160)
    assert np.isfinite(s.height).all() and s.cause.max() <= 3
    for f in s.features:
        r0, c0, r1, c1 = f["bbox"]
        assert 0 <= r0 < r1 <= 160 and 0 <= c0 < c1 <= 160
        assert f["cause"] in ("topography", "composition", "both", "background")
        if f["cause"] in ("composition", "both"):
            assert abs(f["comp_contrast"]) >= sim.ETA_MIN
        if f["cause"] in ("topography", "both"):
            assert abs(f["height_nm"]) >= sim.RELIEF_MIN_NM
    visible = [(s.feature_id == f["id"]).any() for f in s.features]
    assert not s.features or np.mean(visible) >= 0.6          # overlapping (coalescing) features hide some


def test_simulate_is_deterministic_and_complete():
    a = sim.simulate(np.random.default_rng(5), 96, cfg=CFG, kind="metal", with_se=True, with_eds=True, with_afm=True)
    b = sim.simulate(np.random.default_rng(5), 96, cfg=CFG, kind="metal", with_se=True, with_eds=True, with_afm=True)
    assert np.array_equal(a["quadrants"], b["quadrants"], equal_nan=True)
    assert a["quadrants"].shape == (4, 96, 96) and a["se"].shape == (96, 96)
    assert a["afm"]["height"].shape == (96, 96) and "B" in a["eds"]
    assert 0.6 < a["params"]["K_true"] / a["meta"]["K_nom"] < 1.6


def test_afm_simulation_is_tip_limited_in_narrow_trenches():
    rng = np.random.default_rng(6)
    n, p = 64, 0.02
    h = np.zeros((n, n)); h[:, 31:33] = -0.05          # 40 nm wide, 50 nm deep trench
    A = sim.sample_aux_params(CFG, rng)["afm"]
    A.update(tip_half_angle_deg=35.0, tip_radius_nm=10.0, afm_pixel_um=0.02, feedback_tau_px=0.0, parachute_slope=100.0,
             noise_nm=0.3, line_offset_nm=0.0, transient_nm=0.0, bow_nm=0.0)
    out = sim.simulate_afm(_scene(h, p), A, rng)
    depth = np.median(out["height"][:, 5:20]) - np.median(out["height"][:, 31:33])
    assert 0.0 < depth < 0.045
