"""Simulator v2 (configs/sim_v2.json): the v1 configs stay bit-identical, and each v2 term does what
its docstring says. Synthetic only."""
import json

import numpy as np
import pytest

from fimi import bsd, sim

from sim_reference import CONFIGS, REF, fingerprints

V1 = sim.load_config("configs/sim_full.json")
V2 = sim.load_config("configs/sim_v2.json")


def _with_v2(**over):
    """sim_v2 config with every v2 term off except the dotted overrides given."""
    cfg = json.loads(json.dumps(V2))
    v = cfg["v2"]
    v["long_wave"]["probability"] = 0.0; v["long_wave"]["step_probability"] = 0.0
    v["relief_darkening"]["probability"] = 0.0
    v["comp_quadrupole"]["magnitude"] = 0.0
    v["charging"]["amplitude"] = 0.0
    v["gain_field"]["probability"] = 0.0
    v["line_artifacts"]["probability"] = 0.0
    for k, val in over.items():
        d = v
        *path, last = k.split(".")
        for p in path:
            d = d[p]
        d[last] = val
    return cfg


def test_v1_configs_are_bit_identical_to_the_pre_v2_simulator():
    ref = json.loads(REF.read_text())
    now = fingerprints()
    assert set(ref) == set(now)
    bad = [k for k in ref if ref[k] != now[k]]
    assert not bad, f"v1 outputs changed: {bad}"
    assert all(c in "".join(ref) for c in CONFIGS)


def test_v1_configs_have_no_v2_block():
    for c in CONFIGS:
        assert "v2" not in sim.load_config(c)
    assert "v2" in V2


def test_v2_draws_do_not_shift_the_v1_stream():
    """With every v2 term off, a v2 metal scene and its quadrant noise equal the v1 ones of the same
    seed (v2 numbers come from spawned child generators)."""
    cfg = _with_v2()
    a = sim.simulate(np.random.default_rng(3), 96, cfg=V1, kind="metal")
    b = sim.simulate(np.random.default_rng(3), 96, cfg=cfg, kind="metal")
    assert np.array_equal(a["truth"]["height"], b["truth"]["height"])
    assert np.array_equal(np.nan_to_num(a["quadrants"]), np.nan_to_num(b["quadrants"]))


def test_relief_darkening_darkens_the_sum_where_relief_is_small_and_steep():
    off = _with_v2()
    on = _with_v2(**{"relief_darkening.probability": 1.0, "relief_darkening.strength": 2.0, "relief_darkening.range_um": 0.2})
    a = sim.simulate(np.random.default_rng(5), 128, cfg=off, kind="metal")
    b = sim.simulate(np.random.default_rng(5), 128, cfg=on, kind="metal")
    assert np.array_equal(a["truth"]["height"], b["truth"]["height"])
    ca, cb = (bsd.quadrant_model(o["quadrants"].astype(float)).modes["common"] for o in (a, b))
    gy, gx = np.gradient(a["truth"]["height"], a["meta"]["pixel_um"])
    steep = np.hypot(gx, gy) > np.quantile(np.hypot(gx, gy), 0.95)
    assert (cb - ca)[steep].mean() < (cb - ca)[~steep].mean() - 0.005


def test_charging_bias_is_curl_only():
    cfg = _with_v2(**{"charging.amplitude": 0.05, "charging.scale_um": 3.0, "charging.probability": 1.0})
    P = sim.sample_params(cfg, np.random.default_rng(0))
    P.update(snr=1e6, leak_w=[0.0, 0.0], psf_sigma_px=0.0, frame_start=False)
    n, p = 160, 0.05
    sc = sim.Scene("rough", p, np.zeros((n, n)), np.ones((n, n)), np.zeros((n, n), np.uint8), np.zeros((n, n), np.int32), [])
    q, aux = sim.render_bsd(sc, P, cfg, np.random.default_rng(1))
    g = bsd.geometry_from_azimuths(P["azimuth_deg"], "custom")
    from fimi.nn.features import prepare_inputs
    x = prepare_inputs(q, g.M, aux["K_nom"])
    cb = bsd.curl_fraction_bands(x[0].astype(float), x[1].astype(float), p, [1e9, 0.5])
    assert cb[0]["curl_fraction"] > 0.8


def test_gain_field_and_line_artifacts_leave_the_truth_unchanged():
    cfg = _with_v2(**{"gain_field.probability": 1.0, "gain_field.amplitude": 0.01, "line_artifacts.probability": 1.0,
                      "line_artifacts.row_offset_sigma": 0.5, "line_artifacts.glitch_row_fraction": 0.02})
    a = sim.simulate(np.random.default_rng(9), 96, cfg=_with_v2(), kind="rough")
    b = sim.simulate(np.random.default_rng(9), 96, cfg=cfg, kind="rough")
    assert np.array_equal(a["truth"]["height"], b["truth"]["height"])
    assert not np.array_equal(np.nan_to_num(a["quadrants"]), np.nan_to_num(b["quadrants"]))


def test_tall_polymer_particles_follow_the_film_gauge():
    cfg = _with_v2()
    cfg["scene"]["polymer"]["tall_particles_per_um2"] = [0.05, 0.05]
    sc = sim.make_scene("polymer", 160, 0.04, cfg, np.random.default_rng(2))
    tall = [f for f in sc.features if f["type"] == "tall_particle"]
    assert tall and sc.film_k > 0
    f = max(tall, key=lambda f: f["height_nm"])
    m = sc.feature_id == f["id"]
    film_eta = -sc.film_k * (sc.film - np.median(sc.film))
    assert np.corrcoef(film_eta[m], sc.eta[m])[0, 1] > 0.5 or np.ptp(sc.eta[m]) < 1e-9
    assert f["cause"] in ("topography", "both")
    # the VLM decomposition recovers the gauge from background pixels
    from fimi.vlm_data import film_coefficient
    assert film_coefficient(sc) == pytest.approx(sc.film_k, rel=0.05)


def test_long_wave_relief_adds_a_feature_wider_than_8_um():
    cfg = _with_v2(**{"long_wave.probability": 1.0, "long_wave.step_probability": 1.0})
    sc = sim.make_scene("metal", 320, 0.04, cfg, np.random.default_rng(4))
    steps = [f for f in sc.features if f["type"] == "broad_step"]
    assert steps
    r0, c0, r1, c1 = steps[0]["bbox"]
    assert max(r1 - r0, c1 - c0) * 0.04 > 8.0
    base = sim.make_scene("metal", 320, 0.04, _with_v2(), np.random.default_rng(4))
    assert np.ptp(sc.height - base.height) > 0.015


@pytest.mark.parametrize("preset", ["brass_main", "polymer_fine", "polymer_broad"])
def test_v2_presets_and_training_draws_run(preset):
    o = sim.simulate(np.random.default_rng(1), 160, cfg=V2, preset=preset)
    assert np.isfinite(o["quadrants"][:, 10:]).all() and "v2" in o["params"]
    for k in range(5):
        o = sim.simulate(np.random.default_rng([k, 8]), 96, cfg=V2)
        assert np.isfinite(o["quadrants"][:, 10:]).mean() > 0.95
