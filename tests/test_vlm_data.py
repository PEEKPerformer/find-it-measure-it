"""Synthetic tests of fimi.vlm_data: rendering, labeling rule, prompts, rule baseline (fast, no data)."""
import json
import math

import numpy as np
import pytest

from fimi import vlm_data as V


def _disc(n=200, r=12, cy=100, cx=100):
    yy, xx = np.mgrid[0:n, 0:n]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def _ev(**kw):
    base = dict(minor_um=1.0, major_um=1.0, pixel_um=0.03, slope_signal=0.0, slope_noise=0.01, se_topo=0.0,
                se_comp=0.0, se_noise=0.02, comp_intr=0.0, comp_thick=0.0, comp_topo=0.0, sum_noise=0.01,
                eds_intr=0.0, eds_noise=0.02, eds_res_um=0.45, afm_relief_nm=0.0, afm_bg_nm=0.5,
                afm_noise_nm=2.0, afm_px_um=0.045)
    base.update(kw)
    return V.FeatureEvidence(**base)


FAST = ("SE", "SUM", "SLOPES")


# ----------------------------------------------------------------------------- rendering

def test_render_shapes_order_and_size():
    rng = np.random.default_rng(0)
    m = _disc()
    ch = {k: rng.normal(size=m.shape) for k in ("AFM height", "SE", "BSD slope y", "BSD sum")}
    imgs, info = V.render_feature(ch, m, 0.03)
    assert [l for l, _ in imgs] == ["SE", "BSD sum", "BSD slope y", "AFM height"]
    for _, a in imgs:
        assert a.shape == (V.OUT_PX, V.OUT_PX) and a.dtype == np.uint8
    assert V.OUT_PX % 32 == 0 and V.OUT_PX != 224
    assert info["side_px"] == V.MIN_CROP_PX            # 24 px disc * 2.5 = 60 < 64
    assert math.isclose(info["fov_um"], V.MIN_CROP_PX * 0.03)


def test_render_invariant_to_gain_and_offset():
    rng = np.random.default_rng(1)
    m = _disc()
    a = rng.normal(size=m.shape) + 5 * m
    i1, _ = V.render_feature({"SE": a}, m, 0.03)
    i2, _ = V.render_feature({"SE": 3.0 * a + 7.0}, m, 0.03)
    assert np.abs(i1[0][1].astype(int) - i2[0][1].astype(int)).max() <= 1


def test_noise_floor_keeps_pure_noise_low_contrast():
    rng = np.random.default_rng(2)
    m = _disc()
    noise_only, _ = V.render_feature({"BSD sum": rng.normal(size=m.shape)}, m, 0.03)
    feat, _ = V.render_feature({"BSD sum": rng.normal(size=m.shape) - 40 * m}, m, 0.03)
    sd_noise = noise_only[0][1].std()
    assert sd_noise < 40                                # noise spans < 1/3 of the gray range
    assert feat[0][1].min() == 0                        # a 40-sigma feature saturates


def test_crop_box_centered_and_capped():
    r0, c0, side = V.crop_box((100, 140, 50, 60), (512, 512))
    assert side == 100 and abs((r0 + side / 2) - 120) <= 1 and abs((c0 + side / 2) - 55) <= 1
    _, _, side = V.crop_box((0, 500, 0, 500), (512, 512))
    assert side == 512


def test_noise_sigma_white():
    rng = np.random.default_rng(3)
    a = rng.normal(0, 0.7, (300, 300))
    assert abs(V.noise_sigma(a) - 0.7) < 0.03


def test_mask_geometry_matches_features_module():
    pytest.importorskip("pandas")
    from fimi import features as F
    m = np.zeros((80, 80), bool)
    m[20:30, 10:60] = True
    g1 = V.mask_geometry(m, 0.05)
    g2 = F._geometry(np.flatnonzero(m), m.shape, 0.05)
    for k in ("area_um2", "equiv_diam_um", "major_um", "minor_um", "elongation"):
        assert math.isclose(g1[k], g2[k], rel_tol=1e-9)


def test_upsample_coarse_preserves_block_values():
    c = np.arange(16.0).reshape(4, 4)
    up = V.upsample_coarse(c, 8, (32, 32))
    assert up.shape == (32, 32)
    assert math.isclose(up[3:5, 3:5].mean(), c[0, 0], abs_tol=0.3)


# ----------------------------------------------------------------------------- labeling rule

def test_topography_high_when_composition_tested_absent():
    lab = V.label_feature(_ev(slope_signal=0.1), FAST)             # 10 sigma, in band, flat sum
    assert lab["contrast_cause"] == "topography" and lab["confidence"] == "high"
    assert lab["next_measurement"] == "none_needed"
    assert any(e.startswith("BSD slope x/y") for e in lab["evidence"])


def test_composition_needs_a_sum_or_eds_channel():
    ev = _ev(comp_intr=-0.1, se_comp=-0.2)                          # flat, 10-sigma darker
    assert V.label_feature(ev, FAST)["contrast_cause"] == "composition"
    # SE alone never establishes composition, however strong its contrast
    assert V.label_feature(ev, ("SE",))["contrast_cause"] == "undetermined"
    assert V.label_feature(ev, ("SE", "SLOPES"))["contrast_cause"] == "undetermined"


def test_film_thickness_confound_is_not_composition():
    ev = _ev(comp_intr=-0.01, comp_thick=-0.08, slope_signal=0.04)  # sum dark because the film is thick
    lab = V.label_feature(ev, FAST)
    assert lab["contrast_cause"] == "topography" and lab["confounded"] and lab["confidence"] == "medium"
    assert any("film thickness" in e for e in lab["evidence"])
    assert lab["next_measurement"] == "afm_scan"
    lab = V.label_feature(_ev(comp_intr=-0.01, comp_thick=-0.08, slope_signal=0.005), FAST)
    assert lab["contrast_cause"] == "undetermined" and lab["next_measurement"] == "afm_scan"


def test_shadowing_confound_keeps_topography_single_cause_medium():
    ev = _ev(slope_signal=0.2, comp_intr=-0.05, comp_topo=-0.3)     # deep pit: dark floor hidden by shadow
    lab = V.label_feature(ev, FAST)
    assert lab["contrast_cause"] == "topography" and lab["confidence"] == "medium"
    assert lab["next_measurement"] in ("eds_point", "eds_map")


def test_size_band_raises_the_relief_margin():
    small = dict(minor_um=0.1, major_um=0.1)
    assert V.label_feature(_ev(slope_signal=0.045, **small), FAST)["contrast_cause"] == "undetermined"
    assert V.label_feature(_ev(slope_signal=0.045), FAST)["contrast_cause"] == "topography"
    assert V.label_feature(_ev(slope_signal=0.07, **small), FAST)["contrast_cause"] == "topography"
    big = dict(minor_um=12.0, major_um=20.0)
    assert V.label_feature(_ev(slope_signal=0.045, **big), FAST)["contrast_cause"] == "undetermined"


def test_se_only_topography_is_weak_and_low():
    lab = V.label_feature(_ev(se_topo=0.3, slope_signal=0.5), ("SE",))
    assert lab["contrast_cause"] == "topography" and lab["confidence"] == "low"
    assert V.label_feature(_ev(se_topo=0.05), ("SE",))["contrast_cause"] == "undetermined"


def test_eds_establishes_composition_for_the_wire_case():
    ev = _ev(eds_intr=0.2, minor_um=2.0, major_um=3.0)
    lab = V.label_feature(ev, ("SE", "EDS"))
    assert lab["contrast_cause"] == "composition"
    tiny = _ev(eds_intr=0.03, minor_um=0.2, major_um=0.2)
    lab = V.label_feature(tiny, ("SE", "EDS"))
    assert lab["contrast_cause"] == "undetermined"
    assert any("EDS resolution" in e for e in lab["evidence"])


def test_both_and_afm():
    ev = _ev(slope_signal=0.08, comp_intr=0.12, afm_relief_nm=40.0)
    assert V.label_feature(ev, FAST)["contrast_cause"] == "both"
    lab = V.label_feature(_ev(afm_relief_nm=30.0, minor_um=0.15, major_um=0.15), ("SE", "SUM", "AFM"))
    assert lab["contrast_cause"] == "topography"
    assert V.label_feature(_ev(afm_relief_nm=30.0, minor_um=0.15, major_um=0.15), FAST)["contrast_cause"] == "undetermined"


def test_outputs_always_in_enumerations():
    rng = np.random.default_rng(4)
    for _ in range(300):
        ev = _ev(minor_um=float(np.exp(rng.uniform(-3, 2.5))), slope_signal=float(rng.exponential(0.03)),
                 comp_intr=float(rng.normal(0, 0.04)), comp_thick=float(rng.normal(0, 0.02)),
                 comp_topo=float(rng.normal(0, 0.02)), se_topo=float(rng.exponential(0.05)),
                 eds_intr=float(rng.normal(0, 0.05)), afm_relief_nm=float(rng.normal(0, 10)))
        groups = V.SUBSETS[list(V.SUBSETS)[rng.integers(len(V.SUBSETS))]][0]
        lab = V.label_feature(ev, groups)
        assert lab["contrast_cause"] in V.CLASSES and lab["confidence"] in V.CONFIDENCES
        assert lab["next_measurement"] in V.NEXT_MEASUREMENTS
        assert 1 <= len(lab["evidence"]) <= 4
        if lab["contrast_cause"] == "undetermined":
            assert lab["confidence"] == "low"
        obj = json.loads(V.answer_json(lab))
        assert list(obj) == ["contrast_cause", "confidence", "evidence", "next_measurement"]


# ----------------------------------------------------------------------------- prompt

def test_question_names_present_and_missing_channels():
    geo = {"elongation": 1.2, "equiv_diam_um": 0.5, "minor_um": 0.4, "major_um": 0.6}
    labels = V.labels_for_groups(("SE", "EDS"))
    leads = set()
    for k in range(40):
        q = V.build_question(labels, "polished metal alloy", 3.0, geo, np.random.default_rng(k))
        first, chan_line, lead, fmt = q.split("\n")
        assert "SE, EDS" in chan_line and "BSD sum" in chan_line and "AFM height" in chan_line
        assert "0.5 um" in first and fmt == V.FORMAT
        leads.add(lead)
    assert len(leads) >= 5
    q1 = V.build_question(labels, "x", 1.0, geo, V.stable_rng("brass_main_0001"))
    q2 = V.build_question(labels, "x", 1.0, geo, V.stable_rng("brass_main_0001"))
    assert q1 == q2


# ----------------------------------------------------------------------------- simulated-scene evidence

def _truth(height, eta, film_eta=None, **kw):
    z = np.zeros_like(height)
    base = dict(pixel_um=0.03, height=height, eta_intr=eta, film_eta=z if film_eta is None else film_eta,
                topo_sum=z, se_topo=np.ones_like(height), se_full=np.ones_like(height), eds_intr=None,
                psf_px=1.0, comp_blur_px=0.5, K_true=0.4, slope_noise_px=0.01, sum_noise_px=0.01,
                se_noise_px=0.02, eds_noise=0.02, eds_px_um=0.45, eds_res_um=0.45, afm_noise_nm=2.0,
                afm_px_um=0.045)
    base.update(kw)
    return V.SimTruth(**base)


def test_sim_evidence_separates_relief_from_material():
    m = _disc(r=20)
    crop = V.crop_box(V.mask_geometry(m, 0.03)["bbox"], m.shape)
    flat_dark = V.sim_feature_evidence(_truth(np.zeros(m.shape), 1 - 0.2 * m), m, crop)
    assert flat_dark.comp_intr < -0.15 and flat_dark.slope_signal == 0.0
    from scipy import ndimage as ndi
    bump = ndi.gaussian_filter(m.astype(float), 3) * 0.05           # 50 nm raised disc
    raised = V.sim_feature_evidence(_truth(bump, np.ones(m.shape)), m, crop)
    assert raised.slope_signal > 0.05 and abs(raised.comp_intr) < 1e-9
    assert raised.afm_relief_nm > 40
    assert V.label_feature(raised, FAST)["contrast_cause"] == "topography"
    assert V.label_feature(flat_dark, FAST)["contrast_cause"] == "composition"


def test_film_coefficient_recovers_thickness_term():
    from fimi import sim
    cfg = sim.load_config()
    rng = np.random.default_rng(11)
    sc = sim.make_scene("polymer", 192, 0.04, cfg, rng)
    k = V.film_coefficient(sc)
    film_eta = -k * (sc.film - np.median(sc.film))
    eta_intr = sc.eta - film_eta
    # mounds and dimples carry no intrinsic eta: after removing the film term they sit at 1
    ids = [f["id"] for f in sc.features if f["type"] in ("mound", "dimple")]
    bg = sc.feature_id == 0
    assert abs(np.median(eta_intr[bg]) - 1) < 1e-3
    for i in ids:
        assert abs(np.median(eta_intr[sc.feature_id == i]) - 1) < 2e-3


# ----------------------------------------------------------------------------- rule baseline

def test_measured_stats_and_rule():
    rng = np.random.default_rng(5)
    m = _disc(r=15)
    yy, xx = np.mgrid[0:200, 0:200]
    h = np.exp(-((yy - 100) ** 2 + (xx - 100) ** 2) / (2 * 8.0 ** 2))
    sy, sx = np.gradient(h)
    ch = {"BSD sum": rng.normal(0, 0.01, m.shape), "BSD slope x": sx + rng.normal(0, 0.005, m.shape),
          "BSD slope y": sy + rng.normal(0, 0.005, m.shape)}
    imgs, info = V.render_feature(ch, m, 0.03, return_crops=True)
    st = V.measured_stats(info["crops"], info["mask_crop"], info["f"], info["sigma_display"])
    assert st["slope_z"] > 5 and abs(st["sum_z"]) < 3
    thr = {"t": 3.0, "c": 3.0, "r": 1.0, "e": 3.0}
    assert V.rule_predict(st, thr) == "topography"
    ch2 = {"BSD sum": rng.normal(0, 0.01, m.shape) - 0.1 * m}
    imgs, info = V.render_feature(ch2, m, 0.03, return_crops=True)
    st2 = V.measured_stats(info["crops"], info["mask_crop"], info["f"], info["sigma_display"])
    assert st2["sum_z"] < -5 and V.rule_predict(st2, thr) == "composition"


def test_sim_and_real_scripts_share_the_renderer():
    """Both dataset builders must render through vlm_data.render_feature and nothing else."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "scripts" / "vlm"
    for name in ("make_sim_vlm_data.py", "make_real_vlm_data.py"):
        src = (root / name).read_text()
        assert src.count("V.render_feature(") == 1, name
        assert "V.build_question(" in src and "Image.fromarray(arr)" in src, name
        assert "to_uint8" not in src and "resample(" not in src, name


# ----------------------------------------------------------------------------- simulator v2 (round two)

def _v2_cfg(**v2):
    from fimi import sim
    from pathlib import Path
    cfg = sim.load_config(Path(__file__).resolve().parents[1] / "configs" / "sim_v2.json")
    for key, val in v2.items():
        d = cfg["v2"]
        *path, last = key.split(".")
        for k in path:
            d = d[k]
        d[last] = val
    return cfg


def _quiet_polymer(cfg):
    """Polymer scene with tall particles only, no intrinsic contrast anywhere (eta_intr must stay 1)."""
    p = cfg["scene"]["polymer"]
    p.update({"domains_per_um2": 0.0, "dimples_per_um2": 0.0, "mound_probability": 0.0,
              "tall_particles_per_um2": 0.03, "tall_particle_eta_contrast": [0.0, 0.0],
              "film_eta_per_um": [1.5, 1.5]})
    return cfg


def test_v2_film_coefficient_is_the_stored_gauge():
    from fimi import sim
    cfg = _quiet_polymer(_v2_cfg(**{"long_wave.probability": 1.0, "long_wave.step_probability": 1.0}))
    sc = sim.make_scene("polymer", 160, 0.04, cfg, np.random.default_rng(3))
    assert sc.film_k == 1.5 and V.film_coefficient_v2(sc) == 1.5
    met = sim.make_scene("metal", 96, 0.04, cfg, np.random.default_rng(3))
    assert V.film_coefficient_v2(met) == 0.0


def test_v2_tall_particles_and_long_waves_darken_through_film_not_material():
    """v2: tall polymer particles and long-wavelength relief are film. Their darkening must land in
    film_eta (a confound), and eta_intr must stay flat when no feature has intrinsic contrast."""
    from fimi import sim
    cfg = _quiet_polymer(_v2_cfg(**{"long_wave.probability": 1.0, "long_wave.step_probability": 1.0}))
    S = V.simulate_for_vlm(np.random.default_rng(21), cfg, "polymer", n=160)
    sc, T = S["scene"], S["truth"]
    tall = [f for f in sc.features if f["type"] == "tall_particle"]
    assert tall, "scene without tall particles"
    assert np.ptp(T.eta_intr) < 1e-9                                  # all darkening attributed to film
    for f in tall:
        m = sc.feature_id == f["id"]
        assert np.median(T.film_eta[m]) < np.median(T.film_eta[sc.feature_id == 0])
    assert T.extra["sim"] == "v2" and T.extra["k_film"] == 1.5
    # v1 on the same seed: particles are not film, so neither map darkens them
    cfg1 = _quiet_polymer(sim.load_config())
    S1 = V.simulate_for_vlm(np.random.default_rng(21), cfg1, "polymer", n=160)
    assert "sim" not in S1["truth"].extra
    m = S1["scene"].feature_id == next(f["id"] for f in S1["scene"].features if f["type"] == "tall_particle")
    assert abs(np.median(S1["scene"].eta[m]) - np.median(S1["scene"].eta[S1["scene"].feature_id == 0])) < 0.02


def test_v2_relief_darkening_is_counted_as_a_relief_confound(monkeypatch):
    """Relief darkening (v2 term 3) lowers the BSD sum of a pure relief feature. The labeling rule
    must see it in the topographic sum term c_T, never in the intrinsic composition c_I."""
    from fimi import sim
    from scipy import ndimage as ndi
    n, p = 160, 0.03

    def pit_scene(kind, n_, p_, cfg, rng, ny=None):
        yy, xx = np.mgrid[0:n, 0:n]
        prof = np.exp(-((yy - 80.0) ** 2 + (xx - 80.0) ** 2) / (2 * 4.0 ** 2))
        h = -0.15 * prof                                            # 150 nm deep, 0.12 um sigma pit
        fid = (prof > 0.3).astype(np.int32)
        cause = fid.astype(np.uint8)
        feats = [{"id": 1, "type": "pit", "cause": "topography"}]
        return sim.Scene("metal", p_, h, np.ones((n, n)), cause, fid, feats, np.zeros((n, n)))

    def run(strength):
        cfg = _v2_cfg()
        cfg["scene"]["pixel_um"] = [p, p]
        cfg["signal"]["snr"] = [1e4, 1e4]
        monkeypatch.setattr(sim, "make_scene", pit_scene)
        monkeypatch.setattr(sim, "sample_v2_params", lambda c, r: {"relief_strength": strength, "relief_range_um": 0.1,
                                                                    "comp_quad_w": 0.0, "seed": 1})
        S = V.simulate_for_vlm(np.random.default_rng(4), cfg, "metal", n=n)
        mask = S["scene"].feature_id == 1
        crop = V.crop_box(V.mask_geometry(mask, p)["bbox"], mask.shape)
        return V.sim_feature_evidence(S["truth"], mask, crop)

    off, on = run(0.0), run(1.2)
    assert abs(on.comp_intr) < 1e-9 and abs(off.comp_intr) < 1e-9
    assert on.comp_topo < off.comp_topo - 0.01                        # darker, and booked as relief
    lab = V.label_feature(on, ("SE", "SUM"))
    assert lab["contrast_cause"] != "composition" and lab["confounded"] and lab["confound_by"] == "relief"
    assert any("explained by relief" in e for e in lab["evidence"])


def test_v2_broad_step_is_a_topographic_candidate():
    from fimi import sim
    cfg = _v2_cfg(**{"long_wave.probability": 0.0, "long_wave.step_probability": 1.0,
                     "long_wave.step_height_nm": [150.0, 150.0], "long_wave.step_width_um": [0.3, 0.3]})
    sc = sim.make_scene("rough", 192, 0.05, cfg, np.random.default_rng(8))
    steps = [f for f in sc.features if f["type"] == "broad_step"]
    assert len(steps) == 1 and steps[0]["cause"] == "topography"
    cands = V.scene_candidates(sc, np.random.default_rng(0), 0, 0)
    assert [c["sim_cause"] for c in cands if c["type"] == "broad_step"] == ["topography"]
