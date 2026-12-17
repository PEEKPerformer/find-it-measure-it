"""Synthetic tests for fimi.nn (tiny model, CPU, no sponsor data)."""
import json

import numpy as np
import pytest
import torch

from fimi import bsd, sim
from fimi.nn import features as FE
from fimi.nn import losses as L
from fimi.nn import metrics as MT
from fimi.nn.infer import integrate, load_checkpoint, predict, split_output
from fimi.nn.model import UNet

CFG = sim.load_config()


def _quads(rng, rotation=0.0, gains=None, offset=0.048, n=96):
    P = sim.sample_params(CFG, rng)
    P.update(rotation_deg=rotation, azimuth_deg={q: CFG["detector"]["azimuth_table_deg"][q] + rotation for q in bsd.QUADRANTS},
             emission_exponent=1.0, tilt_yield_power=0.0, extra_cos_power=0.0, common_directional=0.0, edge_brightening=0.0,
             offsets={q: offset for q in bsd.QUADRANTS}, amplitude=0.3, gains=gains or {q: 1.0 for q in bsd.QUADRANTS},
             snr=1e9, leak_w=[0, 0], psf_sigma_px=0.0, comp_blur_px=0.0, frame_start=False, quantum=0.0,
             fast_axis_ma=0.0, line_noise=0.0, common_noise_fraction=0.0,
             quadrant_noise_factor={q: 1.0 for q in bsd.QUADRANTS})
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    h = 0.03 * np.exp(-((xx - 40) ** 2 + (yy - 50) ** 2) / 150) - 0.02 * np.exp(-((xx - 70) ** 2 + (yy - 30) ** 2) / 80)
    eta = 1 + 0.1 * (xx > 60)
    sc = sim.Scene("t", 0.03, h, eta, np.zeros(h.shape, np.uint8), np.zeros(h.shape, np.int32), [])
    q, aux = sim.render_bsd(sc, P, CFG, rng)
    return q, P, aux, h


def test_inputs_are_invariant_to_quadrant_gains():
    rng = np.random.default_rng(0)
    q1, P, aux, _ = _quads(rng)
    q2, _, _, _ = _quads(np.random.default_rng(0), gains={"nw": 1.05, "ne": 0.93, "sw": 1.02, "se": 0.97})
    M = bsd.geometry_from_azimuths(P["azimuth_deg"]).M
    x1 = FE.prepare_inputs(q1, M, aux["K_nom"]); x2 = FE.prepare_inputs(q2, M, aux["K_nom"])
    assert np.abs(x1[:4] - x2[:4]).max() < 1e-4


def test_detector_rotation_is_absorbed_by_the_geometry():
    q0, P0, aux, h = _quads(np.random.default_rng(1), rotation=0.0)
    q1, P1, _, _ = _quads(np.random.default_rng(1), rotation=33.0)
    x0 = FE.prepare_inputs(q0, bsd.geometry_from_azimuths(P0["azimuth_deg"]).M, aux["K_nom"])
    x1 = FE.prepare_inputs(q1, bsd.geometry_from_azimuths(P1["azimuth_deg"]).M, aux["K_nom"])
    assert np.abs(x0[:2] - x1[:2]).max() < 0.02 * np.abs(x0[:2]).max()
    gy, gx = np.gradient(h, 0.03)
    assert np.corrcoef(x0[0].ravel(), gx.ravel())[0, 1] > 0.99


def test_nan_rows_marked_invalid_and_zeroed():
    q, P, aux, _ = _quads(np.random.default_rng(2))
    q[:, :3] = np.nan
    x = FE.prepare_inputs(q, bsd.geometry_from_azimuths(P["azimuth_deg"]).M, aux["K_nom"])
    assert np.isfinite(x).all() and (x[5, :3] == 0).all() and (x[5, 3:] == 1).all() and (x[:5, :3] == 0).all()


def test_unet_any_size_and_clamped_logvar():
    net = UNet(widths=(8, 16, 32), n_cause=4, bottleneck_dilations=(1,))
    y = net(torch.randn(2, 6, 70, 90))
    assert y.shape == (2, 8, 70, 90)
    assert float(y[:, 2:4].min()) >= -14 and float(y[:, 2:4].max()) <= 4


def test_torch_frankot_chellappa_matches_numpy():
    rng = np.random.default_rng(3)
    p, q = rng.normal(size=(2, 48, 64))
    h = L.fc_height(torch.tensor(p)[None], torch.tensor(q)[None]).numpy()[0]
    assert np.allclose(h, bsd.integrate_frankot_chellappa(p, q, 1, 1), atol=1e-4)


def test_nll_prefers_calibrated_variance():
    y = torch.randn(1, 2, 16, 16) * 0.1; mask = torch.ones(1, 16, 16)
    mu = torch.zeros_like(y)
    good = L.beta_nll(mu, torch.full_like(y, np.log(0.01)), y, mask, beta=0.0)
    bad = L.beta_nll(mu, torch.full_like(y, np.log(1.0)), y, mask, beta=0.0)
    assert good < bad


def test_holdout_score_recovers_gain():
    rng = np.random.default_rng(4)
    ref = sim.self_affine((96, 96), 0.03, 0.8, 0.5, 0.02, rng)
    yy, xx = np.mgrid[0:96, 0:96]
    pred = ref / 2.3 + 0.001 * xx
    r = MT.holdout_score(pred, ref, np.ones(ref.shape, bool), 0.03)
    assert np.allclose(r["gains"], 2.3, rtol=0.02) and r["rmse"] < 0.05 * ref.std()


def test_tiny_training_run_checkpoints_and_resumes(tmp_path):
    from fimi.nn.train import train
    cfg = {"name": "test", "sim_config": "configs/sim_default.json", "seed": 0,
           "model": {"widths": [8, 16, 32], "n_cause": 4, "bottleneck_dilations": [1]},
           "train": {"crop": 64, "batch_size": 2, "steps": 3, "lr": 1e-3, "min_lr": 1e-4, "weight_decay": 0.0,
                     "warmup_steps": 1, "grad_clip": 1.0, "num_workers": 0, "prefetch_factor": 2, "amp": "auto",
                     "max_minutes": 5, "ckpt_every": 2, "val_every": 3, "log_every": 1, "device": "cpu"},
           "loss": {"beta": 0.5, "height_weight": 0.1, "cause_weight": 0.1},
           "val": {"path": str(tmp_path / "val"), "n": 3, "size": 64, "seed": 1},
           "calibration": {"n_scenes": 2, "n_samples": 2},
           "out_dir": str(tmp_path / "run")}
    res = train(cfg, log=lambda s: None)
    assert res["step"] == 3 and (tmp_path / "run" / "best.pt").exists() and (tmp_path / "run" / "log.csv").exists()
    assert res["calibration"]["height_sd_inflation"] > 0
    cfg["train"]["steps"] = 5
    res2 = train(cfg, resume=True, log=lambda s: None)
    assert res2["step"] == 5
    model, c, ck = load_checkpoint(tmp_path / "run" / "best.pt")
    vs = json.loads((tmp_path / "val.json").read_text())
    x = np.load(tmp_path / "val.npz")["x"][0]
    pred = split_output(predict(model, x))
    assert pred["slope_x"].shape == (64, 64) and (pred["sigma_x"] > 0).all()
    out = integrate(pred, vs["metas"][0]["meta"]["pixel_um"], n_samples=2)
    assert out["height"].shape == (64, 64) and np.isfinite(out["height_sd"]).all()


def test_tiled_prediction_matches_whole_frame():
    torch.manual_seed(0)
    net = UNet(widths=(8, 16), n_cause=0, bottleneck_dilations=(1,)).eval()
    x = np.random.default_rng(5).normal(size=(6, 100, 120)).astype(np.float32)
    whole = predict(net, x, tile=512)
    tiled = predict(net, x, tile=64, overlap=24)
    inner = (slice(30, 70), slice(30, 90))
    assert np.abs(whole[:, inner[0], inner[1]] - tiled[:, inner[0], inner[1]]).mean() < 0.05 * np.abs(whole).mean() + 1e-3
