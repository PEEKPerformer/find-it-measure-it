"""Tests of the optional training features added for the overnight sweep (CPU, tiny, synthetic only):
time-budgeted cosine, float16 export, band-weighted spectral height loss, auxiliary composition head,
and backward compatibility with existing configs and checkpoints."""
import copy
import csv
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from fimi import sim
from fimi.nn import data as D
from fimi.nn import losses as L
from fimi.nn.infer import load_checkpoint, predict
from fimi.nn.model import UNet, build_model
from fimi.nn.train import _lr

ROOT = Path(__file__).resolve().parents[1]


def _tiny_cfg(tmp_path, **train):
    cfg = {"name": "test", "sim_config": "configs/sim_default.json", "seed": 0,
           "model": {"widths": [8, 16, 32], "n_cause": 4, "bottleneck_dilations": [1]},
           "train": {"crop": 64, "batch_size": 2, "steps": 3, "lr": 1e-3, "min_lr": 1e-4, "weight_decay": 0.0,
                     "warmup_steps": 1, "grad_clip": 1.0, "num_workers": 0, "prefetch_factor": 2, "amp": "auto",
                     "max_minutes": 5, "ckpt_every": 2, "val_every": 3, "log_every": 1, "device": "cpu"},
           "loss": {"beta": 0.5, "height_weight": 0.1, "cause_weight": 0.1},
           "val": {"path": str(tmp_path / "val"), "n": 2, "size": 64, "seed": 1},
           "calibration": {"n_scenes": 2, "n_samples": 2},
           "out_dir": str(tmp_path / "run")}
    cfg["train"].update(train)
    return cfg


def test_defaults_unchanged_model_loss_and_schedule():
    cfg = {"model": {"widths": [8, 16, 32], "n_cause": 4, "bottleneck_dilations": [1]}}
    torch.manual_seed(0); a = build_model(cfg)
    torch.manual_seed(0); b = UNet(widths=(8, 16, 32), n_cause=4, bottleneck_dilations=(1,))
    assert list(a.state_dict()) == list(b.state_dict()) and not any("aux" in k for k in a.state_dict())
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())
    x = torch.randn(1, 6, 40, 40)
    assert torch.equal(a(x), b(x))
    out = a(x)
    batch = {"slope": torch.randn(1, 2, 40, 40) * 0.05, "valid": torch.ones(1, 40, 40),
             "cause": torch.zeros(1, 40, 40, dtype=torch.long), "pixel_um": torch.tensor([0.03])}
    lc = {"loss": {"beta": 0.5, "height_weight": 0.1, "cause_weight": 0.1, "mse_weight": 0.0}}
    t1, terms1 = L.total_loss(out, batch, lc)
    lc2 = copy.deepcopy(lc); lc2["loss"].update(spectral_weight=0.0, aux_weight=0.0)
    t2, terms2 = L.total_loss(out, batch, lc2, aux=torch.zeros(1, 1, 40, 40))
    assert set(terms1) == {"nll", "height", "cause"} and terms1 == terms2 and float(t1.detach()) == float(t2.detach())
    tc = {"lr": 1e-3, "min_lr": 1e-5, "warmup_steps": 10, "steps": 100}
    ref = [1e-3 * (s + 1) / 10 if s < 10 else
           1e-5 + 0.5 * (1e-3 - 1e-5) * (1 + math.cos(math.pi * min((s - 10) / 90, 1.0))) for s in range(120)]
    assert [_lr(s, tc) for s in range(120)] == ref
    assert _lr(50, tc, time_frac=1.0) == pytest.approx(1e-5) and _lr(50, tc, time_frac=0.0) == _lr(50, tc)


def test_time_budget_stops_and_anneals_and_exports_fp16(tmp_path):
    from fimi.nn.train import train
    cfg = _tiny_cfg(tmp_path, steps=10_000, time_budget_minutes=0.05, export_fp16=True, export_every=1, val_every=1000)
    res = train(cfg, log=lambda s: None)
    run = tmp_path / "run"
    assert res["stop_reason"] == "time_budget" and 1 <= res["step"] < 10_000
    assert "final_val" in res and res["elapsed_s"] >= 3.0
    rows = list(csv.DictReader(open(run / "log.csv")))
    assert float(rows[-1]["lr"]) == pytest.approx(1e-4, rel=1e-2)          # fully annealed at the end
    for f in ("final_fp16.pt", "snap_fp16.pt", "last.pt"):
        assert (run / f).exists()
    ck = torch.load(run / "final_fp16.pt", map_location="cpu", weights_only=False)
    assert ck["weights"] == "final" and ck["calibration"]["height_sd_inflation"] > 0 and ck["step"] == res["step"]
    assert all(v.dtype == torch.float16 for v in ck["model"].values() if v.is_floating_point())
    m16, _, _ = load_checkpoint(run / "final_fp16.pt")
    m32, _, _ = load_checkpoint(run / "last.pt")
    x = np.random.default_rng(0).normal(size=(6, 64, 64)).astype(np.float32)
    p16, p32 = predict(m16, x), predict(m32, x)
    assert np.abs(p16[:2] - p32[:2]).max() <= 1e-2 * np.abs(p32[:2]).max() + 1e-4


def test_spectral_loss_properties():
    H = W = 128
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    px = 0.08                                            # 10.2 um crop: the >8 um band is populated
    h = 0.02 * np.sin(2 * np.pi * xx * px / 9.0) + 0.005 * np.cos(2 * np.pi * yy * px / 1.0)
    gy, gx = np.gradient(h, px)
    y = torch.tensor(np.stack([gx, gy]), dtype=torch.float32)[None]
    mask = torch.ones(1, H, W); pu = torch.tensor([px])
    assert float(L.spectral_height_loss(y, y, mask, pu)) == 0.0
    flat = torch.zeros_like(y)
    v = float(L.spectral_height_loss(flat, flat, mask, pu))
    assert np.isfinite(v) and v == 0.0
    assert float(L.spectral_height_loss(flat, y, mask, pu)) > 0.1

    def err(lam_um):
        e = 0.003 * np.sin(2 * np.pi * (xx + 0.3 * yy) * px / lam_um)
        ey, ex = np.gradient(e, px)
        return y + torch.tensor(np.stack([ex, ey]), dtype=torch.float32)[None]
    long_e = float(L.spectral_height_loss(err(9.5), y, mask, pu))
    short_e = float(L.spectral_height_loss(err(1.0), y, mask, pu))
    assert long_e > short_e > 0
    # the term enters total_loss only when weighted and pixel_um is present
    batch = {"slope": y, "valid": mask, "cause": torch.zeros(1, H, W, dtype=torch.long), "pixel_um": pu}
    out = torch.cat([y, torch.full((1, 2, H, W), -6.0), torch.zeros(1, 4, H, W)], 1)
    _, terms = L.total_loss(out, batch, {"loss": {"spectral_weight": 0.5}})
    assert "spectral" in terms and terms["spectral"] == pytest.approx(0.0, abs=1e-6)
    _, terms = L.total_loss(out, {k: v for k, v in batch.items() if k != "pixel_um"}, {"loss": {"spectral_weight": 0.5}})
    assert "spectral" not in terms


def test_aux_head_shapes_and_training_step(tmp_path):
    torch.manual_seed(0)
    net = build_model({"model": {"widths": [8, 16, 32], "n_cause": 4, "bottleneck_dilations": [1], "n_aux": 1}})
    x = torch.randn(2, 6, 50, 70)
    out, aux = net(x, return_aux=True)
    assert out.shape == (2, 8, 50, 70) and aux.shape == (2, 1, 50, 70)
    assert torch.equal(net(x), out)
    cfg_sim = sim.load_config()
    s = D.make_sample(np.random.default_rng(0), cfg_sim, 64, aux=True)
    assert s["aux"].shape == (1, 64, 64) and float(s["aux"].abs().max()) <= 1.0
    s0 = D.make_sample(np.random.default_rng(0), cfg_sim, 64)
    assert "aux" not in s0 and torch.equal(s0["x"], s["x"])
    from fimi.nn.train import train
    cfg = _tiny_cfg(tmp_path, steps=2, val_every=2, export_fp16=True)
    cfg["model"]["n_aux"] = 1; cfg["loss"]["aux_weight"] = 1.0; cfg["loss"]["spectral_weight"] = 0.2
    res = train(cfg, log=lambda s: None)
    assert res["step"] == 2 and np.isfinite(res["best_val_nll"])
    m, c, ck = load_checkpoint(tmp_path / "run" / "final_fp16.pt")
    assert m.n_aux == 1 and predict(m, np.zeros((6, 64, 64), np.float32)).shape == (8, 64, 64)


def test_existing_smoke_checkpoint_loads_strictly_and_predicts_deterministically():
    p = ROOT / "outputs" / "nn" / "runs" / "smoke" / "best.pt"
    if not p.exists():
        pytest.skip("no smoke checkpoint")
    model, cfg, ck = load_checkpoint(p)
    assert not hasattr(model, "aux_head") and model.n_aux == 0
    assert set(ck["model"]) == set(model.state_dict())
    x = np.random.default_rng(1).normal(size=(6, 96, 96)).astype(np.float32) * 0.1
    a, b = predict(model, x), predict(model, x)
    assert a.shape == (4 + model.n_cause, 96, 96) and np.array_equal(a, b)
