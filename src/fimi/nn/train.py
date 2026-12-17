"""Training loop: synthetic data only, AMP, checkpoint/resume, wall-clock limit, CSV log.

Called by scripts/train_recon.py (CLI) and by tests/test_nn.py (a few CPU steps).

Optional behavior (off unless the config asks for it, so existing configs train exactly as before):
    train.time_budget_minutes  cosine schedule on progress p = max(step / steps, elapsed / budget), so
                               the learning rate is fully annealed by the budget however fast the job
                               runs; training stops at p >= 1 (stop_reason "time_budget"). Elapsed time
                               is carried across resumes (`elapsed_s` in last.pt).
    train.export_fp16          weights-only float16 files: snap_fp16.pt every `train.export_every`
                               steps (default ckpt_every) and final_fp16.pt at the end (any stop
                               reason) with the height-uncertainty calibration of the FINAL model.
                               Both load with fimi.nn.infer.load_checkpoint.
    model.n_aux + loss.aux_weight   auxiliary composition head (batch["aux"], fimi.nn.data.aux_target)
    loss.spectral_weight       band-weighted spectral height loss (fimi.nn.losses.spectral_height_loss)
"""
from __future__ import annotations

import csv
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fimi import sim
from fimi.nn import data as D
from fimi.nn.infer import integrate, pick_device, split_output
from fimi.nn.losses import fc_height, total_loss
from fimi.nn.model import build_model, n_params

ROOT = Path(__file__).resolve().parents[3]


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def set_by_path(cfg: dict, dotted: str, value):
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def _lr(step, tc, time_frac: float | None = None):
    """Warmup (by steps), then cosine from lr to min_lr. With `time_frac` (elapsed / time budget, used
    only when train.time_budget_minutes is set) the cosine runs on max(step fraction, time_frac)."""
    if step < tc["warmup_steps"]:
        return tc["lr"] * (step + 1) / tc["warmup_steps"]
    t = (step - tc["warmup_steps"]) / max(tc["steps"] - tc["warmup_steps"], 1)
    if time_frac is not None:
        t = max(t, time_frac)
    return tc["min_lr"] + 0.5 * (tc["lr"] - tc["min_lr"]) * (1 + math.cos(math.pi * min(t, 1.0)))


def _fp16_state(model) -> dict:
    m = model._orig_mod if hasattr(model, "_orig_mod") else model
    return {k: (v.detach().to("cpu", torch.float16) if v.is_floating_point() else v.detach().cpu())
            for k, v in m.state_dict().items()}


def export_fp16(path: str | Path, model, cfg: dict, step: int, weights: str, calibration: dict | None = None,
                val: dict | None = None, extra: dict | None = None):
    """Atomically write a weights-only float16 checkpoint that fimi.nn.infer.load_checkpoint reads."""
    path = Path(path)
    ck = {"model": _fp16_state(model), "config": cfg, "step": int(step), "weights": weights, "dtype": "float16"}
    if calibration is not None:
        ck["calibration"] = calibration
    if val is not None:
        ck["val"] = val
    if extra:
        ck.update(extra)
    tmp = path.with_suffix(".tmp"); torch.save(ck, tmp); os.replace(tmp, path)


def _amp_setup(device, mode):
    if device.type != "cuda" or mode in (False, "off", "none"):
        return None, None
    dtype = torch.bfloat16 if (mode == "bf16" or (mode == "auto" and torch.cuda.is_bf16_supported())) else torch.float16
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
    return dtype, scaler


def _batches(vs: dict, bs: int, device):
    n = vs["x"].shape[0]
    for i in range(0, n, bs):
        b = {"x": torch.from_numpy(vs["x"][i:i + bs].astype(np.float32)).to(device),
             "slope": torch.from_numpy(vs["slope"][i:i + bs]).to(device),
             "valid": torch.from_numpy(vs["valid"][i:i + bs].astype(np.float32)).to(device),
             "cause": torch.from_numpy(vs["cause"][i:i + bs].astype(np.int64)).to(device)}
        if "metas" in vs:          # used only by the optional spectral loss term
            b["pixel_um"] = torch.tensor([float(m["meta"]["pixel_um"]) for m in vs["metas"][i:i + bs]],
                                         dtype=torch.float32, device=device)
        yield b


@torch.no_grad()
def validate(model, vs: dict, cfg: dict, device, amp_dtype=None, bs: int = 8) -> dict:
    model.eval()
    sse = n = 0.0; nll = []; cov1 = cov2 = 0.0; herr = []; acc = 0.0; parts = {}
    for b in _batches(vs, bs, device):
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(b["x"])
        out = out.float()
        _, terms = total_loss(out, b, cfg)
        for k, v in terms.items():
            parts.setdefault(k, []).append(v)
        mu, sd = out[:, :2], (0.5 * out[:, 2:4]).exp()
        m = b["valid"][:, None].expand_as(mu) > 0
        e = (mu - b["slope"])[m]
        z = (e / sd[m]).abs()
        sse += float((e ** 2).sum()); n += float(m.sum())
        cov1 += float((z < 1).float().sum()); cov2 += float((z < 1.96).float().sum())
        hp = fc_height(mu[:, 0] * b["valid"], mu[:, 1] * b["valid"]); ht = fc_height(b["slope"][:, 0] * b["valid"], b["slope"][:, 1] * b["valid"])
        herr.append(float(((hp - ht) ** 2).mean().sqrt() / (ht ** 2).mean().sqrt().clamp_min(1e-6)))
        if out.shape[1] > 4:
            acc += float(((out[:, 4:].argmax(1) == b["cause"]).float() * b["valid"]).sum())
    model.train()
    res = {"val_slope_rmse": math.sqrt(sse / n), "val_cov68": cov1 / n, "val_cov95": cov2 / n,
           "val_height_relrmse_fc": float(np.median(herr)), "val_cause_acc": acc / (n / 2)}
    res.update({f"val_{k}": float(np.mean(v)) for k, v in parts.items()})
    return res


def calibrate_height_uncertainty(model, vs: dict, device, n_scenes: int = 16, n_samples: int = 8) -> dict:
    """Inflation factor for the sample-based height uncertainty (independent per-pixel draws ignore
    the spatial correlation of the errors): rms of (height error / predicted sd) on synthetic
    validation scenes, plane removed. Synthetic data only."""
    from fimi import bsd
    zs, e2, s2 = [], 0.0, 0.0
    model.eval()
    idx = np.linspace(0, vs["x"].shape[0] - 1, min(n_scenes, vs["x"].shape[0])).astype(int)
    for i in idx:
        with torch.no_grad():
            out = model(torch.from_numpy(vs["x"][i][None].astype(np.float32)).to(device)).float().cpu().numpy()[0]
        pred = split_output(out)
        valid = vs["valid"][i] > 0
        px = float(vs["metas"][i]["meta"]["pixel_um"])
        r = integrate(pred, px, valid, n_samples=n_samples, rng=np.random.default_rng(int(i)))
        ht = vs["height"][i].astype(np.float64)
        e = bsd.remove_plane(np.where(valid, r["height"] - ht, np.nan), valid)
        sd = r["height_sd"]
        ok = valid & np.isfinite(e) & (sd > 0)
        zs.append(e[ok] / sd[ok]); e2 += float(np.sum(e[ok] ** 2)); s2 += float(np.sum(sd[ok] ** 2))
    model.train()
    z = np.concatenate(zs)
    k = float(np.sqrt(e2 / s2))                       # ratio of mean squares: robust to near-zero sd pixels
    return {"height_sd_inflation": k, "cov68_raw": float(np.mean(np.abs(z) < 1)), "cov95_raw": float(np.mean(np.abs(z) < 1.96)),
            "cov68_inflated": float(np.mean(np.abs(z) < k)), "cov95_inflated": float(np.mean(np.abs(z) < 1.96 * k)),
            "n_scenes": int(len(idx)), "n_samples": n_samples}


def train(cfg: dict, resume: bool = False, log=print) -> dict:
    tc = cfg["train"]
    out_dir = resolve(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    device = pick_device(tc.get("device", "auto"))
    sim_cfg = sim.load_config(resolve(cfg["sim_config"]))
    vc = cfg["val"]
    t0 = time.time()
    vs = D.ensure_set(resolve(vc["path"]), vc["n"], vc["size"], vc["seed"], sim_cfg)
    log(f"device {device}; validation set {vc['path']} ({vs['x'].shape[0]} x {vs['x'].shape[-1]}^2, {time.time() - t0:.0f} s)")
    model = build_model(cfg).to(device)
    log(f"model parameters: {n_params(model):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    amp_dtype, scaler = _amp_setup(device, tc.get("amp", "auto"))
    step, best = 0, float("inf")
    elapsed0 = 0.0                                   # training wall time of earlier runs (resume)
    ck_last = out_dir / "last.pt"
    if resume and ck_last.exists():
        ck = torch.load(ck_last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        step, best = ck["step"], ck.get("best", best)
        elapsed0 = float(ck.get("elapsed_s", 0.0))
        log(f"resumed from {ck_last} at step {step}")
    budget_s = 60.0 * float(tc["time_budget_minutes"]) if tc.get("time_budget_minutes") else None
    use_aux = getattr(model, "n_aux", 0) > 0
    export = bool(tc.get("export_fp16", False))
    export_every = int(tc.get("export_every", tc["ckpt_every"]))
    if tc.get("compile"):
        model = torch.compile(model)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    ds = D.SynthStream(sim_cfg, tc["crop"], cfg["seed"], start_step=step, **({"aux": True} if use_aux else {}))
    nw = tc["num_workers"]
    dl = DataLoader(ds, batch_size=tc["batch_size"], num_workers=nw, pin_memory=device.type == "cuda",
                    prefetch_factor=tc["prefetch_factor"] if nw > 0 else None, persistent_workers=nw > 0)
    log_path = out_dir / "log.csv"
    new_log = not (resume and log_path.exists())
    lf = open(log_path, "a" if not new_log else "w", newline="")
    writer = None
    stop = {"flag": False}

    def _sig(*_):
        stop["flag"] = True
    for s in (signal.SIGUSR1, signal.SIGTERM):
        try:
            signal.signal(s, _sig)
        except (ValueError, AttributeError):
            pass

    def save(path, extra=None):
        m = model._orig_mod if hasattr(model, "_orig_mod") else model
        ck = {"model": m.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict() if scaler else None,
              "step": step, "best": best, "config": cfg}
        if budget_s is not None or export:
            ck["elapsed_s"] = elapsed0 + (time.time() - t_start)
        if extra:
            ck.update(extra)
        tmp = path.with_suffix(".tmp"); torch.save(ck, tmp); os.replace(tmp, path)

    model.train()
    t_start = time.time(); t_last = t_start; run = {}
    max_s = tc["max_minutes"] * 60
    it = iter(dl)
    reason = "steps"
    last_val = None; last_val_step = -1

    def time_frac():
        return None if budget_s is None else (elapsed0 + time.time() - t_start) / budget_s
    while step < tc["steps"]:
        b = next(it)
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        lr_now = _lr(step, tc, time_frac())
        for g in opt.param_groups:
            g["lr"] = lr_now
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            if use_aux:
                out, aux = model(b["x"], return_aux=True)
            else:
                out, aux = model(b["x"]), None
        loss, terms = total_loss(out, b, cfg, aux=aux)
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"]); scaler.step(opt); scaler.update()
        else:
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"]); opt.step()
        step += 1
        for k, v in terms.items():
            run[k] = run.get(k, 0.0) + v
        run["n"] = run.get("n", 0) + 1
        row = None
        if step % tc["log_every"] == 0:
            now = time.time()
            row = {"step": step, "time_s": round(now - t_start, 1), "lr": _lr(step, tc, time_frac()),
                   "it_per_s": round(tc["log_every"] / max(now - t_last, 1e-9), 3)}
            row.update({f"train_{k}": run[k] / run["n"] for k in run if k != "n"})
            run = {}; t_last = now
        if step % tc["val_every"] == 0 or step == tc["steps"]:
            v = validate(model, vs, cfg, device, amp_dtype)
            last_val, last_val_step = v, step
            row = row or {"step": step, "time_s": round(time.time() - t_start, 1), "lr": _lr(step, tc, time_frac())}
            row.update(v)
            if v["val_nll"] < best:
                best = v["val_nll"]; save(out_dir / "best.pt")
        if row is not None:
            if writer is None:
                fields = ["step", "time_s", "lr", "it_per_s", "train_nll", "train_height", "train_cause", "train_mse",
                          "val_slope_rmse", "val_cov68", "val_cov95", "val_height_relrmse_fc", "val_cause_acc",
                          "val_nll", "val_height", "val_cause", "val_mse"]
                lcf = cfg.get("loss", {})
                if lcf.get("spectral_weight", 0.0) > 0:
                    fields += ["train_spectral", "val_spectral"]
                if lcf.get("aux_weight", 0.0) > 0:
                    fields += ["train_aux"]
                writer = csv.DictWriter(lf, fieldnames=fields, extrasaction="ignore")
                if new_log:
                    writer.writeheader()
            writer.writerow(row); lf.flush()
            log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        if step % tc["ckpt_every"] == 0:
            save(ck_last)
        if export and step % export_every == 0:
            export_fp16(out_dir / "snap_fp16.pt", model, cfg, step, "snapshot", val=last_val)
        if stop["flag"]:
            reason = "signal"; break
        if time.time() - t_start > max_s:
            reason = "wall_clock"; break
        if budget_s is not None and time_frac() >= 1.0:
            reason = "time_budget"; break
    save(ck_last)
    lf.close()
    result = {"step": step, "stop_reason": reason, "best_val_nll": best, "minutes": (time.time() - t_start) / 60}
    if budget_s is not None or export:
        result["elapsed_s"] = elapsed0 + (time.time() - t_start)
    if last_val_step != step and step > 0:
        last_val = validate(model, vs, cfg, device, amp_dtype)
        last_val_step = step
    if last_val is not None:
        result["final_val"] = last_val
    if export:
        cc = cfg.get("calibration", {})
        m_fin = model._orig_mod if hasattr(model, "_orig_mod") else model
        cal_fin = calibrate_height_uncertainty(m_fin, vs, device, cc.get("n_scenes", 16), cc.get("n_samples", 8))
        export_fp16(out_dir / "final_fp16.pt", model, cfg, step, "final", calibration=cal_fin, val=last_val,
                    extra={"stop_reason": reason})
        result["final_calibration"] = cal_fin
        log(f"wrote {out_dir / 'final_fp16.pt'} (step {step}, {reason}); final-model calibration: {cal_fin}")
    if step >= tc["steps"] or reason in ("wall_clock", "time_budget"):
        cc = cfg.get("calibration", {})
        bestp = out_dir / "best.pt"
        if bestp.exists():
            ck = torch.load(bestp, map_location="cpu", weights_only=False)
            m = build_model(cfg).to(device); m.load_state_dict(ck["model"])
            cal = calibrate_height_uncertainty(m, vs, device, cc.get("n_scenes", 16), cc.get("n_samples", 8))
            ck["calibration"] = cal
            torch.save(ck, bestp)
            result["calibration"] = cal
            log(f"height-uncertainty calibration (synthetic val): {cal}")
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result
