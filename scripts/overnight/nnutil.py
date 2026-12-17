"""Shared helpers for the overnight network evaluations (reads sponsor data through fimi; run the
calling script with `python -I`).

* `load_any(path)`: a reconstruction checkpoint in any of the forms the cluster may hand over: a full
  training checkpoint ({"model", "opt", "config", ...}), a weights-only state dict, either of them in
  float16, with "module." / "_orig_mod." prefixes. Architecture hyperparameters come from the
  config.json beside the checkpoint (its "model" block), else from the checkpoint's own config, else
  they are inferred from the tensor shapes. The candidate that loads with strict=True wins.
* `field_inputs(sample, field, variant)`: network input of a real field (default = fimi.nn.realdata).
* `run_model(model, x, tta=...)`: tiled prediction with test-time augmentation over flips / 90-degree
  rotations, applying the detector-consistent transformation to the inputs (see `dihedral`).
* `integrate_pred(...)`: weighted Poisson height + sampled sd (fimi.nn.infer.integrate).
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fimi import bsd  # noqa: E402
from fimi.nn.features import prepare_inputs  # noqa: E402
from fimi.nn.infer import integrate, pick_device, predict, split_output  # noqa: E402
from fimi.nn.model import build_model  # noqa: E402

torch.set_num_threads(4)
PRED_DIR = ROOT / "outputs" / "overnight" / "preds"


# ----------------------------------------------------------------------------- checkpoints

def _strip(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        for p in ("_orig_mod.", "module."):
            while k.startswith(p):
                k = k[len(p):]
        out[k] = v.float() if torch.is_tensor(v) and v.is_floating_point() else v
    return out


def _infer_model_cfg(sd: dict) -> dict:
    """Architecture from tensor shapes (widths, n_cause, number of bottleneck blocks)."""
    w0 = sd["stem.c1.weight"].shape[0]
    in_ch = sd["stem.c1.weight"].shape[1]
    widths = [w0]
    i = 0
    while f"down.{i}.c1.weight" in sd:
        widths.append(sd[f"down.{i}.c1.weight"].shape[0]); i += 1
    n_mid = len({k.split(".")[1] for k in sd if k.startswith("mid.")})
    dil = (1, 2, 4, 8)[:n_mid] if n_mid else (1, 2, 4)
    n_cause = sd["head.weight"].shape[0] - 4
    out = {"in_ch": int(in_ch), "widths": widths, "n_cause": int(n_cause), "bottleneck_dilations": list(dil)}
    if "aux_head.weight" in sd:
        out["n_aux"] = int(sd["aux_head.weight"].shape[0])
    return out


def load_any(path, device="cpu"):
    """-> (model in eval mode, cfg dict, meta dict with keys step, inflate, source, sha256)."""
    from ledger import sha256_file
    path = Path(path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = {"path": str(path), "sha256": sha256_file(path)}
    if isinstance(ck, dict) and "model" in ck and isinstance(ck["model"], dict):
        sd, ck_cfg = ck["model"], ck.get("config")
        meta["form"] = "training checkpoint"
    elif isinstance(ck, dict) and "state_dict" in ck:
        sd, ck_cfg = ck["state_dict"], ck.get("config")
        meta["form"] = "state_dict wrapper"
    elif isinstance(ck, dict) and "model_state_dict" in ck:
        sd, ck_cfg = ck["model_state_dict"], ck.get("config")
        meta["form"] = "model_state_dict wrapper"
    elif isinstance(ck, dict) and all(torch.is_tensor(v) for v in ck.values()):
        sd, ck_cfg = ck, None
        meta["form"] = "weights-only state dict"
    else:
        raise ValueError(f"unrecognized checkpoint layout in {path}: keys {list(ck)[:10] if isinstance(ck, dict) else type(ck)}")
    meta["dtype_in_file"] = str(next(v.dtype for v in sd.values() if torch.is_tensor(v) and v.is_floating_point()))
    sd = _strip(sd)
    cands = []
    side = path.parent / "config.json"
    if side.exists():
        try:
            c = json.loads(side.read_text())
            if "model" in c:
                cands.append(("config.json beside the checkpoint", c))
        except ValueError:
            pass
    if isinstance(ck_cfg, dict) and "model" in ck_cfg:
        cands.append(("checkpoint config", ck_cfg))
    cands.append(("inferred from tensor shapes", {"model": _infer_model_cfg(sd)}))
    err = []
    for src, cfg in cands:
        try:
            model = build_model(cfg)
            model.load_state_dict(sd, strict=True)
            meta["config_source"] = src
            break
        except Exception as e:  # noqa: BLE001
            err.append(f"{src}: {str(e)[:200]}")
    else:
        raise RuntimeError("no architecture candidate matched the state dict:\n" + "\n".join(err))
    model.to(device).eval()
    inflate = None
    if isinstance(ck, dict):
        inflate = (ck.get("calibration") or {}).get("height_sd_inflation")
        meta["step"] = int(ck.get("step", -1)) if not isinstance(ck.get("step"), type(None)) else -1
    if inflate is None:
        rj = path.parent / "result.json"
        if rj.exists():
            try:
                inflate = (json.loads(rj.read_text()).get("calibration") or {}).get("height_sd_inflation")
                meta["inflate_source"] = "result.json"
            except ValueError:
                pass
    meta["inflate"] = float(inflate) if inflate else 1.0
    meta.setdefault("inflate_source", "checkpoint" if inflate else "none (1.0)")
    meta["n_params"] = int(sum(p.numel() for p in model.parameters()))
    meta["model_cfg"] = cfg["model"]
    return model, cfg, meta


# ----------------------------------------------------------------------------- inputs

@lru_cache(maxsize=3)
def classical(sample, field):
    import protocol
    return protocol.classical(sample, field)


@lru_cache(maxsize=12)
def field_inputs(sample: str, field: str, variant: str = "default") -> dict:
    """Network input for a real field.
    default        fimi.nn.realdata: data-fitted geometry M, vendor offset 0.048, K_nom from the saved geometry
    vendor_geom    vendor azimuth table instead of the data-fitted geometry
    flat<L>        each quadrant divided by its own Gaussian low-pass at L um (removes shading / slow drift
                   above ~L um before the slope estimate), then as default
    offset0        dark offset 0 instead of 0.048
    """
    r = classical(sample, field)
    fd = bsd.load_field(sample, field)
    K_nom = bsd.vendor_prior_gain(fd)["K"]
    q = fd.quadrants
    M, pairs = r.geometry.M, r.geometry.pairs
    off = bsd.VENDOR_SIGNAL_OFFSET
    if variant == "vendor_geom":
        g = bsd.geometry_from_azimuths(bsd.VENDOR_AZIMUTH_DEG, "vendor")
        M, pairs = g.M, g.pairs
    elif variant.startswith("flat"):
        from fimi.calibrate import SIGMA_PER_WAVELENGTH, lowpass
        L = float(variant[4:])
        px = float(fd.pixel_size_um[0])
        v = np.isfinite(q).all(0)
        q2 = []
        for a in q:
            n = a - off
            lp = lowpass(np.where(v, n, 0.0), v, SIGMA_PER_WAVELENGTH * L / px)
            q2.append(np.where(v, n / lp * np.nanmedian(n[v]) + off, np.nan))
        q = np.stack(q2)
    elif variant == "offset0":
        off = 0.0
    elif variant != "default":
        raise ValueError(variant)
    x = prepare_inputs(q, M, K_nom, off, pairs=pairs)
    return {"x": x, "K_nom": K_nom, "pixel_um": float(fd.pixel_size_um[0]), "azimuth_deg": dict(r.geometry.azimuth_deg),
            "pairs": pairs}


# ----------------------------------------------------------------------------- test-time augmentation

_OPS = {"id": (), "fx": ("fx",), "fy": ("fy",), "r180": ("fx", "fy"), "T": ("T",), "T_fx": ("T", "fx"),
        "T_fy": ("T", "fy"), "T_r180": ("T", "fx", "fy")}
TTA_SETS = {"none": ("id",), "flips": ("id", "fx", "fy", "r180"), "d8": tuple(_OPS)}


def _A(op):
    return {"fx": np.array([[-1, 0], [0, 1]]), "fy": np.array([[1, 0], [0, -1]]), "T": np.array([[0, 1], [1, 0]])}[op]


def _apply_ops(a, ops):
    for o in ops:
        if o == "fx":
            a = a[..., :, ::-1]
        elif o == "fy":
            a = a[..., ::-1, :]
        elif o == "T":
            a = np.swapaxes(a, -1, -2)
    return np.ascontiguousarray(a)


def dihedral(name: str, azimuth_deg: dict, pairs):
    """(ops, A, quad_sign) for one transform. A maps slope vectors (dh/dx, dh/dy; image axes, y down)
    of the original into the transformed image. The detector does not move, so after flipping the
    image the quadrant labels are permuted to keep opposite pairs opposite: if the transform maps the
    pair-a axis (NW/NE) nearer the pair-b axis (SW/SE), the roles of the pairs swap and the quadrupole
    mode (pair-a sum minus pair-b sum) changes sign. The linear slope channels transform as a vector
    (A), which is what recomputing them from the permuted quadrants with M' = A M P^T gives."""
    ops = _OPS[name]
    A = np.eye(2)
    for o in ops:
        A = _A(o) @ A
    vec = lambda d: np.array([np.cos(np.radians(d)), -np.sin(np.radians(d))])
    (a1, _), (b1, _) = pairs
    ua, ub = vec(azimuth_deg[a1]), vec(azimuth_deg[b1])
    ut = A @ ua
    sign = 1.0 if abs(ut @ ua) >= abs(ut @ ub) else -1.0
    return ops, A, sign


def transform_input(x, ops, A, sign):
    xt = _apply_ops(x, ops).copy()
    s = np.tensordot(A, _apply_ops(x[:2], ops), 1)
    xt[0], xt[1] = s[0], s[1]
    xt[2] = sign * xt[2]
    return xt.astype(np.float32)


def untransform_output(o, ops, A):
    inv = tuple(reversed(ops))
    ob = _apply_ops(o, inv).copy()
    s = np.tensordot(np.linalg.inv(A), ob[:2], 1)
    ob[0], ob[1] = s[0], s[1]
    if "T" in ops:                       # variances of the two slope components swap under transposition
        ob[[2, 3]] = ob[[3, 2]]
    return ob


def run_model(model, x, *, tta="none", device="cpu", tile=512, overlap=64, azimuth_deg=None, pairs=None):
    """Tiled prediction averaged over the TTA set: slopes averaged, variances averaged (log of the mean),
    cause logits averaged. Returns the (n_out, H, W) array in the original frame."""
    names = TTA_SETS[tta] if isinstance(tta, str) else tuple(tta)
    acc = None
    var = None
    for nm in names:
        ops, A, sign = dihedral(nm, azimuth_deg, pairs) if nm != "id" else ((), np.eye(2), 1.0)
        xt = transform_input(x, ops, A, sign) if ops else x
        o = predict(model, xt, device, tile=tile, overlap=overlap)
        o = untransform_output(o, ops, A) if ops else o
        v = np.exp(o[2:4].astype(np.float64))
        if acc is None:
            acc = o.astype(np.float64); var = v
        else:
            acc += o; var += v
    acc /= len(names); var /= len(names)
    acc[2:4] = np.log(var)
    return acc.astype(np.float32)


def integrate_pred(out, pixel_um, valid, inflate=1.0, n_samples=16, seed=0):
    pred = split_output(out)
    r = integrate(pred, pixel_um, valid, n_samples=n_samples, inflate=inflate, rng=np.random.default_rng(seed))
    return pred, r


def save_preds(name: str, fkey: str, arrays: dict):
    d = PRED_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    stem = fkey.replace("/", "_")
    for k, v in arrays.items():
        np.save(d / f"{stem}_{k}.npy", np.asarray(v, np.float32))


def load_preds(name: str, fkey: str, keys=("height", "height_sd")) -> dict:
    d = PRED_DIR / name
    stem = fkey.replace("/", "_")
    return {k: np.load(d / f"{stem}_{k}.npy").astype(np.float64) for k in keys if (d / f"{stem}_{k}.npy").exists()}


def device_for(name="auto"):
    return pick_device(name)
