"""On-the-fly synthetic training data and the deterministic, saved validation / evaluation sets.

Training never touches sponsor data: every sample comes from `fimi.sim` with the defaults in
configs/sim_default.json (domain-randomized). A worker's random stream is seeded from
(seed, resume step, worker id), so resumed runs draw fresh samples.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from fimi import sim
from fimi.nn.features import sim_inputs, sim_targets


def aux_target(eta: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Auxiliary composition target (1, H, W): eta relative to its median over valid pixels, minus 1,
    clipped to [-1, 1]."""
    eta = np.asarray(eta, np.float64)
    med = float(np.median(eta[valid])) if valid.any() else 1.0
    return np.clip(eta / max(med, 1e-6) - 1.0, -1.0, 1.0)[None].astype(np.float32)


def make_sample(rng: np.random.Generator, cfg: dict, crop: int, kind: str | None = None, aux: bool = False) -> dict:
    o = sim.simulate(rng, crop, cfg=cfg, kind=kind)
    x = np.nan_to_num(sim_inputs(o))
    t = sim_targets(o)
    out = {"x": torch.from_numpy(x), "slope": torch.from_numpy(t["slope"]), "valid": torch.from_numpy(t["valid"]),
           "cause": torch.from_numpy(t["cause"]), "height": torch.from_numpy(t["height"]),
           "pixel_um": torch.tensor(o["meta"]["pixel_um"], dtype=torch.float32)}
    if aux:
        out["aux"] = torch.from_numpy(aux_target(o["truth"]["eta"], t["valid"] > 0))
    return out


class SynthStream(IterableDataset):
    """Endless stream of synthetic samples (crop x crop). aux=True adds the auxiliary composition
    target (only for models with an auxiliary head)."""

    def __init__(self, sim_cfg: dict, crop: int, seed: int, start_step: int = 0, kind: str | None = None, aux: bool = False):
        super().__init__()
        self.cfg, self.crop, self.seed, self.start_step, self.kind, self.aux = sim_cfg, crop, seed, start_step, kind, aux

    def __iter__(self):
        info = get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.start_step, wid]))
        while True:
            yield make_sample(rng, self.cfg, self.crop, self.kind, aux=self.aux)


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]


def generate_set(n: int, size: int, seed: int, cfg: dict, with_afm: bool = False, kinds=None, full: bool = False) -> dict:
    """Deterministic set of `n` scenes (size x size). Scene kinds cycle through `kinds` (default:
    all five) so every kind is represented. Returns stacked arrays plus per-scene metadata.
    Validation sets (full=False) keep the network input x (float16) and targets only; evaluation
    sets (full=True) keep quadrants and the truth maps instead (x is recomputed on load), to keep
    the files small."""
    kinds = list(kinds or sim.SCENE_KINDS)
    keys = ("slope", "valid", "cause", "height") + (("quadrants", "eta", "shadow", "feature_type") if full else ("x",))
    arrs = {k: [] for k in keys}
    afm = []
    metas = []
    type_codes = {"none": 0, "scratch": 1, "pit": 2, "phase": 3, "particle": 4, "domain": 5, "dimple": 6,
                  "mound": 7, "tall_particle": 8, "plateau": 9}
    for i in range(n):
        rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
        o = sim.simulate(rng, size, cfg=cfg, kind=kinds[i % len(kinds)], with_afm=with_afm)
        x = np.nan_to_num(sim_inputs(o)); t = sim_targets(o)
        ft = np.zeros(o["truth"]["feature_id"].shape, np.uint8)
        for f in o["truth"]["features"]:
            ft[o["truth"]["feature_id"] == f["id"]] = type_codes.get(f["type"], 0)
        for k, v in (("x", x.astype(np.float16)), ("slope", t["slope"]), ("valid", t["valid"].astype(np.uint8)), ("cause", t["cause"].astype(np.uint8)),
                     ("height", t["height"]), ("quadrants", o["quadrants"]), ("eta", o["truth"]["eta"].astype(np.float32)),
                     ("shadow", o["truth"]["shadow"].astype(np.float16)), ("feature_type", ft)):
            if k in arrs:
                arrs[k].append(v)
        if with_afm:
            afm.append(o["afm"]["height"])
        P = o["params"]
        metas.append({"index": i, "kind": o["truth"]["kind"], "meta": o["meta"],
                      "true": {"azimuth_deg": P["azimuth_deg"], "offsets": P["offsets"], "gains": P["gains"],
                               "K_true": P["K_true"], "leak_w": P["leak_w"], "snr": P["snr"], "amplitude": P["amplitude"],
                               "frame_start": P["frame_start"], "afm_noise_um": o["afm"]["noise_um"] if with_afm else None},
                      "features": o["truth"]["features"]})
    out = {k: np.stack(v) for k, v in arrs.items()}
    if with_afm:
        out["afm"] = np.stack(afm)
    out["metas"] = metas
    out["type_codes"] = type_codes
    return out


def save_set(path: str | Path, s: dict, cfg: dict, seed: int, full: bool = False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in s.items() if isinstance(v, np.ndarray)}
    side = {"metas": s["metas"], "type_codes": s["type_codes"], "seed": seed, "sim_config_hash": config_hash(cfg),
            "n": int(arrays["slope"].shape[0]), "size": int(arrays["slope"].shape[-1]), "full": full}
    # atomic writes: concurrent jobs (SLURM array tasks) generate identical content and may race
    import os
    tag = f".tmp{os.getpid()}"
    tmp_npz = path.parent / (path.name + tag + ".npz")
    np.savez_compressed(tmp_npz, **arrays)
    tmp_js = path.parent / (path.name + tag + ".json")
    tmp_js.write_text(json.dumps(side, default=float))
    os.replace(tmp_npz, path.with_suffix(".npz"))
    os.replace(tmp_js, path.with_suffix(".json"))


def load_set(path: str | Path) -> dict:
    path = Path(path)
    z = np.load(path.with_suffix(".npz"))
    out = {k: z[k] for k in z.files}
    out.update(json.loads(path.with_suffix(".json").read_text()))
    return out


def ensure_set(path: str | Path, n: int, size: int, seed: int, cfg: dict, with_afm: bool = False, full: bool = False) -> dict:
    """Load a saved set if it exists and matches (seed, n, size, sim config); otherwise generate
    it deterministically and save it. This is how a cluster job gets the identical set."""
    path = Path(path)
    if path.with_suffix(".npz").exists() and path.with_suffix(".json").exists():
        s = load_set(path)
        if (s.get("seed") == seed and s.get("n") == n and s.get("size") == size and s.get("full", False) == full
                and s.get("sim_config_hash") == config_hash(cfg)):
            return _with_inputs(s)
    s = generate_set(n, size, seed, cfg, with_afm=with_afm, full=full)
    save_set(path, s, cfg, seed, full)
    return _with_inputs(load_set(path))


def _with_inputs(s: dict) -> dict:
    """Recompute the network input x of an evaluation set from its quadrants and metadata."""
    if "x" in s or "quadrants" not in s:
        return s
    from fimi import bsd
    from fimi.nn.features import prepare_inputs
    xs = []
    for i, m in enumerate(s["metas"]):
        mm = m["meta"]
        M = bsd.geometry_from_azimuths(mm["azimuth_deg_est"], "custom").M
        xs.append(np.nan_to_num(prepare_inputs(s["quadrants"][i], M, mm["K_nom"], mm["offset_nominal"])))
    s["x"] = np.stack(xs)
    return s
