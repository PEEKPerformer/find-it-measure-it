"""Fingerprints of simulator outputs, used to prove that the config-gated v2 additions leave the v1
configs bit-identical (tests/test_sim_v2.py). The reference file tests/data/sim_v1_fingerprints.json
was written with the pre-overnight code (outputs/snapshots/pre_overnight_20261214.tgz) by

    .venv/bin/python tests/sim_reference.py write
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "tests" / "data" / "sim_v1_fingerprints.json"
CONFIGS = ("configs/sim_default.json", "configs/sim_full.json")


def _h(a) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha1(a.dtype.str.encode() + str(a.shape).encode() + a.tobytes()).hexdigest()[:16]


def _feat(fs) -> str:
    return hashlib.sha1(json.dumps(fs, sort_keys=True, default=float).encode()).hexdigest()[:16]


def fingerprints() -> dict:
    from fimi import sim
    out = {}
    for cpath in CONFIGS:
        cfg = sim.load_config(ROOT / cpath)
        for i, kind in enumerate(sim.SCENE_KINDS):
            for seed in (0, 1):
                o = sim.simulate(np.random.default_rng([seed, i, 99]), 96, cfg=cfg, kind=kind,
                                 with_se=True, with_eds=True, with_afm=(seed == 0))
                t = o["truth"]
                rec = {"q": _h(np.nan_to_num(o["quadrants"], nan=-1)), "h": _h(t["height"]), "eta": _h(t["eta"]),
                       "cause": _h(t["cause"]), "fid": _h(t["feature_id"]), "feat": _feat(t["features"]),
                       "se": _h(o["se"]), "eds": _h(o["eds"]["B"]), "K": float(o["params"]["K_true"])}
                if seed == 0:
                    rec["afm"] = _h(o["afm"]["height"])
                out[f"{cpath}|{kind}|{seed}"] = rec
        for preset in ("brass_main", "polymer_fine", "polymer_broad"):
            o = sim.simulate(np.random.default_rng([5, len(preset)]), 128, cfg=cfg, preset=preset)
            out[f"{cpath}|preset:{preset}"] = {"q": _h(np.nan_to_num(o["quadrants"], nan=-1)), "h": _h(o["truth"]["height"]),
                                               "eta": _h(o["truth"]["eta"])}
        # the VLM generator's call path: sample_params -> make_scene -> render_bsd
        rng = np.random.default_rng(31)
        P = sim.sample_params(cfg, rng)
        sc = sim.make_scene("polymer", 96, P["pixel_um"], cfg, rng)
        q, aux = sim.render_bsd(sc, P, cfg, rng)
        out[f"{cpath}|vlm_path"] = {"q": _h(np.nan_to_num(q, nan=-1)), "h": _h(sc.height), "film": _h(sc.film),
                                    "contrast": _h(aux["contrast_true"])}
    return out


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    if sys.argv[1:] == ["write"]:
        REF.parent.mkdir(parents=True, exist_ok=True)
        REF.write_text(json.dumps(fingerprints(), indent=1, sort_keys=True))
        print("wrote", REF)
    else:
        ref = json.loads(REF.read_text()); now = fingerprints()
        bad = [k for k in ref if ref[k] != now.get(k)]
        print("mismatches:", bad or "none")
