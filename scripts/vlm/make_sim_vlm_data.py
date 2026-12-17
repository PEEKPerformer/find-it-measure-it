#!/usr/bin/env python3
"""Simulated training / validation data for the contrast-explainer VLM (synthetic only).

Every example is one feature of a `fimi.sim` scene, rendered by `fimi.vlm_data.render_feature`
(the same function used for the real features) with a random subset of channel groups
(`vlm_data.SUBSETS`) and labeled by `vlm_data.label_feature` from the scene's known quantities.
Classes are balanced by per-worker quotas (TARGET_FRACTIONS); a soft cap per (subset, class) stops
one subset (e.g. SE only) from filling a class.

Splits (disjoint scene seeds):
  train    training distribution (sim_default.json plus the overrides in TRAIN_OVERRIDES)
  val      same distribution, held-out seeds
  shifted  nuisance parameters OUTSIDE the training ranges: each scene draws (p = 0.5 each, at least
           one) PSF blur 4-6 px (train 0.3-4), noise SNR 3-8 and SE SNR 4-10 (train 8-150 / 10-80),
           detector rotation +-60..90 deg (train +-60)

Outputs in --out-dir:
  <split>.jsonl        dataset contract of scripts/vlm/vlm_common.py (id, images, question, answer)
  <split>_meta.jsonl   per example: scene seed/kind, feature type, size, evidence, label states,
                       subset, shifts, measured statistics for the rule baseline
  images/<split>/w<k>/<id>_<i>.png   8-bit gray 256 x 256

    python scripts/vlm/make_sim_vlm_data.py --split train --n-examples 20000 --workers 30 --out-dir DIR

Simulator version: by default the v1 simulator (configs/sim_default.json, round one, unchanged).
`--config configs/sim_v2.json` runs the same script on simulator v2 (round two): the overrides,
shifts, quotas, kind weights and scene seeds are the same, so a v2 scene is the v1 scene of the
same seed plus the v2 terms (fimi.sim, "v2 additions").
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from fimi import sim
from fimi import vlm_data as V

TRAIN_OVERRIDES = {
    "signal": {"psf_sigma_px": [0.3, 4.0]},           # sim_and_nn.md s. 2: real PSF wider than 0.3-1.6 px
    "scene": {"pixel_um": [0.02, 0.08]},              # up to the wire's 60 nm work grid
    "eds": {"pixel_um": {"loguniform": [0.06, 0.6]}, "xray_range_um": [0.25, 1.0],
            "counts_per_pixel": {"loguniform": [50.0, 2000.0]}},
}
SHIFT = {"blur": {"signal": {"psf_sigma_px": [4.0, 6.0]}},
         "noise": {"signal": {"snr": {"loguniform": [3.0, 8.0]}}, "se": {"snr": {"loguniform": [4.0, 10.0]}}},
         "rotation": (60.0, 90.0)}
KIND_WEIGHTS = {"metal": 0.30, "polymer": 0.22, "composite": 0.18, "rough": 0.10, "mixture": 0.20}
TYPE_CAP = 0.22          # no single feature type above ~22 % of a split
TARGET_FRACTIONS = {"topography": 0.25, "composition": 0.22, "both": 0.23, "undetermined": 0.30}
SEED_BASE = {"train": 10_000_000, "val": 20_000_000, "shifted": 30_000_000}
MAX_PER_SCENE = 6
MAX_CANDIDATES = 24


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", required=True, choices=list(SEED_BASE))
    p.add_argument("--n-examples", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n", type=int, default=512, help="scene size (px)")
    p.add_argument("--config", type=Path, default=None,
                   help="simulator config (default: fimi.sim's sim_default.json, the round-one v1 data)")
    return p.parse_args()


def sample_desc(kind: str, rng) -> str:
    if kind in V.SIM_KIND_DESCRIPTION and rng.random() < 0.8:
        return V.SIM_KIND_DESCRIPTION[kind]
    if kind in V.SIM_KIND_DESCRIPTION:
        return V.UNSPECIFIED
    opts = list(V.SAMPLE_DESCRIPTIONS.values()) + [V.UNSPECIFIED]
    return opts[rng.integers(len(opts))]


def _clean(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, (float, np.floating)):
            out[k] = round(float(v), 5) if math.isfinite(v) else None
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.bool_,)):
            out[k] = bool(v)
        else:
            out[k] = v
    return out


def worker(job):
    split, wid, n_target, out_dir, n_px = job[:5]
    cfg_path = job[5] if len(job) > 5 else None
    t0 = time.time()
    rng_w = np.random.default_rng(SEED_BASE[split] + 7919 * wid)
    base_cfg = sim.load_config(cfg_path, overrides=TRAIN_OVERRIDES)
    quota = {c: int(round(n_target * f)) for c, f in TARGET_FRACTIONS.items()}
    quota["undetermined"] += n_target - sum(quota.values())
    sub_names = list(V.SUBSETS)
    sub_w = np.array([V.SUBSETS[s][1] for s in sub_names]); sub_w /= sub_w.sum()
    cap = {(s, c): int(1.6 * n_target * TARGET_FRACTIONS[c] * V.SUBSETS[s][1]) + 5 for s in sub_names for c in TARGET_FRACTIONS}
    count = {c: 0 for c in quota}
    scount = {k: 0 for k in cap}
    kinds, kw = list(KIND_WEIGHTS), np.array(list(KIND_WEIGHTS.values()))
    kcap = {k: int(1.4 * n_target * KIND_WEIGHTS[k]) + 5 for k in kinds}
    kcount = {k: 0 for k in kinds}
    tcap, tcount = int(TYPE_CAP * n_target) + 5, {}
    img_dir = out_dir / "images" / split / f"w{wid:02d}"
    img_dir.mkdir(parents=True, exist_ok=True)
    recs, metas = [], []
    scene_i, n_scenes = 0, 0
    max_scenes = 4 * n_target + 50
    while sum(count.values()) < n_target and n_scenes < max_scenes:
        seed = SEED_BASE[split] + wid * 1_000_000 + scene_i
        scene_i += 1
        n_scenes += 1
        rng = np.random.default_rng(seed)
        kind = kinds[rng.choice(len(kinds), p=kw / kw.sum())]
        if kcount[kind] >= kcap[kind]:
            continue
        cfg, shifts, rot = base_cfg, [], None
        if split == "shifted":
            pick = [s for s in ("blur", "noise", "rotation") if rng.random() < 0.5] or [("blur", "noise", "rotation")[rng.integers(3)]]
            shifts = pick
            ov = {}
            for s in pick:
                if s == "rotation":
                    rot = SHIFT["rotation"]
                else:
                    ov = sim._merge(ov, SHIFT[s])
            cfg = sim.load_config(cfg_path, overrides=sim._merge(TRAIN_OVERRIDES, ov))
        try:
            S = V.simulate_for_vlm(rng, cfg, kind, n=n_px, rotation_shift=rot)
        except Exception as e:  # a degenerate scene must not kill the worker
            print(f"[w{wid}] scene {seed} failed: {e!r}", flush=True)
            continue
        scene, T = S["scene"], S["truth"]
        p = scene.pixel_um
        n_ghost = int(rng.poisson(1.5))
        n_bump = 4 if kind == "rough" else int(rng.poisson(0.5))
        cands = V.scene_candidates(scene, rng, n_ghost, n_bump)
        order = rng.permutation(len(cands))[:MAX_CANDIDATES]
        desc = sample_desc(kind, rng)
        accepted = 0
        for ci in order:
            if accepted >= MAX_PER_SCENE or sum(count.values()) >= n_target:
                break
            c = cands[ci]
            if tcount.get(c["type"], 0) >= tcap or kcount[kind] >= kcap[kind]:
                continue
            geo = V.mask_geometry(c["mask"], p)
            crop = V.crop_box(geo["bbox"], c["mask"].shape)
            ev = V.sim_feature_evidence(T, c["mask"], crop)
            tried = set()
            chosen = None
            for _ in range(3):
                s = sub_names[rng.choice(len(sub_names), p=sub_w)]
                if s in tried:
                    continue
                tried.add(s)
                lab = V.label_feature(ev, V.SUBSETS[s][0])
                cl = lab["contrast_cause"]
                if count[cl] < quota[cl] and scount[(s, cl)] < cap[(s, cl)]:
                    chosen = (s, lab)
                    break
            if chosen is None:
                continue
            s, lab = chosen
            labels = V.labels_for_groups(V.SUBSETS[s][0])
            chans = {k: S["channels"][k] for k in labels}
            imgs, info = V.render_feature(chans, c["mask"], p, noise=S["noise"], bbox=geo["bbox"], return_crops=True)
            stats = V.measured_stats(info["crops"], info["mask_crop"], info["f"], info["sigma_display"])
            ex_id = f"{split}_{wid:02d}_{sum(count.values()):05d}"
            images = []
            for k, (lbl, arr) in enumerate(imgs):
                rel = f"images/{split}/w{wid:02d}/{ex_id}_{k}.png"
                Image.fromarray(arr).save(out_dir / rel, optimize=False, compress_level=6)
                images.append({"label": lbl, "path": rel})
            q = V.build_question(labels, desc, info["fov_um"], geo, rng)
            recs.append({"id": ex_id, "images": images, "question": q, "answer": V.answer_json(lab)})
            metas.append({"id": ex_id, "seed": int(seed), "kind": kind, "type": c["type"], "sim_cause": c["sim_cause"],
                          "subset": s, "groups": list(V.SUBSETS[s][0]), "shifts": shifts, "desc": desc,
                          "minor_um": round(geo["minor_um"], 4), "major_um": round(geo["major_um"], 4),
                          "fov_um": round(info["fov_um"], 3), "pixel_um": round(p, 5),
                          "label": {k: lab[k] for k in ("contrast_cause", "confidence", "next_measurement", "t_state",
                                                         "c_state", "t_margin", "c_margin", "confounded", "in_band")},
                          "evidence_q": ev.as_dict(), "stats": _clean(stats),
                          "scene": _clean({kk: vv for kk, vv in T.extra.items() if kk != "geometry_rotation_deg"}
                                          | {"psf_px": T.psf_px, "geometry_rotation_deg": T.extra.get("geometry_rotation_deg")})})
            count[lab["contrast_cause"]] += 1
            scount[(s, lab["contrast_cause"])] += 1
            kcount[kind] += 1
            tcount[c["type"]] = tcount.get(c["type"], 0) + 1
            accepted += 1
        if n_scenes % 50 == 0:
            print(f"[w{wid}] scenes {n_scenes} examples {sum(count.values())}/{n_target} {count} {time.time() - t0:.0f}s", flush=True)
    shard = out_dir / f".{split}_w{wid:02d}"
    with open(str(shard) + ".jsonl", "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    with open(str(shard) + "_meta.jsonl", "w") as fh:
        for m in metas:
            fh.write(json.dumps(m) + "\n")
    return {"worker": wid, "scenes": n_scenes, "examples": len(recs), "count": count, "kinds": kcount, "types": tcount,
            "seconds": round(time.time() - t0, 1)}


def main():
    a = parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    per = [a.n_examples // a.workers + (1 if k < a.n_examples % a.workers else 0) for k in range(a.workers)]
    jobs = [(a.split, k, per[k], a.out_dir, a.n) + ((str(a.config),) if a.config else ()) for k in range(a.workers)]
    t0 = time.time()
    if a.workers == 1:
        res = [worker(jobs[0])]
    else:
        with Pool(a.workers) as pool:
            res = pool.map(worker, jobs, chunksize=1)
    recs, metas = [], []
    for k in range(a.workers):
        shard = a.out_dir / f".{a.split}_w{k:02d}"
        recs += [json.loads(l) for l in open(str(shard) + ".jsonl")]
        metas += [json.loads(l) for l in open(str(shard) + "_meta.jsonl")]
        os.remove(str(shard) + ".jsonl"); os.remove(str(shard) + "_meta.jsonl")
    perm = np.random.default_rng(SEED_BASE[a.split]).permutation(len(recs))
    with open(a.out_dir / f"{a.split}.jsonl", "w") as fh:
        for i in perm:
            fh.write(json.dumps(recs[i]) + "\n")
    with open(a.out_dir / f"{a.split}_meta.jsonl", "w") as fh:
        for i in perm:
            fh.write(json.dumps(metas[i]) + "\n")
    tot = {c: sum(r["count"][c] for r in res) for c in TARGET_FRACTIONS}
    kinds_tot = {k: sum(r["kinds"][k] for r in res) for k in KIND_WEIGHTS}
    types_tot = {}
    for r in res:
        for k, v in r["types"].items():
            types_tot[k] = types_tot.get(k, 0) + v
    summary = {"split": a.split, "n_examples": len(recs), "class_counts": tot, "kind_counts": kinds_tot,
               "type_counts": types_tot,
               "scenes": sum(r["scenes"] for r in res), "workers": a.workers, "wall_s": round(time.time() - t0, 1),
               "cpu_s": round(sum(r["seconds"] for r in res), 1), "train_overrides": TRAIN_OVERRIDES,
               "shift": {k: v for k, v in SHIFT.items()} if a.split == "shifted" else None,
               "target_fractions": TARGET_FRACTIONS, "kind_weights": KIND_WEIGHTS}
    if a.config:
        import hashlib
        summary["sim_config"] = {"path": a.config.name, "md5": hashlib.md5(a.config.read_bytes()).hexdigest()}
    with open(a.out_dir / f"{a.split}_summary.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    print("[done]", json.dumps(summary), flush=True)


if __name__ == "__main__":
    sys.exit(main())
