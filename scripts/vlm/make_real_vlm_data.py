#!/usr/bin/env python3
"""Real test set for the contrast-explainer VLM (LOCAL ONLY: sponsor-derived images never leave the Mac).

Every non-matrix feature of the cross-modal feature tables (`fimi.features.load_features`) is
rendered with `fimi.vlm_data.render_feature`, the function used for the simulated training data,
on the feature module's work grid (reference SE raster; wire binned 4x4). Channels:

  variant A ("fast")       brass, polymer: SE, BSD sum, BSD slope x, BSD slope y
                           (`fimi.bsd.reconstruct` defaults, registered to the work grid);
                           wire (no quadrants): SE only
  variant B ("fast+EDS")   variant A plus the registered EDS coordinate, where EDS is registered:
                           brass (Zn K fraction, fimi.eds.classify) and wire (Nb/(Nb+Cu)); not polymer
                           (its EDS has no registration transform, registration.md)

Reference label = the table's all-modality verdict `contrast_cause` (AFM, FIRE and EDS included).
Rule baselines stored per feature: `fimi.features.infer` with the slow modalities withheld
(A: drop afm+eds; B: drop afm) and `vlm_data.measured_stats` for the simple threshold rule.

Deterministic subsample for the (slow, ~8 s/example) llama.cpp runs: within each (field, reference
class) the features are ordered by sha1(feature_id) and the first CAP are kept. Decided from class
counts only, before any model output was seen.

Outputs (outputs/vlm/real_data/, gitignored outputs/):
  real_A.jsonl, real_B.jsonl            subsample, dataset contract ("answer" holds the reference)
  real_A_all.jsonl, real_B_all.jsonl    every feature
  real_meta.jsonl                       per feature and variant: reference, table columns, rule outputs
  images/<variant>/<feature_id>_<i>.png
  real_summary.json                     class counts (all and subsample)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from fimi import bsd
from fimi import features as F
from fimi import vlm_data as V
from fimi.io import load_sample
from fimi.registration import registered

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "vlm" / "real_data"
CAP = 40
EDS_FIELDS = {("brass", "main"): "main", ("wire", "60um"): "60um"}


def eds_coordinate(s, key):
    from fimi import eds as edsmod
    cl = edsmod.classify(s, EDS_FIELDS[key])
    if s.name == "brass":
        coord = np.asarray(cl.maps["zn_fraction"], float)
    else:
        nb, cu = (np.asarray(cl.maps[e], float) for e in ("Nb", "Cu"))
        coord = nb / (nb + cu + 1e-3)
    H, W = coord.shape
    x0, x1, y0, y1 = cl.extent
    px = abs(x1 - x0) / (W - 1)
    return cl, coord, px


def field_channels(sample: str, fld: str, log):
    s = load_sample(sample)
    ref, work, b = F.work_grid(s, fld)
    px = abs(work.pixel_size[0])
    ch = {"SE": np.asarray(work.data, float)}
    key = (sample, fld)
    info = {"work_px_um": px, "bin": b}
    if key in F.BSD_FIELDS:
        t = time.time()
        r = bsd.reconstruct(s, fld)
        for lab, arr in V.bsd_display_channels(r).items():
            ch[lab] = registered(r.grid, work, s, data=arr, order=1, local=True, min_grade="usable")
        info["bsd"] = {"geometry_azimuths": r.geometry.azimuth_deg, "leak_applied": r.info["leak"]["applied"],
                       "slope_noise_per_px": r.info["slope_noise_per_px_per_gain"], "seconds": round(time.time() - t, 1)}
        log(f"BSD reconstruct {time.time() - t:.0f}s")
    noise = {}
    if key in EDS_FIELDS:
        t = time.time()
        cl, coord, epx = eds_coordinate(s, key)
        ch["EDS"] = registered(cl.to_channel("vlm_coord", coord), work, s, order=1, local=True, min_grade="usable")
        noise["EDS"] = (V.noise_sigma(coord), epx)
        info["eds"] = {"native_px_um": epx, "native_noise": noise["EDS"][0], "shape": list(coord.shape),
                       "seconds": round(time.time() - t, 1)}
        log(f"EDS {time.time() - t:.0f}s, native px {epx:.3f} um, noise {noise['EDS'][0]:.4f}")
    return s, work, b, px, ch, noise, info


def variants(key):
    a = ["SE"] + (["BSD sum", "BSD slope x", "BSD slope y"] if key in F.BSD_FIELDS else [])
    out = {"A": a}
    if key in EDS_FIELDS:
        out["B"] = a + ["EDS"]
    return out


def sha_order(fid: str) -> str:
    return hashlib.sha1(fid.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    recs = {"A": [], "B": []}
    metas = []
    fields_info = {}
    for sample, fld in F.FIELDS:
        key = (sample, fld)
        log = lambda m: print(f"[real {sample}/{fld}] {m}", flush=True)
        t0 = time.time()
        s, work, b, px, ch, noise, finfo = field_channels(sample, fld, log)
        df, lab = F.load_features(sample, fld)
        df = df[df.kind != "matrix"].reset_index(drop=True)
        fast = {v: F.infer(df, drop=d) for v, d in (("A", ("afm", "eds")), ("B", ("afm",)))}
        desc = V.SAMPLE_DESCRIPTIONS[sample]
        from scipy import ndimage as ndi
        objs = ndi.find_objects(lab)
        fields_info[f"{sample}/{fld}"] = finfo | {"n_features": int(len(df))}
        for i, row in df.iterrows():
            v = int(row["label_value"])
            sl = objs[v - 1]
            if sl is None:
                log(f"feature {row['feature_id']} has no pixels in the label image; skipped")
                continue
            r0, r1 = sl[0].start // b, -(-sl[0].stop // b)
            c0, c1 = sl[1].start // b, -(-sl[1].stop // b)
            sub = lab[r0 * b: r1 * b, c0 * b: c1 * b] == v
            if b > 1:
                sub = F._bin(sub.astype(float), b) > 0.25
                if not sub.any():
                    sub = F._bin((lab[r0 * b: r1 * b, c0 * b: c1 * b] == v).astype(float), b) > 0
            mask = np.zeros(work.shape, bool)
            mask[r0: r0 + sub.shape[0], c0: c0 + sub.shape[1]] = sub[: work.shape[0] - r0, : work.shape[1] - c0]
            geo = V.mask_geometry(mask, px)
            for var, labels in variants(key).items():
                chans = {k: ch[k] for k in labels}
                imgs, info = V.render_feature(chans, mask, px, noise=noise, bbox=geo["bbox"], return_crops=True)
                st = V.measured_stats(info["crops"], info["mask_crop"], info["f"], info["sigma_display"])
                fid = row["feature_id"]
                d = a.out / "images" / var
                d.mkdir(parents=True, exist_ok=True)
                images = []
                for k, (lbl, arr) in enumerate(imgs):
                    rel = f"images/{var}/{fid}_{k}.png"
                    Image.fromarray(arr).save(a.out / rel)
                    images.append({"label": lbl, "path": rel})
                q = V.build_question(labels, desc, info["fov_um"], geo, V.stable_rng(f"{fid}:{var}"))
                ref = row["contrast_cause"]
                rec = {"id": f"{fid}:{var}", "images": images, "question": q,
                       "answer": json.dumps({"contrast_cause": ref}, separators=(",", ":"))}
                recs[var].append(rec)
                fr = fast[var].loc[i]
                metas.append({
                    "id": rec["id"], "feature_id": fid, "variant": var, "sample": sample, "field": fld,
                    "kind": row["kind"], "ref": ref, "ref_confidence": float(row["confidence"]),
                    "ref_basis": row["verdict_basis"], "p_ref": {c: float(row[f"p_{c}"]) for c in V.CLASSES},
                    "fast_rule": fr["contrast_cause"], "fast_rule_confidence": float(fr["confidence"]),
                    "slow_changed_verdict": bool(fr["contrast_cause"] != ref),
                    "in_afm": bool(row["in_afm"]), "in_eds": bool(row["in_eds"]), "in_bsd": bool(row["in_bsd"]),
                    "resolvable_afm": bool(row["resolvable_afm"]), "resolvable_eds": bool(row["resolvable_eds"]),
                    "resolvable_bsd": bool(row["resolvable_bsd"]),
                    "minor_um": round(geo["minor_um"], 4), "major_um": round(geo["major_um"], 4),
                    "table_minor_um": float(row["minor_axis_um"]), "fov_um": round(info["fov_um"], 3),
                    "pixel_um": px, "stats": {k: (round(float(x), 4) if np.isfinite(x) else None) for k, x in st.items()},
                    "sha": sha_order(fid)})
        log(f"{len(df)} features rendered in {time.time() - t0:.0f}s")
    # deterministic subsample: per (field, reference class) the CAP smallest sha1 values
    meta_by_id = {m["id"]: m for m in metas}
    keep = set()
    groups = {}
    for m in metas:
        if m["variant"] == "A":
            groups.setdefault((m["sample"], m["field"], m["ref"]), []).append(m)
    for g, ms in groups.items():
        for m in sorted(ms, key=lambda m: m["sha"])[: a.cap]:
            keep.add(m["feature_id"])
    for m in metas:
        m["in_subsample"] = m["feature_id"] in keep
    for var in ("A", "B"):
        with open(a.out / f"real_{var}_all.jsonl", "w") as fh:
            for r in recs[var]:
                fh.write(json.dumps(r) + "\n")
        with open(a.out / f"real_{var}.jsonl", "w") as fh:
            for r in recs[var]:
                if meta_by_id[r["id"]]["in_subsample"]:
                    fh.write(json.dumps(r) + "\n")
    with open(a.out / "real_meta.jsonl", "w") as fh:
        for m in metas:
            fh.write(json.dumps(m) + "\n")
    summ = {"cap_per_field_class": a.cap, "fields": fields_info, "counts": {}}
    for var in ("A", "B"):
        for scope in ("all", "subsample"):
            ms = [m for m in metas if m["variant"] == var and (scope == "all" or m["in_subsample"])]
            c = {}
            for m in ms:
                k = f"{m['sample']}/{m['field']}"
                c.setdefault(k, {}).setdefault(m["ref"], 0)
                c[k][m["ref"]] += 1
            tot = {cl: sum(m["ref"] == cl for m in ms) for cl in V.CLASSES}
            summ["counts"][f"{var}_{scope}"] = {"n": len(ms), "by_class": tot, "by_field": c}
    with open(a.out / "real_summary.json", "w") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps(summ["counts"], indent=1))


if __name__ == "__main__":
    main()
