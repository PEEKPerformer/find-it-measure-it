#!/usr/bin/env python3
"""Round two of the contrast explainer: score the simulator-v2 model next to the round-one (v1) model.

Everything is scored with the round-one functions of scripts/vlm/eval_vlm.py (exact Clopper-Pearson
intervals, exact McNemar tests, the same reply parser, the same population weights), on the SAME real
subsamples that round one fixed before any model ran (outputs/vlm/real_data, not rebuilt). The
simple-rule baseline keeps its round-one thresholds (outputs/vlm/rule_thresholds.json, fitted on v1
sim train only); a rule refitted on v2 sim train is reported as a side row.

Inputs (missing ones are skipped):
  --real-data DIR     outputs/vlm/real_data (round one, fixed)
  --real-pred DIR     round-one llama.cpp predictions: tuned_{A,B}.jsonl (v1 model), base_{A,B}.jsonl
  --real-pred-r2 DIR  round-two predictions: v2_{A,B}.jsonl, mix_{A,B}.jsonl (and base_{A,B}.jsonl if
                      the paused base run was finished there)
  --v1-meta / --v2-meta DIR   {train,val,shifted}_meta.jsonl of each simulator (synthetic)
  --v1-data / --v2-data DIR   {val,shifted}.jsonl of each simulator (channel lists for faithfulness;
                      v2: text only, outputs/vlm/sim2_data, which also holds v2 train.jsonl and the
                      round-one train.jsonl as v1_train.jsonl, for the wording of the training answers)
  --sim-pred DIR      cluster bf16 predictions: <model>_on_<sim>_<split>.jsonl, model in {v1, v2, mix,
                      base}, sim in {v1, v2}, split in {val, shifted} (infer_vlm.py output rows)

Writes outputs/vlm/eval_r2/eval_r2.json and eval_r2_tables.md.

    .venv/bin/python -I scripts/vlm/eval_vlm_r2.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_vlm import (CLASSES, CONFS, acc, cites_missing, confusion, conf_table, cp, load, mcnemar,  # noqa: E402
                      norm_local_preds, norm_sim_preds, per_class, rule_predict)
from fit_rule_baseline import arrays, predict as rule_predict_vec  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("v1", "v2", "mix")
NAMES = {"v1": "v1-tuned", "v2": "v2-tuned", "mix": "mix-tuned", "base": "base (untuned)"}
WEAK_SLOPE_Z = 1.0          # "weak slopes": measured slope excess below one display-noise unit
DARK_SUM_Z = -3.0           # "strongly dark sum": round-one cut (eval_vlm.py stat_by_class)


def fmt(d):
    return f"{d['acc']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]" if d and d.get("acc") is not None else "n/a"


# ----------------------------------------------------------------------------- data-side gap statistic

def gap_stats(rows, cls_key):
    """Per class: n, fraction with sum_z < -3, fraction with sum_z < -3 AND slope_z < 1, median slope_z,
    over examples that show both the BSD sum and the slopes (round-one definition)."""
    out = {}
    for c in CLASSES:
        rr = [m for m in rows if cls_key(m) == c and m["stats"].get("sum_z") is not None
              and m["stats"].get("slope_z") is not None]
        if not rr:
            continue
        su = np.array([m["stats"]["sum_z"] for m in rr])
        sl = np.array([m["stats"]["slope_z"] for m in rr])
        k1, k2 = int((su < DARK_SUM_Z).sum()), int(((su < DARK_SUM_Z) & (sl < WEAK_SLOPE_Z)).sum())
        out[c] = {"n": len(rr), "frac_dark_sum": round(k1 / len(rr), 3), "ci_dark_sum": cp(k1, len(rr)),
                  "frac_dark_sum_weak_slope": round(k2 / len(rr), 3), "ci_dark_sum_weak_slope": cp(k2, len(rr)),
                  "median_slope_z": round(float(np.median(sl)), 2), "median_sum_z": round(float(np.median(su)), 2)}
    return out


def sim_label(m):
    return m["label"]["contrast_cause"]


def evidence_counts(metas_and_recs):
    """How the labeling rule words the BSD sum in a training set (answers are the targets)."""
    c = Counter()
    for rec in metas_and_recs:
        for e in json.loads(rec["answer"])["evidence"]:
            if e.startswith("BSD sum"):
                c[e.split(",")[0] if "explained" not in e else "BSD sum: " + e.split("explained by ")[1]] += 1
    return dict(c)


# ----------------------------------------------------------------------------- sim

def eval_sim(a, thr, thr_v2, res):
    metas, recs = {}, {}
    for sim_ in ("v1", "v2"):
        md, dd = getattr(a, f"{sim_}_meta"), getattr(a, f"{sim_}_data")
        for split in ("val", "shifted"):
            m = load(md / f"{split}_meta.jsonl")
            if m:
                metas[(sim_, split)] = m
                recs[(sim_, split)] = {r["id"]: r for r in (load(dd / f"{split}.jsonl") or [])}
    train1 = load(a.v1_meta / "train_meta.jsonl") or []
    maj = Counter(sim_label(m) for m in train1).most_common(1)[0][0] if train1 else "undetermined"
    for (sim_, split), meta in metas.items():
        ids = [m["id"] for m in meta]
        y = [sim_label(m) for m in meta]
        R = {"n": len(meta), "class_counts": dict(Counter(y))}
        preds = {"majority": [maj] * len(y)}
        if thr:
            preds["simple_rule"] = [rule_predict(m["stats"], thr) for m in meta]
        if thr_v2:
            preds["simple_rule_v2fit"] = [rule_predict(m["stats"], thr_v2) for m in meta]
        objs = {}
        for model in ("base",) + MODELS:
            rows = load(a.sim_pred / f"{model}_on_{sim_}_{split}.jsonl")
            if not rows:
                continue
            P = norm_sim_preds(rows)
            if all(i in P for i in ids):
                preds[model] = [P[i]["pred"] for i in ids]
                objs[model] = [P[i] for i in ids]
            else:
                R.setdefault("incomplete", {})[model] = sum(i not in P for i in ids)
        R["accuracy"] = {k: acc(y, p) for k, p in preds.items()}
        R["per_class"] = {k: per_class(y, p) for k, p in preds.items()}
        R["confusion"] = {k: confusion(y, preds[k]) for k in objs}
        R["confidence_vs_correct"] = {k: conf_table(y, objs[k]) for k in objs}
        R["evidence_vs_image"] = {k: evidence_vs_image(meta, objs[k]) for k in objs}
        R["mcnemar"] = {}
        for k in objs:
            if k == "base":
                continue
            R["mcnemar"][k] = {o: mcnemar(y, preds[k], preds[o]) for o in preds if o != k}
        if recs.get((sim_, split)):
            rr = recs[(sim_, split)]
            for k, P in objs.items():
                b = [cites_missing(pp["obj"], [im["label"] for im in rr[i]["images"]]) for pp, i in zip(P, ids)]
                R.setdefault("evidence_cites_missing_channel", {})[k] = {
                    "strings": sum(x[1] for x in b), "citing_missing": sum(x[0] for x in b)}
        if "shifted" == split:
            R["by_shift"] = {}
            for s in ("blur", "noise", "rotation"):
                idx = [i for i, m in enumerate(meta) if s in m["shifts"]]
                R["by_shift"][s] = {k: acc([y[i] for i in idx], [preds[k][i] for i in idx]) for k in objs}
        res["sim"][f"{sim_}_{split}"] = R


# ----------------------------------------------------------------------------- real

def dark_sum_composition(ms, objs, preds):
    """Round-one failure 1 ("a dark BSD sum is read as composition"): reference topography or
    undetermined, model says composition or both, and the model's own evidence calls the BSD sum
    'darker' as a material signal (not 'explained by relief/film'). Also counted with the measured
    crop statistic instead of the model's words (sum_z < -3)."""
    n_words = n_stat = n_shown = n_dark_ref = 0
    flags = []          # per example: this error, by the model's words (for paired tests)
    for m, o, p in zip(ms, objs, preds):
        flags.append(False)
        if m["stats"].get("sum_z") is None:
            continue
        n_shown += 1
        bad_ref = m["ref"] in ("topography", "undetermined")
        dark = m["stats"]["sum_z"] < DARK_SUM_Z
        n_dark_ref += bad_ref and dark
        if not (bad_ref and p in ("composition", "both")):
            continue
        ev = o["obj"].get("evidence") if isinstance(o["obj"].get("evidence"), list) else []
        if any(isinstance(e, str) and e.startswith("BSD sum: darker") and "explained" not in e for e in ev):
            n_words += 1
            flags[-1] = True
        n_stat += dark
    return {"examples_with_sum": n_shown, "ref_topo_or_undet_with_dark_sum": n_dark_ref,
            "by_model_words": n_words, "by_measured_sum_z": n_stat}, flags


def evidence_vs_image(metas, objs):
    """Does the model's wording about the BSD sum and slopes agree with the measured crop statistics?
    sum 'darker'/'brighter' (any reason): sign of sum_z agrees and |sum_z| >= 1; sum 'no contrast':
    |sum_z| < 3; slopes 'relief signal': slope_z >= 1; slopes 'flat within noise': slope_z < 3."""
    c = Counter()
    for m, o in zip(metas, objs):
        ev = o["obj"].get("evidence") if isinstance(o["obj"].get("evidence"), list) else []
        su, sl = m["stats"].get("sum_z"), m["stats"].get("slope_z")
        for e in ev:
            if not isinstance(e, str):
                continue
            if su is not None and e.startswith("BSD sum: darker"):
                c["sum_darker"] += 1; c["sum_darker_ok"] += su <= -1
            elif su is not None and e.startswith("BSD sum: brighter"):
                c["sum_brighter"] += 1; c["sum_brighter_ok"] += su >= 1
            elif su is not None and e.startswith("BSD sum: no contrast"):
                c["sum_none"] += 1; c["sum_none_ok"] += abs(su) < 3
            elif sl is not None and e.startswith("BSD slope x/y: relief signal"):
                c["slope_relief"] += 1; c["slope_relief_ok"] += sl >= 1
            elif sl is not None and e.startswith("BSD slope x/y: flat"):
                c["slope_flat"] += 1; c["slope_flat_ok"] += sl < 3
    return dict(c)


def eval_real(a, thr, thr_v2, res):
    metas = load(a.real_data / "real_meta.jsonl")
    if metas is None:
        return
    for var in ("A", "B"):
        ms_all = [m for m in metas if m["variant"] == var]
        ms = [m for m in ms_all if m["in_subsample"]]
        sa = Counter((m["sample"], m["field"], m["ref"]) for m in ms_all)
        ss = Counter((m["sample"], m["field"], m["ref"]) for m in ms)
        w = [sa[(m["sample"], m["field"], m["ref"])] / ss[(m["sample"], m["field"], m["ref"])] for m in ms]
        y = [m["ref"] for m in ms]
        R = {"n": len(ms), "class_counts": dict(Counter(y)), "fields": dict(Counter(f"{m['sample']}/{m['field']}" for m in ms))}
        preds = {"majority": ["undetermined"] * len(y), "features.infer_fast_only": [m["fast_rule"] for m in ms]}
        if thr:
            preds["simple_rule"] = [rule_predict(m["stats"], thr) for m in ms]
        if thr_v2:
            preds["simple_rule_v2fit"] = [rule_predict(m["stats"], thr_v2) for m in ms]
        objs, partial = {}, {}
        sources = [("v1", a.real_pred / f"tuned_{var}.jsonl")] + [(k, a.real_pred_r2 / f"{k}_{var}.jsonl") for k in ("v2", "mix")]
        base_r2 = a.real_pred_r2 / f"base_{var}.jsonl"
        sources.append(("base", base_r2 if base_r2.exists() else a.real_pred / f"base_{var}.jsonl"))
        for k, path in sources:
            rows = load(path)
            if not rows:
                continue
            P = norm_local_preds(rows)
            if all(m["id"] in P for m in ms):
                objs[k] = [P[m["id"]] for m in ms]
                preds[k] = [o["pred"] for o in objs[k]]
            else:
                partial[k] = P
        R["accuracy"] = {k: acc(y, p, w) for k, p in preds.items()}
        R["per_class"] = {k: per_class(y, p) for k, p in preds.items()}
        R["confusion"] = {k: confusion(y, preds[k]) for k in preds if k not in ("majority",)}
        R["per_field"] = {}
        for f in sorted(R["fields"]):
            idx = [i for i, m in enumerate(ms) if f"{m['sample']}/{m['field']}" == f]
            R["per_field"][f] = {k: acc([y[i] for i in idx], [p[i] for i in idx]) for k, p in preds.items()}
        idx = [i for i, m in enumerate(ms) if m["slow_changed_verdict"]]
        R["slow_needed"] = {"n": len(idx), "class_counts": dict(Counter(y[i] for i in idx)),
                            "accuracy": {k: acc([y[i] for i in idx], [p[i] for i in idx]) for k, p in preds.items()}}
        R["mcnemar"] = {}
        for k in ("v2", "mix"):
            if k in preds:
                R["mcnemar"][k] = {o: mcnemar(y, preds[k], p) for o, p in preds.items() if o != k}
        if "v1" in preds:
            R["mcnemar"]["v1"] = {o: mcnemar(y, preds["v1"], p) for o, p in preds.items() if o not in ("v1", "v2", "mix")}
        recs = {r["id"]: r for r in (load(a.real_data / f"real_{var}.jsonl") or [])}
        dark_flags = {}
        for k, P in objs.items():
            b = [cites_missing(pp["obj"], [im["label"] for im in recs[m["id"]]["images"]]) for pp, m in zip(P, ms)]
            ev = [e for pp in P for e in (pp["obj"].get("evidence") or []) if isinstance(e, str)]
            R.setdefault("evidence", {})[k] = {
                "strings": sum(x[1] for x in b), "citing_missing_channel": sum(x[0] for x in b),
                "sum_explained_by_relief": sum("explained by relief" in e for e in ev),
                "sum_explained_by_film": sum("explained by film" in e for e in ev),
                "sum_darker_as_material": sum(e.startswith("BSD sum: darker") and "explained" not in e for e in ev)}
            R.setdefault("confidence_vs_correct", {})[k] = conf_table(y, P)
            R.setdefault("evidence_vs_image", {})[k] = evidence_vs_image(ms, P)
            R.setdefault("pred_counts", {})[k] = dict(Counter(pp["pred"] for pp in P))
            R.setdefault("parse_rate", {})[k] = round(float(np.mean([pp["pred"] in CLASSES for pp in P])), 4)
            R.setdefault("dark_sum_read_as_composition", {})[k], dark_flags[k] = dark_sum_composition(ms, P, preds[k])
            nm = {}
            for c in CLASSES:
                cnt = Counter(P[i]["obj"].get("next_measurement") for i in range(len(ms)) if y[i] == c)
                if cnt:
                    nm[c] = dict(cnt)
            R.setdefault("next_measurement_by_ref", {})[k] = nm
        if "v1" in dark_flags:   # paired exact test on the error itself: a = has it in neither... see mcnemar
            no_err = [False] * len(ms)
            R["dark_sum_paired_vs_v1"] = {k: mcnemar(no_err, f, dark_flags["v1"])
                                          for k, f in dark_flags.items() if k not in ("v1", "base")}
        if "v1" in preds and "v2" in preds:
            R["v1_v2_same_answer"] = round(float(np.mean([p == q for p, q in zip(preds["v1"], preds["v2"])])), 3)
        for k, P in partial.items():
            idx = [i for i, m in enumerate(ms) if m["id"] in P]
            if not idx:
                continue
            sy = [y[i] for i in idx]
            sub = {kk: [p[i] for i in idx] for kk, p in preds.items()}
            sub[k] = [P[ms[i]["id"]]["pred"] for i in idx]
            R.setdefault("partial", {})[k] = {"n": len(idx), "accuracy": {kk: acc(sy, p) for kk, p in sub.items()},
                                              "mcnemar_vs": {kk: mcnemar(sy, sub[k], p) for kk, p in sub.items() if kk != k}}
        res["real"][var] = R


# ----------------------------------------------------------------------------- markdown

def md(res):
    L = []
    g = res.get("gap")
    if g:
        L.append("## Gap statistic (examples showing BSD sum and slopes; real = variant A, all features)\n")
        L.append("| class | set | n | sum_z < -3 | sum_z < -3 and slope_z < 1 | median slope_z | median sum_z |")
        L.append("|---|---|---|---|---|---|---|")
        for c in CLASSES:
            for s in ("v1_train", "v2_train", "real_A"):
                d = g.get(s, {}).get(c)
                if d:
                    L.append(f"| {c} | {s} | {d['n']} | {d['frac_dark_sum']:.3f} {d['ci_dark_sum']} | "
                             f"{d['frac_dark_sum_weak_slope']:.3f} {d['ci_dark_sum_weak_slope']} | {d['median_slope_z']} | {d['median_sum_z']} |")
        L.append("")
    for s, d in res.get("train_sets", {}).items():
        L.append(f"- {s}: {json.dumps(d)}")
    L.append("")
    for key, R in res["sim"].items():
        L.append(f"## Sim {key} (n={R['n']}, classes {R['class_counts']})\n")
        L.append("| predictor | accuracy [95% CI] | macro | " + " | ".join(CLASSES) + " |")
        L.append("|---|---|---|" + "---|" * 4)
        for k, d in R["accuracy"].items():
            pc = R["per_class"][k]
            L.append(f"| {NAMES.get(k, k)} | {fmt(d)} | {d['macro_recall']:.3f} | " +
                     " | ".join(f"{pc[c]['recall']:.2f}" if c in pc else "-" for c in CLASSES) + " |")
        for k, d in R.get("mcnemar", {}).items():
            L.append(f"\nMcNemar {NAMES.get(k, k)} vs: " + "; ".join(f"{o} {v}" for o, v in d.items()))
        for k, d in R.get("confidence_vs_correct", {}).items():
            L.append(f"\n{NAMES.get(k, k)} confidence vs correct: " + ", ".join(f"{c} {v['acc']} (n={v['n']})" for c, v in d.items()))
        for k, d in R.get("evidence_cites_missing_channel", {}).items():
            L.append(f"\n{NAMES.get(k, k)} evidence naming an unshown channel: {d['citing_missing']} of {d['strings']}")
        for k, d in R.get("evidence_vs_image", {}).items():
            L.append(f"\n{NAMES.get(k, k)} evidence vs measured crop: {d}")
        for s, d in (R.get("by_shift") or {}).items():
            L.append(f"\nshift {s}: " + ", ".join(f"{NAMES.get(k, k)} {fmt(v)} (n={v['n']})" for k, v in d.items()))
        for k, cm in R.get("confusion", {}).items():
            L.append(f"\nConfusion {NAMES.get(k, k)} (rows reference): " + "; ".join(
                f"{gg}: " + " ".join(str(row[c]) for c in CLASSES + ['unparsed']) for gg, row in cm.items()))
        L.append("")
    for var, R in res["real"].items():
        L.append(f"## Real variant {var} (n={R['n']}; {R['fields']}; classes {R['class_counts']})\n")
        L.append("| predictor | accuracy [95% CI] | pop | macro | " + " | ".join(CLASSES) + " |")
        L.append("|---|---|---|---|" + "---|" * 4)
        for k, d in R["accuracy"].items():
            pc = R["per_class"][k]
            L.append(f"| {NAMES.get(k, k)} | {fmt(d)} | {d.get('acc_pop_weighted', float('nan')):.3f} | {d['macro_recall']:.3f} | " +
                     " | ".join(f"{pc[c]['k']}/{pc[c]['n']}" if c in pc else "-" for c in CLASSES) + " |")
        sn = R["slow_needed"]
        L.append(f"\nVerdicts that needed AFM/EDS (n={sn['n']}, {sn['class_counts']}): " +
                 ", ".join(f"{NAMES.get(k, k)} {fmt(v)}" for k, v in sn["accuracy"].items()))
        for k, d in R.get("mcnemar", {}).items():
            L.append(f"\nMcNemar {NAMES.get(k, k)} vs: " + "; ".join(f"{o} {v}" for o, v in d.items()))
        for k, d in R.get("dark_sum_read_as_composition", {}).items():
            L.append(f"\n{NAMES.get(k, k)} dark sum read as composition: {d}")
        for k, d in R.get("dark_sum_paired_vs_v1", {}).items():
            L.append(f"\n{NAMES.get(k, k)} vs v1-tuned, dark-sum error paired (a_right = only v1 makes it): {d}")
        for k, d in R.get("evidence", {}).items():
            L.append(f"\n{NAMES.get(k, k)} evidence: {d}")
        for k, d in R.get("evidence_vs_image", {}).items():
            L.append(f"\n{NAMES.get(k, k)} evidence vs measured crop: {d}")
        for k, d in R.get("confidence_vs_correct", {}).items():
            L.append(f"\n{NAMES.get(k, k)} confidence vs correct: " + ", ".join(
                f"{c} {v['acc']} {v['ci95']} (n={v['n']})" for c, v in d.items()))
        for k, d in R.get("pred_counts", {}).items():
            L.append(f"\n{NAMES.get(k, k)} predictions: {d}; parse rate {R['parse_rate'][k]}")
        for k, d in R.get("next_measurement_by_ref", {}).items():
            L.append(f"\n{NAMES.get(k, k)} next measurement by reference: {d}")
        if "v1_v2_same_answer" in R:
            L.append(f"\nv1 and v2 give the same verdict on {R['v1_v2_same_answer']} of examples")
        L.append("\nPer field: ")
        for f, d in R["per_field"].items():
            L.append(f"- {f}: " + ", ".join(f"{NAMES.get(k, k)} {fmt(v)} (n={v['n']})" for k, v in d.items()))
        for k, cm in R["confusion"].items():
            L.append(f"\nConfusion {NAMES.get(k, k)} (rows reference, columns {CLASSES + ['unparsed']}):\n")
            L.append("| ref \\ pred | " + " | ".join(CLASSES + ["unparsed"]) + " |")
            L.append("|---|" + "---|" * 5)
            for gg, row in cm.items():
                if sum(row.values()):
                    L.append(f"| {gg} | " + " | ".join(str(row[c]) for c in CLASSES + ["unparsed"]) + " |")
        for k, d in R.get("partial", {}).items():
            L.append(f"\n{NAMES.get(k, k)} partial (n={d['n']}): " + ", ".join(f"{kk} {fmt(v)}" for kk, v in d["accuracy"].items()))
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real-data", type=Path, default=ROOT / "outputs/vlm/real_data")
    ap.add_argument("--real-pred", type=Path, default=ROOT / "outputs/vlm/real_pred")
    ap.add_argument("--real-pred-r2", type=Path, default=ROOT / "outputs/vlm/real_pred_r2")
    ap.add_argument("--v1-meta", type=Path, default=ROOT / "outputs/vlm/sim_meta")
    ap.add_argument("--v1-data", type=Path, default=ROOT / "outputs/vlm/sim_data")
    ap.add_argument("--v2-meta", type=Path, default=ROOT / "outputs/vlm/sim2_meta")
    ap.add_argument("--v2-data", type=Path, default=ROOT / "outputs/vlm/sim2_data")
    ap.add_argument("--v1-train-text", type=Path, default=ROOT / "outputs/vlm/sim2_data/v1_train.jsonl",
                    help="round-one train.jsonl (text only), for the wording of the training answers")
    ap.add_argument("--sim-pred", type=Path, default=ROOT / "outputs/vlm/cluster_sim2/sim_pred")
    ap.add_argument("--rule", type=Path, default=ROOT / "outputs/vlm/rule_thresholds.json")
    ap.add_argument("--rule-v2", type=Path, default=ROOT / "outputs/vlm/rule_thresholds_v2fit.json")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/vlm/eval_r2")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    thr = json.loads(a.rule.read_text())["thresholds"] if a.rule.exists() else None
    thr_v2 = json.loads(a.rule_v2.read_text())["thresholds"] if a.rule_v2.exists() else None
    res = {"rule_thresholds": thr, "rule_thresholds_v2fit": thr_v2, "gap": {}, "train_sets": {}, "sim": {}, "real": {}}
    for s in ("v1", "v2"):
        tr = load(getattr(a, f"{s}_meta") / "train_meta.jsonl")
        if tr:
            res["gap"][f"{s}_train"] = gap_stats(tr, sim_label)
            res["train_sets"][f"{s}_train"] = {
                "n": len(tr), "class": dict(Counter(sim_label(m) for m in tr)),
                "confidence": dict(Counter(m["label"]["confidence"] for m in tr)),
                "confounded_by": dict(Counter(m["label"].get("confounded") for m in tr)),
                "type": dict(Counter(m["type"] for m in tr)),
                "sim_cause_topography_labeled": dict(Counter(sim_label(m) for m in tr if m["sim_cause"] == "topography"))}
            trd = load(a.v1_train_text if s == "v1" else a.v2_data / "train.jsonl")
            if trd:
                res["train_sets"][f"{s}_train"]["bsd_sum_evidence"] = evidence_counts(trd)
    metas = load(a.real_data / "real_meta.jsonl")
    if metas:
        res["gap"]["real_A"] = gap_stats([m for m in metas if m["variant"] == "A"], lambda m: m["ref"])
    eval_sim(a, thr, thr_v2, res)
    eval_real(a, thr, thr_v2, res)
    (a.out / "eval_r2.json").write_text(json.dumps(res, indent=1))
    (a.out / "eval_r2_tables.md").write_text(md(res))
    print(md(res))


if __name__ == "__main__":
    main()
