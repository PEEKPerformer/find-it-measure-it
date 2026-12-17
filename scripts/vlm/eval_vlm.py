#!/usr/bin/env python3
"""Score the contrast explainer and its baselines on sim val, sim shifted and the real test set.

Every number in docs/findings/vlm_contrast_explainer.md comes from the files this script writes:
  outputs/vlm/eval/eval.json        all metrics
  outputs/vlm/eval/eval_tables.md   the same as markdown tables
  outputs/vlm/eval/worst_misses.png real features the tuned model got wrong, most confident first

Inputs (missing ones are skipped):
  --sim-meta DIR        {train,val,shifted}_meta.jsonl from make_sim_vlm_data.py (synthetic)
  --sim-pred DIR        DIR/{val,shifted}/predictions_{adapter,base}.jsonl from hpc/vlm_infer.sbatch
  --real-data DIR       outputs/vlm/real_data (make_real_vlm_data.py)
  --real-pred DIR       DIR/{tuned,base}_{A,B}.jsonl from infer_vlm_local.py
  --rule FILE           outputs/vlm/rule_thresholds.json (fit_rule_baseline.py, sim train only)

Accuracy intervals are exact (Clopper-Pearson) 95 % binomial intervals. Paired comparisons between
two predictors on the same examples use the exact McNemar test (two-sided binomial on the discordant
pairs). Unparseable replies count as wrong. On the real set the subsample is stratified (at most 40
features per field and reference class), so the raw subsample accuracy over-weights rare classes; a
population-weighted accuracy (each stratum weighted by its share of all features) is reported too.
"""
from __future__ import annotations

import argparse
import json
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["topography", "composition", "both", "undetermined"]
CONFS = ["high", "medium", "low"]


def load(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def cp(k, n, a=0.05):
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return [round(lo, 3), round(hi, 3)]


def acc(y, p, w=None):
    y, p = list(y), list(p)
    k, n = sum(a == b for a, b in zip(y, p)), len(y)
    out = {"n": n, "k": k, "acc": round(k / n, 4) if n else None, "ci95": cp(k, n)}
    if w is not None and n:
        w = np.asarray(w, float)
        out["acc_pop_weighted"] = round(float(np.sum(w * (np.array(y) == np.array(p))) / w.sum()), 4)
    rec = [sum(a == b for a, b in zip(y, p) if a == c) / max(1, sum(a == c for a in y)) for c in CLASSES if c in y]
    out["macro_recall"] = round(float(np.mean(rec)), 4) if rec else None
    return out


def per_class(y, p):
    out = {}
    for c in CLASSES:
        idx = [i for i, a in enumerate(y) if a == c]
        if idx:
            k = sum(p[i] == c for i in idx)
            out[c] = {"n": len(idx), "k": k, "recall": round(k / len(idx), 3), "ci95": cp(k, len(idx))}
    return out


def confusion(y, p):
    cols = CLASSES + ["unparsed"]
    m = {g: {c: 0 for c in cols} for g in CLASSES}
    for a, b in zip(y, p):
        m[a][b if b in CLASSES else "unparsed"] += 1
    return m


def mcnemar(y, a, b):
    ra = [x == g for x, g in zip(a, y)]
    rb = [x == g for x, g in zip(b, y)]
    n01 = sum((not i) and j for i, j in zip(ra, rb))   # a wrong, b right
    n10 = sum(i and (not j) for i, j in zip(ra, rb))   # a right, b wrong
    pv = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return {"a_right_b_wrong": n10, "a_wrong_b_right": n01, "p_exact": round(float(pv), 4)}


def parse_reply(raw):
    import re
    if raw is None:
        return {}
    t = raw.strip()
    if "</think>" in t:
        t = t.split("</think>")[-1]
    s, e = t.find("{"), t.rfind("}")
    if s != -1 and e > s:
        try:
            o = json.loads(t[s:e + 1])
            if isinstance(o, dict):
                return o
        except json.JSONDecodeError:
            pass
    m = re.search(r'"contrast_cause"\s*:\s*"([A-Za-z_]+)"', t)
    return {"contrast_cause": m.group(1)} if m else {}


def norm_sim_preds(rows):
    return {r["id"]: {"pred": r.get("pred_cause"), "raw": r.get("raw"), "obj": parse_reply(r.get("raw"))} for r in rows}


def norm_local_preds(rows):
    return {r["id"]: {"pred": r.get("pred"), "raw": r.get("raw"), "obj": parse_reply(r.get("raw"))} for r in rows}


def rule_predict(st, thr):
    sz, su, ez = (st.get(k) for k in ("slope_z", "sum_z", "eds_z"))
    T = sz is not None and sz >= thr["t"]
    C1 = su is not None and abs(su) >= thr["c"] and (sz is None or sz < thr["r"] * abs(su))
    C2 = ez is not None and abs(ez) >= thr["e"]
    C = C1 or C2
    return "both" if T and C else "topography" if T else "composition" if C else "undetermined"


CHANNEL_NAMES = ("SE", "BSD sum", "BSD slope x/y", "BSD slope x", "BSD slope y", "EDS", "AFM height")


def cites_missing(obj, shown):
    """Fraction of evidence strings that open with a channel name the model was NOT shown."""
    ev = obj.get("evidence") if isinstance(obj.get("evidence"), list) else []
    bad = 0
    for e in ev:
        if not isinstance(e, str):
            continue
        name = next((c for c in sorted(CHANNEL_NAMES, key=len, reverse=True) if e.startswith(c)), None)
        if name is None:
            continue
        need = ["BSD slope x", "BSD slope y"] if name == "BSD slope x/y" else [name]
        bad += any(n not in shown for n in need)
    return bad, len(ev)


def conf_table(y, preds):
    out = {}
    for c in CONFS:
        idx = [i for i, pr in enumerate(preds) if pr["obj"].get("confidence") == c]
        k = sum(preds[i]["pred"] == y[i] for i in idx)
        out[c] = {"n": len(idx), "k": k, "acc": round(k / len(idx), 3) if idx else None, "ci95": cp(k, len(idx))}
    return out


# ----------------------------------------------------------------------------- sim

def eval_sim(a, thr, res):
    train = load(a.sim_meta / "train_meta.jsonl")
    maj = Counter(m["label"]["contrast_cause"] for m in train).most_common(1)[0][0] if train else "undetermined"
    res["train_majority"] = maj
    for split in ("train", "val", "shifted"):
        meta = train if split == "train" else load(a.sim_meta / f"{split}_meta.jsonl")
        if meta is None:
            continue
        w = np.array([m["minor_um"] for m in meta])
        res["sim_dataset"][split] = {
            "n": len(meta), "class": dict(Counter(m["label"]["contrast_cause"] for m in meta)),
            "confidence": dict(Counter(m["label"]["confidence"] for m in meta)),
            "next_measurement": dict(Counter(m["label"]["next_measurement"] for m in meta)),
            "kind": dict(Counter(m["kind"] for m in meta)), "type": dict(Counter(m["type"] for m in meta)),
            "subset": dict(Counter(m["subset"] for m in meta)),
            "sim_cause_vs_label": {sc: dict(Counter(m["label"]["contrast_cause"] for m in meta if m["sim_cause"] == sc))
                                   for sc in sorted(set(str(m["sim_cause"]) for m in meta))},
            "minor_um_bins": {"<0.25": int((w < 0.25).sum()), "0.25-8": int(((w >= 0.25) & (w <= 8)).sum()),
                              ">8": int((w > 8).sum())},
            "minor_um_quantiles": [round(float(q), 3) for q in np.quantile(w, [0.05, 0.25, 0.5, 0.75, 0.95])],
            "shifts": dict(Counter("+".join(m["shifts"]) for m in meta)) if split == "shifted" else None}
        if split == "train":
            continue
        ids = [m["id"] for m in meta]
        y = [m["label"]["contrast_cause"] for m in meta]
        R = {"n": len(meta), "class_counts": dict(Counter(y)),
             "subset_counts": dict(Counter(m["subset"] for m in meta)),
             "kind_counts": dict(Counter(m["kind"] for m in meta))}
        preds = {"majority": [maj] * len(y)}
        if thr:
            preds["rule"] = [rule_predict(m["stats"], thr) for m in meta]
        models = {}
        for tag, name in (("adapter", "tuned"), ("base", "base")):
            rows = load(a.sim_pred / split / f"predictions_{tag}.jsonl")
            if rows:
                P = norm_sim_preds(rows)
                if all(i in P for i in ids):
                    models[name] = [P[i] for i in ids]
                    preds[name] = [P[i]["pred"] for i in ids]
        R["accuracy"] = {k: acc(y, p) for k, p in preds.items()}
        R["per_class"] = {k: per_class(y, p) for k, p in preds.items()}
        srecs = {r["id"]: r for r in (load(a.sim_data / f"{split}.jsonl") or [])}
        if srecs:
            for name, P in models.items():
                b = [cites_missing(pp["obj"], [im["label"] for im in srecs[i]["images"]]) for pp, i in zip(P, ids)]
                R.setdefault("evidence_cites_missing_channel", {})[name] = {
                    "strings": sum(x[1] for x in b), "citing_missing": sum(x[0] for x in b),
                    "examples_with_any": sum(x[0] > 0 for x in b)}
        if "tuned" in models:
            T = models["tuned"]
            R["confusion_tuned"] = confusion(y, preds["tuned"])
            R["tuned_confidence_vs_correct"] = conf_table(y, T)
            R["tuned_field_match"] = {
                f: round(float(np.mean([t["obj"].get(f) == m["label"][f] for t, m in zip(T, meta)])), 4)
                for f in ("confidence", "next_measurement")}
            R["tuned_full_answer_match"] = round(float(np.mean([
                all(t["obj"].get(f) == m["label"][f] for f in ("contrast_cause", "confidence", "next_measurement"))
                for t, m in zip(T, meta)])), 4)
            by = {}
            for s in sorted(set(m["subset"] for m in meta)):
                idx = [i for i, m in enumerate(meta) if m["subset"] == s]
                by[s] = acc([y[i] for i in idx], [preds["tuned"][i] for i in idx])
            R["tuned_by_subset"] = by
            if split == "shifted":
                bys = {}
                for s in ("blur", "noise", "rotation"):
                    idx = [i for i, m in enumerate(meta) if s in m["shifts"]]
                    bys[s] = acc([y[i] for i in idx], [preds["tuned"][i] for i in idx])
                R["tuned_by_shift"] = bys
            for other in ("rule", "base", "majority"):
                if other in preds:
                    R.setdefault("mcnemar_tuned_vs", {})[other] = mcnemar(y, preds["tuned"], preds[other])
        res["sim"][split] = R


# ----------------------------------------------------------------------------- real

def eval_real(a, thr, res, maj_train):
    metas = load(a.real_data / "real_meta.jsonl")
    if metas is None:
        return {}
    allm = {}
    for m in metas:
        allm.setdefault(m["variant"], []).append(m)
    out_models = {}
    for var in ("A", "B"):
        ms_all = allm.get(var, [])
        ms = [m for m in ms_all if m["in_subsample"]]
        strata_all = Counter((m["sample"], m["field"], m["ref"]) for m in ms_all)
        strata_sub = Counter((m["sample"], m["field"], m["ref"]) for m in ms)
        w = [strata_all[(m["sample"], m["field"], m["ref"])] / strata_sub[(m["sample"], m["field"], m["ref"])] for m in ms]
        y = [m["ref"] for m in ms]
        R = {"n_subsample": len(ms), "n_all": len(ms_all), "class_counts_subsample": dict(Counter(y)),
             "class_counts_all": dict(Counter(m["ref"] for m in ms_all)),
             "fields": dict(Counter(f"{m['sample']}/{m['field']}" for m in ms))}
        test_maj = Counter(y).most_common(1)[0][0]
        preds = {f"majority_train({maj_train})": [maj_train] * len(y),
                 f"majority_test({test_maj})": [test_maj] * len(y),
                 "features.infer_fast_only": [m["fast_rule"] for m in ms]}
        if thr:
            preds["simple_rule"] = [rule_predict(m["stats"], thr) for m in ms]
        models, partial_runs = {}, {}
        for name in ("tuned", "base"):
            rows = load(a.real_pred / f"{name}_{var}.jsonl")
            if rows:
                P = norm_local_preds(rows)
                missing = [m["id"] for m in ms if m["id"] not in P]
                if missing:
                    R.setdefault("missing_predictions", {})[name] = len(missing)
                    partial_runs[name] = P
                    continue
                models[name] = [P[m["id"]] for m in ms]
                preds[name] = [P[m["id"]]["pred"] for m in ms]
        out_models[var] = (ms, models)
        R["accuracy"] = {k: acc(y, p, w) for k, p in preds.items()}
        R["per_class"] = {k: per_class(y, p) for k, p in preds.items()}
        R["confusion"] = {k: confusion(y, preds[k]) for k in preds if k in ("tuned", "base", "features.infer_fast_only", "simple_rule")}
        fields = sorted(set(f"{m['sample']}/{m['field']}" for m in ms))
        R["per_field"] = {f: {k: acc([y[i] for i, m in enumerate(ms) if f"{m['sample']}/{m['field']}" == f],
                                     [p[i] for i, m in enumerate(ms) if f"{m['sample']}/{m['field']}" == f])
                              for k, p in preds.items()} for f in fields}
        # features whose verdict needed the slow modalities (fast-only rule disagrees with the reference)
        idx = [i for i, m in enumerate(ms) if m["slow_changed_verdict"]]
        R["slow_needed"] = {"n": len(idx), "class_counts": dict(Counter(y[i] for i in idx)),
                            "accuracy": {k: acc([y[i] for i in idx], [p[i] for i in idx]) for k, p in preds.items()}}
        recs = {r["id"]: r for r in (load(a.real_data / f"real_{var}.jsonl") or [])}
        for name, P in models.items():
            b = [cites_missing(pp["obj"], [im["label"] for im in recs[m["id"]]["images"]]) for pp, m in zip(P, ms)]
            R.setdefault("evidence_cites_missing_channel", {})[name] = {
                "strings": sum(x[1] for x in b), "citing_missing": sum(x[0] for x in b),
                "examples_with_any": sum(x[0] > 0 for x in b)}
            R.setdefault("confidence_vs_correct", {})[name] = conf_table(y, P)
            R.setdefault("parse_rate", {})[name] = round(float(np.mean([pp["pred"] in CLASSES for pp in P])), 4)
            nm = {}
            for c in CLASSES:
                cnt = Counter(P[i]["obj"].get("next_measurement") for i in range(len(ms)) if y[i] == c)
                if cnt:
                    nm[c] = dict(cnt)
            R.setdefault("next_measurement_by_ref", {})[name] = nm
            R.setdefault("pred_counts", {})[name] = dict(Counter(pp["pred"] for pp in P))
        # a run that stopped early (e.g. the base model) is scored on the examples it finished, paired with
        # every other predictor on exactly those examples
        for name, P in partial_runs.items():
            idx = [i for i, m in enumerate(ms) if m["id"] in P]
            if not idx:
                continue
            sub_y = [y[i] for i in idx]
            sub = {k: [p[i] for i in idx] for k, p in preds.items()}
            sub[name] = [P[ms[i]["id"]]["pred"] for i in idx]
            R.setdefault("partial", {})[name] = {
                "n": len(idx), "fields": dict(Counter(f"{ms[i]['sample']}/{ms[i]['field']}" for i in idx)),
                "class_counts": dict(Counter(sub_y)),
                "accuracy": {k: acc(sub_y, p) for k, p in sub.items()},
                "confusion": confusion(sub_y, sub[name]),
                "pred_counts": dict(Counter(sub[name])),
                "mcnemar_tuned_vs": mcnemar(sub_y, sub["tuned"], sub[name]) if "tuned" in sub else None}
        # agreement with the project's own fast-channel verdict (features.infer without AFM/EDS): the real-data
        # analog of the sim label, which is also "what the channels shown support"
        fr = [m["fast_rule"] for m in ms]
        R["agreement_with_fast_only_verdict"] = {k: acc(fr, p) for k, p in preds.items() if k != "features.infer_fast_only"}
        if "tuned" in preds:
            R["mcnemar_tuned_vs"] = {k: mcnemar(y, preds["tuned"], p) for k, p in preds.items() if k != "tuned"}
        # measured crop statistics, real vs sim val (same channels): a direct look at the domain gap
        if a.sim_meta.joinpath("val_meta.jsonl").exists():
            sv = load(a.sim_meta / "val_meta.jsonl")
            q = lambda v: [round(float(x), 2) for x in np.quantile(v, [0.1, 0.5, 0.9])] if len(v) else None
            gap = {}
            for st in ("slope_z", "sum_z", "eds_z", "se_z"):
                rv = [m["stats"][st] for m in ms_all if m["stats"].get(st) is not None]
                sv_ = [m["stats"][st] for m in sv if m["stats"].get(st) is not None]
                if rv:
                    gap[st] = {"real_q10_50_90": q(np.abs(rv) if st != "slope_z" else rv),
                               "sim_val_q10_50_90": q(np.abs(sv_) if st != "slope_z" else sv_),
                               "n_real": len(rv), "n_sim": len(sv_)}
            R["stat_gap"] = gap
            # per class: real reference class vs sim training label (examples that show both sum and slopes)
            tr = load(a.sim_meta / "train_meta.jsonl") or []
            q3 = lambda v: [round(float(x), 2) for x in np.quantile(v, [0.25, 0.5, 0.75])] if len(v) else None
            byc = {}
            for c in CLASSES:
                rr = [m for m in ms_all if m["ref"] == c and m["stats"].get("sum_z") is not None
                      and m["stats"].get("slope_z") is not None]
                ss = [m for m in tr if m["label"]["contrast_cause"] == c and m["stats"].get("sum_z") is not None
                      and m["stats"].get("slope_z") is not None]
                if rr:
                    byc[c] = {"real_n": len(rr), "sim_train_n": len(ss),
                              "real_sum_z_q25_50_75": q3([m["stats"]["sum_z"] for m in rr]),
                              "sim_sum_z_q25_50_75": q3([m["stats"]["sum_z"] for m in ss]),
                              "real_frac_sum_z_below_-3": round(float(np.mean([m["stats"]["sum_z"] < -3 for m in rr])), 3),
                              "sim_frac_sum_z_below_-3": round(float(np.mean([m["stats"]["sum_z"] < -3 for m in ss])), 3),
                              "real_slope_z_q25_50_75": q3([m["stats"]["slope_z"] for m in rr]),
                              "sim_slope_z_q25_50_75": q3([m["stats"]["slope_z"] for m in ss])}
            R["stat_by_class"] = byc
        # rule baselines on every feature (no model run needed)
        ya = [m["ref"] for m in ms_all]
        R["all_features"] = {"features.infer_fast_only": acc(ya, [m["fast_rule"] for m in ms_all])}
        if thr:
            R["all_features"]["simple_rule"] = acc(ya, [rule_predict(m["stats"], thr) for m in ms_all])
        res["real"][var] = R
    return out_models


def worst_misses_figure(a, out_models, path, n_show=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    cands = []
    for var, (ms, models) in out_models.items():
        if "tuned" not in models:
            continue
        for m, P in zip(ms, models["tuned"]):
            if P["pred"] != m["ref"]:
                rank = CONFS.index(P["obj"].get("confidence")) if P["obj"].get("confidence") in CONFS else 3
                cands.append((rank, -m["ref_confidence"], m["id"], var, m, P))
    cands.sort(key=lambda t: t[:3])
    chosen, per_field, seen = [], Counter(), set()
    for c in cands:
        m = c[4]
        f = f"{m['sample']}/{m['field']}"
        if per_field[f] >= 3 or m["feature_id"] in seen:
            continue
        chosen.append(c)
        per_field[f] += 1
        seen.add(m["feature_id"])
        if len(chosen) == n_show:
            break
    if not chosen:
        return []
    recs = {}
    for var in ("A", "B"):
        for r in load(a.real_data / f"real_{var}.jsonl") or []:
            recs[r["id"]] = r
    ncol = 5
    fig = plt.figure(figsize=(ncol * 2.0, len(chosen) * 2.75))
    gs = fig.add_gridspec(len(chosen) * 2, ncol, height_ratios=[1.0, 0.38] * len(chosen), hspace=0.08, wspace=0.04)
    out = []
    for r_i, (_, _, fid, var, m, P) in enumerate(chosen):
        rec = recs[fid]
        for k in range(ncol):
            ax = fig.add_subplot(gs[2 * r_i, k])
            ax.axis("off")
            if k < len(rec["images"]):
                im = rec["images"][k]
                ax.imshow(Image.open(a.real_data / im["path"]), cmap="gray", vmin=0, vmax=255)
                ax.set_title(im["label"], fontsize=7, pad=2)
        ax = fig.add_subplot(gs[2 * r_i + 1, :])
        ax.axis("off")
        o = P["obj"]
        ev = "; ".join(o.get("evidence", [])) if isinstance(o.get("evidence"), list) else str(o.get("evidence"))
        txt = (f"{m['feature_id']} [{var}] {m['kind']}, minor axis {m['minor_um']:.2f} um | reference: {m['ref']} "
               f"(table conf {m['ref_confidence']:.2f}; basis: {m['ref_basis']}) | model: {P['pred']} ({o.get('confidence')}), "
               f"next: {o.get('next_measurement')}\nmodel evidence: {ev}")
        ax.text(0, 0.95, "\n".join(textwrap.fill(t, 175) for t in txt.split("\n")), fontsize=6.3, va="top", family="monospace")
        out.append({"id": fid, "ref": m["ref"], "pred": P["pred"], "confidence": o.get("confidence"),
                    "evidence": o.get("evidence"), "next": o.get("next_measurement"), "kind": m["kind"],
                    "minor_um": m["minor_um"], "ref_basis": m["ref_basis"], "ref_confidence": m["ref_confidence"]})
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- markdown

def md_tables(res):
    L = []
    for split, D in res.get("sim_dataset", {}).items():
        L.append(f"## Sim dataset {split}: n={D['n']}\n")
        for k in ("class", "confidence", "next_measurement", "kind", "type", "subset", "minor_um_bins",
                  "minor_um_quantiles", "shifts", "sim_cause_vs_label"):
            if D.get(k) is not None:
                L.append(f"- {k}: {D[k]}")
        L.append("")
    fmt_ci = lambda d: f"{d['acc']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]" if d.get("acc") is not None else "n/a"
    for split, R in res["sim"].items():
        L.append(f"## Sim {split} (n={R['n']}, classes {R['class_counts']})\n")
        L.append("| predictor | accuracy [95% CI] | macro recall | " + " | ".join(f"recall {c}" for c in CLASSES) + " |")
        L.append("|---|---|---|" + "---|" * len(CLASSES))
        for k, d in R["accuracy"].items():
            pc = R["per_class"][k]
            L.append(f"| {k} | {fmt_ci(d)} | {d['macro_recall']:.3f} | " +
                     " | ".join(f"{pc[c]['recall']:.2f} ({pc[c]['k']}/{pc[c]['n']})" if c in pc else "-" for c in CLASSES) + " |")
        if "tuned_field_match" in R:
            L.append(f"\nTuned: confidence field match {R['tuned_field_match']['confidence']}, next_measurement match "
                     f"{R['tuned_field_match']['next_measurement']}, all three fields {R['tuned_full_answer_match']}.")
            L.append("\nTuned accuracy by channel subset: " + ", ".join(
                f"{s} {d['acc']:.2f} (n={d['n']})" for s, d in R["tuned_by_subset"].items()))
            if "tuned_by_shift" in R:
                L.append("\nTuned accuracy by shift present: " + ", ".join(
                    f"{s} {fmt_ci(d)} (n={d['n']})" for s, d in R["tuned_by_shift"].items()))
            L.append("\nTuned confidence vs correctness: " + ", ".join(
                f"{c}: {d['acc']} (n={d['n']})" for c, d in R["tuned_confidence_vs_correct"].items()))
            L.append("\nMcNemar tuned vs: " + ", ".join(f"{k} {v}" for k, v in R.get("mcnemar_tuned_vs", {}).items()))
            for name, d in R.get("evidence_cites_missing_channel", {}).items():
                L.append(f"\n{name} evidence strings naming a channel that was not shown: {d['citing_missing']} of "
                         f"{d['strings']} ({d['examples_with_any']} examples)")
            L.append("\nConfusion (tuned; rows reference, columns prediction):\n")
            L.append("| ref \\ pred | " + " | ".join(CLASSES + ["unparsed"]) + " |")
            L.append("|---|" + "---|" * 5)
            for g, row in R["confusion_tuned"].items():
                L.append(f"| {g} | " + " | ".join(str(row[c]) for c in CLASSES + ["unparsed"]) + " |")
        L.append("")
    for var, R in res["real"].items():
        L.append(f"## Real variant {var} (subsample n={R['n_subsample']} of {R['n_all']}; fields {R['fields']})\n")
        L.append(f"Reference classes in subsample: {R['class_counts_subsample']}; all features: {R['class_counts_all']}\n")
        L.append("| predictor | accuracy [95% CI] | pop-weighted acc | macro recall | " + " | ".join(f"recall {c}" for c in CLASSES) + " |")
        L.append("|---|---|---|---|" + "---|" * len(CLASSES))
        for k, d in R["accuracy"].items():
            pc = R["per_class"][k]
            L.append(f"| {k} | {fmt_ci(d)} | {d.get('acc_pop_weighted', float('nan')):.3f} | {d['macro_recall']:.3f} | " +
                     " | ".join(f"{pc[c]['recall']:.2f} ({pc[c]['k']}/{pc[c]['n']}) [{pc[c]['ci95'][0]:.2f}, {pc[c]['ci95'][1]:.2f}]"
                                if c in pc else "-" for c in CLASSES) + " |")
        L.append("\nPer field accuracy: ")
        for f, d in R["per_field"].items():
            L.append(f"- {f}: " + ", ".join(f"{k} {fmt_ci(v)} (n={v['n']})" for k, v in d.items()))
        sn = R["slow_needed"]
        L.append(f"\nFeatures whose verdict needed AFM/EDS (fast-only rule disagrees with reference): n={sn['n']}, "
                 f"classes {sn['class_counts']}")
        L.append("- " + ", ".join(f"{k} {fmt_ci(v)}" for k, v in sn["accuracy"].items()))
        for name, d in R.get("partial", {}).items():
            L.append(f"\n**{name}: partial run**, scored on the {d['n']} examples it finished ({d['fields']}; classes "
                     f"{d['class_counts']}); every predictor on the same examples: " + ", ".join(
                         f"{k} {fmt_ci(v)}" for k, v in d["accuracy"].items()))
            L.append(f"\n{name} prediction counts there: {d['pred_counts']}; McNemar tuned vs {name}: {d['mcnemar_tuned_vs']}")
        L.append("\nAgreement with the fast-only features.infer verdict (target = that verdict): " + ", ".join(
            f"{k} {fmt_ci(v)}" for k, v in R["agreement_with_fast_only_verdict"].items()))
        if "mcnemar_tuned_vs" in R:
            L.append("\nMcNemar tuned vs: " + "; ".join(f"{k} {v}" for k, v in R["mcnemar_tuned_vs"].items()))
        for name, ct in R.get("confidence_vs_correct", {}).items():
            L.append(f"\n{name} stated confidence vs correctness: " + ", ".join(
                f"{c}: {d['acc']} {d['ci95']} (n={d['n']})" for c, d in ct.items()))
        for name, d in R.get("evidence_cites_missing_channel", {}).items():
            L.append(f"\n{name} evidence strings naming a channel that was not shown: {d['citing_missing']} of "
                     f"{d['strings']} ({d['examples_with_any']} examples)")
        for name, pcnt in R.get("pred_counts", {}).items():
            L.append(f"\n{name} prediction counts: {pcnt}; parse rate {R['parse_rate'][name]}")
        for name, nm in R.get("next_measurement_by_ref", {}).items():
            L.append(f"\n{name} next_measurement by reference class: {nm}")
        for name, cm in R["confusion"].items():
            L.append(f"\nConfusion ({name}; rows reference, columns prediction):\n")
            L.append("| ref \\ pred | " + " | ".join(CLASSES + ["unparsed"]) + " |")
            L.append("|---|" + "---|" * 5)
            for g, row in cm.items():
                if sum(row.values()):
                    L.append(f"| {g} | " + " | ".join(str(row[c]) for c in CLASSES + ["unparsed"]) + " |")
        if "stat_gap" in R:
            L.append("\nMeasured crop statistics (|z| except slope_z; q10/q50/q90), real (all features) vs sim val: " +
                     "; ".join(f"{k}: real {v['real_q10_50_90']} vs sim {v['sim_val_q10_50_90']}" for k, v in R["stat_gap"].items()))
        for c, d in R.get("stat_by_class", {}).items():
            L.append(f"\n- {c}: real n={d['real_n']} sum_z q25/50/75 {d['real_sum_z_q25_50_75']} (frac < -3: "
                     f"{d['real_frac_sum_z_below_-3']}), slope_z {d['real_slope_z_q25_50_75']} | sim train n={d['sim_train_n']} "
                     f"sum_z {d['sim_sum_z_q25_50_75']} (frac < -3: {d['sim_frac_sum_z_below_-3']}), slope_z {d['sim_slope_z_q25_50_75']}")
        L.append("\nRule baselines on every feature (not only the subsample): " + ", ".join(
            f"{k} {fmt_ci(v)} (n={v['n']})" for k, v in R["all_features"].items()))
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim-meta", type=Path, default=ROOT / "outputs/vlm/sim_meta")
    ap.add_argument("--sim-data", type=Path, default=ROOT / "outputs/vlm/sim_data")
    ap.add_argument("--sim-pred", type=Path, default=ROOT / "outputs/vlm/cluster_real_r16/infer")
    ap.add_argument("--real-data", type=Path, default=ROOT / "outputs/vlm/real_data")
    ap.add_argument("--real-pred", type=Path, default=ROOT / "outputs/vlm/real_pred")
    ap.add_argument("--rule", type=Path, default=ROOT / "outputs/vlm/rule_thresholds.json")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/vlm/eval")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    thr = json.loads(a.rule.read_text())["thresholds"] if a.rule.exists() else None
    res = {"rule_thresholds": thr, "sim_dataset": {}, "sim": {}, "real": {}}
    eval_sim(a, thr, res)
    out_models = eval_real(a, thr, res, res.get("train_majority", "undetermined"))
    res["worst_misses"] = worst_misses_figure(a, out_models, a.out / "worst_misses.png") if out_models else []
    (a.out / "eval.json").write_text(json.dumps(res, indent=1))
    (a.out / "eval_tables.md").write_text(md_tables(res))
    print(md_tables(res))


if __name__ == "__main__":
    main()
