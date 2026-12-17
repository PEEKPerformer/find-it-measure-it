"""Score parser predictions with the repo's own functions (runs on the Mac; no model).

All scoring functions and the rule baseline come from one frozen copy of src/fimi/query.py
(outputs/parser_llm/data/frozen/, sha256 recorded in every metrics JSON; scripts/parser_llm/frozen.py).

    .venv/bin/python -I scripts/parser_llm/score.py --pred outputs/parser_llm/runs/base_sel/zs_free --split val_sel200
    .venv/bin/python -I scripts/parser_llm/score.py --rules --split val
    .venv/bin/python -I scripts/parser_llm/score.py --table val          # collate outputs/parser_llm/metrics/val/*.json
    ... --split heldout --heldout                                        # held-out scoring needs the explicit flag

Per item: raw model text -> strict JSON? -> JSON-schema valid as emitted? -> fimi.query.validate_llm_output (the
repo's repair/reject step) -> if rejected, the spec parse(..., fallback=None) would return (clarification
"ambiguous") -> fimi.query.compare_specs against the gold spec.

Metrics (identical for every row): exact match (Clopper-Pearson 95 % CI), mean field accuracy over
fimi.query.SCORED_FIELDS and criterion micro P/R/F1 (bootstrap 95 % CI, 2000 item resamples, seed 0),
clarification_needed precision/recall (positive = gold says clarification needed; CP CIs), clarification reason
accuracy on the gold-positive items, JSON validity before repair (strict json.loads; schema-valid as emitted),
valid after repair, and latency (from the run's meta.json: batched s/request and batch-1 median).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frozen import fingerprint, live_fingerprint, load_query  # noqa: E402

_Q = load_query()   # every row is scored with the same frozen src/fimi/query.py (see frozen.py)
SCORED_FIELDS, QuerySpec, compare_specs, normalize = _Q.SCORED_FIELDS, _Q.QuerySpec, _Q.compare_specs, _Q.normalize
parse_rules, schema_errors, semantic_conflicts, validate_llm_output = (_Q.parse_rules, _Q.schema_errors,
                                                                        _Q.semantic_conflicts, _Q.validate_llm_output)

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks" / "queries"
MET = ROOT / "outputs" / "parser_llm" / "metrics"


def load_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def gold_rows(split: str) -> dict[str, dict]:
    f = {"val": "val.jsonl", "val_sel200": "val.jsonl", "val_think32": "val.jsonl", "heldout": "heldout_test.jsonl",
         "train": "train.jsonl"}[split]
    rows = {r["id"]: r for r in load_jsonl(BENCH / f)}
    if split in ("val_sel200", "val_think32"):   # fixed subsets of val (prep_data.py)
        ids = {r["id"] for r in load_jsonl(ROOT / "outputs" / "parser_llm" / "data" / f"{split}.jsonl")}
        rows = {k: v for k, v in rows.items() if k in ids}
    return rows


def clar_fallback(msg: str) -> QuerySpec:
    return normalize(QuerySpec(clarification_needed=True, clarification_reason="ambiguous",
                               clarification_question="The model output could not be validated: " + msg))


def postcheck(spec: QuerySpec) -> QuerySpec:
    """Optional semantic post-check (the one parse_rules applies): contradictions / unavailable properties."""
    if spec.clarification_needed:
        return spec
    reason, q = semantic_conflicts(spec)
    if reason:
        return normalize(QuerySpec(clarification_needed=True, clarification_reason=reason, clarification_question=q))
    return spec


def model_item(raw: str, post: bool = False) -> dict:
    strict = schema_ok = False
    try:
        obj = json.loads(raw.strip())
        strict = isinstance(obj, dict)
        schema_ok = strict and not schema_errors(obj)
    except Exception:
        pass
    spec, repairs, errs = validate_llm_output(raw)
    valid = spec is not None
    if spec is None:
        spec = clar_fallback("; ".join(errs[:2]))
    if post:
        spec = postcheck(spec)
    return {"spec": spec, "strict_json": strict, "schema_valid_raw": schema_ok, "valid_after_repair": valid,
            "n_repairs": len(repairs), "errors": errs[:3]}


# ----------------------------------------------------------------------------- statistics

def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list[float]:
    from scipy.stats import beta
    if n == 0:
        return [float("nan"), float("nan")]
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def _f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def bootstrap(items: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    n = len(items)
    mfa, f1 = [], []
    for _ in range(n_boot):
        s = [items[rng.randrange(n)] for _ in range(n)]
        mfa.append(sum(i["n_fields_ok"] for i in s) / (n * len(SCORED_FIELDS)))
        f1.append(_f1(sum(i["tp"] for i in s), sum(i["fp"] for i in s), sum(i["fn"] for i in s)))
    q = lambda v: [round(sorted(v)[int(0.025 * n_boot)], 4), round(sorted(v)[int(0.975 * n_boot) - 1], 4)]
    return {"mean_field_accuracy_ci95": q(mfa), "criteria_f1_ci95": q(f1)}


def aggregate(items: list[dict]) -> dict:
    n = len(items)
    ex = sum(i["exact"] for i in items)
    tp, fp, fn = (sum(i[k] for i in items) for k in ("tp", "fp", "fn"))
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    gpos = [i for i in items if i["gold_clar"]]
    ppos = [i for i in items if i["pred_clar"]]
    tpc = sum(1 for i in items if i["gold_clar"] and i["pred_clar"])
    out = {
        "n": n, "exact_k": ex, "exact_match": round(ex / n, 4), "exact_match_ci95": clopper_pearson(ex, n),
        "mean_field_accuracy": round(sum(i["n_fields_ok"] for i in items) / (n * len(SCORED_FIELDS)), 4),
        "field_accuracy": {f: round(sum(i["fields"][f] for i in items) / n, 4) for f in SCORED_FIELDS},
        "criteria_precision": round(prec, 4), "criteria_recall": round(rec, 4), "criteria_f1": round(_f1(tp, fp, fn), 4),
        "clar_gold_pos": len(gpos), "clar_pred_pos": len(ppos), "clar_tp": tpc,
        "clar_precision": round(tpc / len(ppos), 4) if ppos else None,
        "clar_precision_ci95": clopper_pearson(tpc, len(ppos)) if ppos else None,
        "clar_recall": round(tpc / len(gpos), 4) if gpos else None,
        "clar_recall_ci95": clopper_pearson(tpc, len(gpos)) if gpos else None,
        "clar_reason_acc_on_gold_pos": round(sum(1 for i in gpos if i["fields"]["clarification_reason"]) / len(gpos), 4) if gpos else None,
    }
    if "strict_json" in items[0]:
        for k in ("strict_json", "schema_valid_raw", "valid_after_repair"):
            out[k + "_rate"] = round(sum(i[k] for i in items) / n, 4)
    out.update(bootstrap(items))
    return out


def compare_item(rid: str, text: str, pred: QuerySpec, gold: dict, extra: dict | None = None) -> dict:
    c = compare_specs(pred, gold)
    d = {"id": rid, "text": text, "exact": bool(c["exact"]), "fields": c["fields"],
         "n_fields_ok": sum(c["fields"].values()), "tp": c["crit_tp"], "fp": c["crit_fp"], "fn": c["crit_fn"],
         "gold_clar": bool(gold["clarification_needed"]), "pred_clar": bool(pred.clarification_needed),
         "pred_summary": pred.summary(), "gold_summary": QuerySpec.from_dict(gold).summary()}
    if extra:
        d.update({k: v for k, v in extra.items() if k != "spec"})
    return d


def score_predictions(pred_dir: Path, split: str, post: bool = False) -> tuple[dict, list[dict]]:
    gold = gold_rows(split)
    preds = load_jsonl(pred_dir / "predictions.jsonl")
    if split in ("val_sel200", "val_think32") and {p["id"] for p in preds} > set(gold):
        preds = [p for p in preds if p["id"] in gold]   # a full-val run restricted to the selection subset
    assert {p["id"] for p in preds} == set(gold), f"ids of {pred_dir} do not match split {split}"
    items = []
    for p in preds:
        mi = model_item(p["raw"], post)
        it = compare_item(p["id"], gold[p["id"]]["text"], mi["spec"], gold[p["id"]]["spec"], mi)
        it["pred_json"] = mi["spec"].to_dict()
        it["gen_tokens"] = p.get("gen_tokens")
        it["stopped"] = p.get("stopped")
        items.append(it)
    m = aggregate(items)
    meta_p = pred_dir / "meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text())
        m["latency"] = {k: meta.get(k) for k in ("s_per_request_batched", "batch_size", "latency_batch1", "gen_tokens_mean",
                                                 "prompt_tokens_mean", "stopped_rate", "gpu", "peak_alloc_gb")}
    return m, items


def score_rules(split: str) -> tuple[dict, list[dict]]:
    gold = gold_rows(split)
    items, secs = [], []
    for rid, g in gold.items():
        t0 = time.perf_counter()
        pred = parse_rules(g["text"])
        secs.append(time.perf_counter() - t0)
        it = compare_item(rid, g["text"], pred, g["spec"])
        it["pred_json"] = pred.to_dict()
        items.append(it)
    m = aggregate(items)
    secs.sort()
    m["latency"] = {"s_per_request": round(sum(secs) / len(secs), 5), "median_s": round(secs[len(secs) // 2], 5),
                    "where": "Mac (Apple silicon), one Python process"}
    return m, items


def write(name: str, split: str, m: dict, items: list[dict]) -> Path:
    d = MET / split
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.json"
    fr, lv = fingerprint(), live_fingerprint()
    p.write_text(json.dumps({"name": name, "split": split, "frozen_sha256": fr, "live_sha256_at_scoring": lv,
                             "live_equals_frozen": fr == lv, "metrics": m, "items": items}, indent=1, ensure_ascii=False))
    return p


def line(name: str, m: dict) -> str:
    lat = m.get("latency") or {}
    s = lat.get("s_per_request_batched", lat.get("s_per_request"))
    b1 = (lat.get("latency_batch1") or {}).get("median_s")
    cp, cr = m.get("clar_precision"), m.get("clar_recall")
    return (f"| {name} | {m['n']} | {m['exact_match']:.3f} ({m['exact_match_ci95'][0]:.2f}-{m['exact_match_ci95'][1]:.2f}) | "
            f"{m['mean_field_accuracy']:.3f} ({m['mean_field_accuracy_ci95'][0]:.3f}-{m['mean_field_accuracy_ci95'][1]:.3f}) | "
            f"{m['criteria_f1']:.3f} ({m['criteria_f1_ci95'][0]:.2f}-{m['criteria_f1_ci95'][1]:.2f}) | "
            f"{'-' if cp is None else f'{cp:.2f}'} / {'-' if cr is None else f'{cr:.2f}'} ({m['clar_tp']}/{m['clar_pred_pos']}, {m['clar_tp']}/{m['clar_gold_pos']}) | "
            f"{m.get('strict_json_rate', float('nan')):.3f} / {m.get('schema_valid_raw_rate', float('nan')):.3f} | "
            f"{'-' if s is None else f'{s:.3g}'} | {'-' if b1 is None else f'{b1:.2f}'} |")


HEADER = ("| parser | n | exact match (95 % CI) | mean field acc. (95 % CI) | criteria F1 (95 % CI) | clarification P / R "
          "(TP/pred, TP/gold) | strict JSON / schema-valid before repair | s per request (batched) | s per request (batch 1) |\n"
          "|---|---|---|---|---|---|---|---|---|")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path)
    ap.add_argument("--rules", action="store_true")
    ap.add_argument("--split", required=True, choices=["val", "val_sel200", "val_think32", "heldout", "train"])
    ap.add_argument("--name")
    ap.add_argument("--post", action="store_true", help="apply the semantic post-check after validation")
    ap.add_argument("--heldout", action="store_true", help="required to score the held-out split")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.split == "heldout" and not (a.heldout or a.table):
        raise SystemExit("held-out scoring is sealed: pass --heldout once the configurations are frozen")
    if a.table:
        print(HEADER)
        for p in sorted((MET / a.split).glob("*.json")):
            d = json.loads(p.read_text())
            print(line(d["name"], d["metrics"]))
        return
    if a.rules:
        m, items = score_rules(a.split)
        name = a.name or "rules"
    else:
        m, items = score_predictions(a.pred, a.split, a.post)
        name = a.name or a.pred.name + ("+post" if a.post else "")
    p = write(name, a.split, m, items)
    print(HEADER.split("\n")[0])
    print(line(name, m))
    print(f"[written] {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
