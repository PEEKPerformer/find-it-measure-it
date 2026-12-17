"""Hybrid parser: the rule parser when it is confident, otherwise the model (runs on the Mac; no model calls here,
the model's answers are read from a scored run in outputs/parser_llm/metrics/<split>/<model>.json).

    .venv/bin/python -I scripts/parser_llm/hybrid.py --model ft_con --select-split val       # choose t on val
    .venv/bin/python -I scripts/parser_llm/hybrid.py --model ft_con --apply-split heldout --t 1 --heldout

Rule-confidence criterion (computed from the rule parser alone, before any model call):
    u(text) = (# content words the rule grammar has never heard of) + (# typo corrections the rule parser made)
              + 100 if the rule parser itself gave up (clarification "ambiguous")
A content word is a lower-case alphabetic token of >= 3 letters that is not a stop word; it is "known" if it is in
the rule lexicon or starts with a lexicon stem of >= 4 letters. The lexicon is every alphabetic token in the source
of the frozen fimi.query (its regexes, keyword vocabulary and stop list). The rules answer when u <= t, the model otherwise.
t is chosen on validation (maximum exact match; ties -> the larger t, i.e. fewer model calls).
"""
from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frozen import load_query  # noqa: E402
from score import MET, aggregate, compare_item, gold_rows, write  # noqa: E402

fq = load_query()   # the frozen src/fimi/query.py
QuerySpec, parse_rules = fq.QuerySpec, fq.parse_rules

_SRC_TOKENS = set(re.findall(r"[a-z]{2,}", inspect.getsource(fq).lower()))
LEXICON = _SRC_TOKENS | set(fq._VOCAB) | set(fq._STOP)
STEMS = sorted({w for w in LEXICON if len(w) >= 4}, key=len, reverse=True)
STOP_EXTRA = set("""the and for with from that this into onto what where which there their them they then than have has
had are was were been being its any all can could would should will shall may might must also just only please pls""".split())


def known(w: str) -> bool:
    if w in LEXICON or w in STOP_EXTRA:
        return True
    return any(w.startswith(s) for s in STEMS if len(s) <= len(w))


def features(text: str) -> dict:
    spec, tr = parse_rules(text, return_trace=True)
    words = re.findall(r"[a-z]+", tr.normalized)
    content = [w for w in words if len(w) >= 3 and w not in fq._STOP]
    oov = [w for w in content if not known(w)]
    gave_up = bool(spec.clarification_needed and spec.clarification_reason == "ambiguous")
    u = len(oov) + len(tr.typo_fixes) + (100 if gave_up else 0)
    return {"u": u, "oov": oov, "typo_fixes": tr.typo_fixes, "rules_gave_up": gave_up, "rules_spec": spec}


def hybrid_items(split: str, model_name: str, t: float, feats: dict | None = None):
    gold = gold_rows(split)
    mod = {i["id"]: i for i in json.loads((MET / split / f"{model_name}.json").read_text())["items"]}
    feats = feats or {rid: features(g["text"]) for rid, g in gold.items()}
    items = []
    for rid, g in gold.items():
        f = feats[rid]
        use_model = f["u"] > t
        pred = QuerySpec.from_dict(mod[rid]["pred_json"]) if use_model else f["rules_spec"]
        it = compare_item(rid, g["text"], pred, g["spec"])
        it.update({"source": "model" if use_model else "rules", "u": f["u"], "oov": f["oov"], "pred_json": pred.to_dict()})
        items.append(it)
    return items, feats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="name of a scored model run (metrics/<split>/<model>.json)")
    ap.add_argument("--select-split", default=None)
    ap.add_argument("--apply-split", default=None)
    ap.add_argument("--t", type=float, default=None)
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--features-only", default=None, help="print the u distribution on this split and exit")
    a = ap.parse_args()
    if a.features_only:
        gold = gold_rows(a.features_only)
        from collections import Counter
        fs = {rid: features(g["text"]) for rid, g in gold.items()}
        print("u distribution:", sorted(Counter(min(f["u"], 10) for f in fs.values()).items()))
        oov = Counter(w for f in fs.values() for w in f["oov"])
        print("most common OOV words:", oov.most_common(40))
        return
    if a.select_split:
        rows = []
        feats = None
        for t in (0, 1, 2, 3, 4, 6, 99, 1e9):
            items, feats = hybrid_items(a.select_split, a.model, t, feats)
            m = aggregate(items)
            rows.append({"t": t, "exact_match": m["exact_match"], "model_share": round(sum(i["source"] == "model" for i in items) / len(items), 4),
                         "mean_field_accuracy": m["mean_field_accuracy"], "criteria_f1": m["criteria_f1"]})
            print(json.dumps(rows[-1]))
        best = max(rows, key=lambda r: (r["exact_match"], r["t"]))
        out = MET / a.select_split / f"hybrid_selection__{a.model}.json"
        out.write_text(json.dumps({"model": a.model, "criterion": "u <= t -> rules", "grid": rows, "chosen_t": best["t"]}, indent=1))
        print("[chosen]", best, "->", out)
    if a.apply_split:
        if a.apply_split == "heldout" and not a.heldout:
            raise SystemExit("held-out is sealed: pass --heldout once everything is frozen")
        t = a.t
        if t is None:
            t = json.loads((MET / "val" / f"hybrid_selection__{a.model}.json").read_text())["chosen_t"]
        items, _ = hybrid_items(a.apply_split, a.model, t)
        m = aggregate(items)
        m["hybrid"] = {"model": a.model, "t": t, "model_share": round(sum(i["source"] == "model" for i in items) / len(items), 4)}
        # where the gate would have to send items for the hybrid to gain: model right, rules wrong
        gold = gold_rows(a.apply_split)
        mod = {i["id"]: i["exact"] for i in json.loads((MET / a.apply_split / f"{a.model}.json").read_text())["items"]}
        feats = {i["id"]: i for i in items}
        gain = [rid for rid in gold if mod[rid] and not compare_item(rid, gold[rid]["text"],
                fq.parse_rules(gold[rid]["text"]), gold[rid]["spec"])["exact"]]
        from collections import Counter
        m["hybrid"]["model_only_right"] = len(gain)
        m["hybrid"]["model_only_right_u"] = dict(sorted(Counter(min(feats[r]["u"], 10) for r in gain).items()))
        p = write(f"hybrid_{a.model}_t{t:g}", a.apply_split, m, items)
        print(json.dumps({k: m[k] for k in ("n", "exact_match", "exact_match_ci95", "mean_field_accuracy", "criteria_f1")}), m["hybrid"], p)


if __name__ == "__main__":
    main()
