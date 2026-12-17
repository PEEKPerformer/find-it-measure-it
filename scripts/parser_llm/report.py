"""Collate scored runs into the results tables of docs/findings/parser_llm.md (runs on the Mac).

    .venv/bin/python -I scripts/parser_llm/report.py --rows rules,zs_free,zs_con,... --labels "Rules,...,"

Reads outputs/parser_llm/metrics/{val,heldout}/<name>.json, writes outputs/parser_llm/results.md and
results.json. Paired comparison with the rule parser on the same items: exact McNemar test (two-sided binomial
on the discordant pairs) and the difference in exact match with a paired bootstrap 95 % CI (2000 resamples).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import MET, ROOT  # noqa: E402


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    from scipy.stats import binomtest
    n01 = sum(1 for x, y in zip(a, b) if x and not y)   # a right, b wrong
    n10 = sum(1 for x, y in zip(a, b) if y and not x)   # b right, a wrong
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"rules_only_right": n01, "model_only_right": n10, "p_exact": float(p)}


def paired_diff(a: list[bool], b: list[bool], n_boot: int = 2000, seed: int = 0) -> list[float]:
    rng = random.Random(seed)
    n = len(a)
    d = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        d.append(sum(b[i] - a[i] for i in idx) / n)
    d.sort()
    return [round(d[int(0.025 * n_boot)], 3), round(d[int(0.975 * n_boot) - 1], 3)]


def fmt_p(p: float) -> str:
    return "<0.0001" if p < 1e-4 else f"={p:.2g}"


def fmt_ci(v, ci, nd=2):
    return f"{v:.{nd}f} ({ci[0]:.{nd}f}–{ci[1]:.{nd}f})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--labels", required=True, help="'|'-separated, same order as --rows")
    ap.add_argument("--splits", default="val,heldout")
    ap.add_argument("--baseline", default="rules")
    ap.add_argument("--out-stem", default="results", help="writes outputs/parser_llm/<stem>.md and .json")
    ap.add_argument("--headline-val", default="val,val_sel200", help="val splits tried in order for the headline column")
    a = ap.parse_args()
    names = a.rows.split(",")
    labels = a.labels.split("|")
    assert len(names) == len(labels)
    res = {}
    md = []
    for split in a.splits.split(","):
        base = json.loads((MET / split / f"{a.baseline}.json").read_text())
        bmap = {i["id"]: i["exact"] for i in base["items"]}
        md += [f"### {split} (n = {base['metrics']['n']})", "",
               "| parser | exact match (95 % CI) | mean field accuracy (95 % CI) | criteria F1 (95 % CI) | "
               f"clarification P / R | JSON valid before repair: strict / schema | Δ exact vs {a.baseline} (paired 95 % CI; McNemar p) | "
               "s/request batched | s/request batch 1 | generated tokens |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for name, lab in zip(names, labels):
            p = MET / split / f"{name}.json"
            if not p.exists():
                md.append(f"| {lab} | (not run) | | | | | | | | |")
                continue
            d = json.loads(p.read_text())
            m = d["metrics"]
            ids = [i["id"] for i in d["items"]]
            ex = [i["exact"] for i in d["items"]]
            bx = [bmap[i] for i in ids]
            cmp = mcnemar(bx, ex) if name != a.baseline else None
            pdiff = paired_diff(bx, ex) if name != a.baseline else None
            lat = m.get("latency") or {}
            s = lat.get("s_per_request_batched", lat.get("s_per_request"))
            b1 = (lat.get("latency_batch1") or {}).get("median_s")
            gt = lat.get("gen_tokens_mean")
            cp, cr = m.get("clar_precision"), m.get("clar_recall")
            sj, sv = m.get("strict_json_rate"), m.get("schema_valid_raw_rate")
            if cmp is None:
                vs = "–"
            else:
                dex = m["exact_match"] - base["metrics"]["exact_match"]
                vs = f"{dex:+.2f} ({pdiff[0]:+.2f} to {pdiff[1]:+.2f}; p{fmt_p(cmp['p_exact'])})"
            md.append(
                f"| {lab} | {fmt_ci(m['exact_match'], m['exact_match_ci95'])} | {fmt_ci(m['mean_field_accuracy'], m['mean_field_accuracy_ci95'], 3)} | "
                f"{fmt_ci(m['criteria_f1'], m['criteria_f1_ci95'], 3)} | "
                f"{'–' if cp is None else f'{cp:.2f}'} / {'–' if cr is None else f'{cr:.2f}'} ({m['clar_tp']}/{m['clar_pred_pos']}, {m['clar_tp']}/{m['clar_gold_pos']}) | "
                f"{'n/a' if sj is None else f'{sj:.3f} / {sv:.3f}'} | "
                f"{vs} | "
                f"{'–' if s is None else f'{s:.3g}'} | {'–' if b1 is None else f'{b1:.2f}'} | {'–' if gt is None else f'{gt:.0f}'} |")
            res.setdefault(split, {})[name] = {"label": lab, "metrics": {k: v for k, v in m.items()}, "vs_rules": cmp,
                                                "exact_diff_vs_rules_ci95": pdiff}
        md.append("")
    # laptop estimate: Qwen3.5-4B Q4_K_M in llama-server (Metal) on the 16 GB M2, measured in
    # docs/findings/vlm_pipeline.md section 6: 126 prompt tok/s, 16.5 generated tok/s, ~10 s load.
    # Request-only tokens (prefix cached by llama-server's prompt cache) are taken as 40.
    PP, TG, REQ = 126.0, 16.5, 40

    # headline table: val exact match (all 800 if run, else the 200-item selection subset), held-out metrics
    if "heldout" in a.splits.split(","):
        hb = json.loads((MET / "heldout" / f"{a.baseline}.json").read_text())
        hmap = {i["id"]: i["exact"] for i in hb["items"]}
        head = [f"### Headline (val column: first of {a.headline_val} that exists; held-out n = 100)", "",
                "| parser | val exact match (n) | held-out exact match (95 % CI) | held-out field acc. | held-out criteria F1 | "
                "held-out clarification P / R | held-out valid before repair (strict / schema) | Δ exact vs rules, held-out "
                "(paired 95 % CI; McNemar p) | s/request batch 1 (GPU) | laptop s/request (est.) |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for name, lab in zip(names, labels):
            vp = next((MET / s / f"{name}.json" for s in a.headline_val.split(",") if (MET / s / f"{name}.json").exists()), None)
            hp = MET / "heldout" / f"{name}.json"
            vtxt = "–" if vp is None else (lambda m: f"{m['exact_match']:.3f} ({m['n']})")(json.loads(vp.read_text())["metrics"])
            if not hp.exists():
                head.append(f"| {lab} | {vtxt} | (not run) | | | | | | | |")
                continue
            d = json.loads(hp.read_text())
            m = d["metrics"]
            ex = [i["exact"] for i in d["items"]]
            bx = [hmap[i["id"]] for i in d["items"]]
            if name == a.baseline:
                vs = "–"
            else:
                cmp, pdiff = mcnemar(bx, ex), paired_diff(bx, ex)
                vs = f"{m['exact_match'] - hb['metrics']['exact_match']:+.2f} ({pdiff[0]:+.2f} to {pdiff[1]:+.2f}; p{fmt_p(cmp['p_exact'])})"
            vlat = (json.loads(vp.read_text())["metrics"].get("latency") or {}) if vp else {}
            b1 = (vlat.get("latency_batch1") or {}).get("median_s")
            gpu = (vlat.get("gpu") or "").replace("NVIDIA ", "")
            if name == a.baseline:
                ltxt, lap = f"{vlat.get('s_per_request', 0) * 1000:.1f} ms (CPU)", "same"
            else:
                ltxt = "–" if b1 is None else f"{b1:.1f} ({gpu})"
                pt, gt = vlat.get("prompt_tokens_mean"), vlat.get("gen_tokens_mean")
                lap = "–" if pt is None else f"{REQ / PP + gt / TG:.0f} (first {pt / PP + gt / TG:.0f})"
            cp, cr = m.get("clar_precision"), m.get("clar_recall")
            sj, sv = m.get("strict_json_rate"), m.get("schema_valid_raw_rate")
            head.append(
                f"| {lab} | {vtxt} | {fmt_ci(m['exact_match'], m['exact_match_ci95'])} | {m['mean_field_accuracy']:.3f} | "
                f"{m['criteria_f1']:.3f} | {'–' if cp is None else f'{cp:.2f}'} / {'–' if cr is None else f'{cr:.2f}'} "
                f"({m['clar_tp']}/{m['clar_pred_pos']}, {m['clar_tp']}/{m['clar_gold_pos']}) | "
                f"{'n/a' if sj is None else f'{sj:.2f} / {sv:.2f}'} | {vs} | {ltxt} | {lap} |")
        md = head + [""] + md
    md += ["### Laptop estimate (M2 16 GB, llama.cpp Metal, Q4_K_M; rates measured in vlm_pipeline.md §6)", "",
           "| parser | prompt tokens | generated tokens (mean) | first request (s) | later requests, prefix cached (s) |",
           "|---|---|---|---|---|"]
    seen = set()
    for name, lab in zip(names, labels):
        p = next((MET / s / f"{name}.json" for s in ("val", "val_sel200", "val_think32") if (MET / s / f"{name}.json").exists()), None)
        if p is None or lab in seen:
            continue
        lat = json.loads(p.read_text())["metrics"].get("latency") or {}
        if lat.get("prompt_tokens_mean") is None:
            if name == a.baseline:
                md.append(f"| {lab} | – | – | {lat.get('s_per_request', 0):.4f} (Python, measured) | same |")
            continue
        pt, gt = lat["prompt_tokens_mean"], lat["gen_tokens_mean"]
        md.append(f"| {lab} | {pt:.0f} | {gt:.0f} | {pt / PP + gt / TG:.0f} | {REQ / PP + gt / TG:.0f} |")
        seen.add(lab)
    md.append("")
    (ROOT / "outputs" / "parser_llm" / f"{a.out_stem}.md").write_text("\n".join(md))
    (ROOT / "outputs" / "parser_llm" / f"{a.out_stem}.json").write_text(json.dumps(res, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
