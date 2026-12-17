#!/usr/bin/env python3
"""Batch inference with the base VLM and (optionally) a LoRA adapter, on a GPU.

Reads a JSONL in the dataset contract (see vlm_common.py; "answer" is optional,
so unlabeled real data works too), builds exactly the training prompt (one
labeled image per channel, thinking off), generates greedily in batches with
left padding, and writes:

  <out-dir>/predictions_<tag>.jsonl   one row per example:
        {"id", "raw", "parsed", "parse_ok", "schema_ok", "pred_cause",
         "gold_cause", "correct"}
  <out-dir>/metrics_<tag>.json        exact match on contrast_cause (if gold
        answers exist), parse/schema rates, per-class accuracy, timing, memory

<tag> is "adapter" when --adapter-dir is given, else "base". With --also-base
and an adapter, the base model is run first on the same batches (adapter
disabled), so one job gives the before/after comparison.

Example:
    python scripts/vlm/infer_vlm.py --data-jsonl data/dummy_vlm/val.jsonl \
        --adapter-dir runs/dry_r16/adapter --also-base --out-dir runs/dry_r16/infer
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_common import CLASSES, load_jsonl, parse_answer, user_parts  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter-dir", type=Path, default=None, help="PEFT LoRA adapter; omit for the base model")
    p.add_argument("--also-base", action="store_true", help="with an adapter: also run the base (adapter disabled)")
    p.add_argument("--data-jsonl", required=True, type=Path, help="image paths are relative to its directory")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def schema_ok(obj) -> bool:
    return (
        isinstance(obj, dict)
        and obj.get("contrast_cause") in CLASSES
        and isinstance(obj.get("evidence"), list)
        and all(isinstance(e, str) for e in obj["evidence"])
        and isinstance(obj.get("next_measurement"), str)
    )


class Runner:
    def __init__(self, model, processor, data_dir: Path, max_new_tokens: int):
        self.model, self.processor, self.data_dir = model, processor, data_dir
        self.max_new_tokens = max_new_tokens
        tok = processor.tokenizer
        self.eos = [tok.convert_tokens_to_ids("<|im_end|>")] + ([tok.eos_token_id] if tok.eos_token_id is not None else [])
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def prompt_and_images(self, rec: dict):
        content, images = [], []
        for kind, val in user_parts(rec):
            if kind == "text":
                content.append({"type": "text", "text": val})
            else:
                content.append({"type": "image"})
                images.append(Image.open(self.data_dir / val).convert("RGB"))
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return prompt, images

    @torch.no_grad()
    def generate(self, recs: list[dict]) -> tuple[list[str], int]:
        prompts, images = zip(*(self.prompt_and_images(r) for r in recs))
        flat = [im for per_example in images for im in per_example]  # matched to image tokens in order
        inputs = self.processor(text=list(prompts), images=flat, padding=True, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                eos_token_id=self.eos, pad_token_id=self.pad_id, use_cache=True,
            )
        new = out[:, inputs["input_ids"].shape[1]:]
        texts = self.processor.batch_decode(new, skip_special_tokens=True)
        n_tok = int((new != self.pad_id).sum())
        return texts, n_tok


def run(runner: Runner, recs: list[dict], batch_size: int, out_dir: Path, tag: str, extra: dict) -> dict:
    torch.cuda.reset_peak_memory_stats()
    rows, n_tok, t0 = [], 0, time.time()
    for i in range(0, len(recs), batch_size):
        chunk = recs[i : i + batch_size]
        texts, nt = runner.generate(chunk)
        n_tok += nt
        for rec, text in zip(chunk, texts):
            parsed = parse_answer(text)
            ok = parsed is not None and not parsed.get("_partial", False)
            gold = json.loads(rec["answer"])["contrast_cause"] if "answer" in rec else None
            pred = parsed.get("contrast_cause") if parsed else None
            rows.append({
                "id": rec["id"], "raw": text, "parsed": parsed if ok else None, "parse_ok": ok,
                "schema_ok": schema_ok(parsed) if ok else False, "pred_cause": pred, "gold_cause": gold,
                "correct": (pred == gold) if gold is not None else None,
            })
        print(f"[{tag}] {min(i + batch_size, len(recs))}/{len(recs)} done, {time.time() - t0:.0f}s", flush=True)
    secs = time.time() - t0
    with open(out_dir / f"predictions_{tag}.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    labeled = [r for r in rows if r["gold_cause"] is not None]
    m = {
        "tag": tag, "n": len(rows), "batch_size": batch_size,
        "parse_rate": round(sum(r["parse_ok"] for r in rows) / len(rows), 4),
        "schema_rate": round(sum(r["schema_ok"] for r in rows) / len(rows), 4),
        "seconds": round(secs, 1), "s_per_example": round(secs / len(rows), 3),
        "gen_tokens_per_s": round(n_tok / secs, 1),
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        **extra,
    }
    if labeled:
        m["exact_match"] = round(sum(r["correct"] for r in labeled) / len(labeled), 4)
        m["per_class_acc"] = {
            c: round(sum(r["correct"] for r in labeled if r["gold_cause"] == c)
                     / max(1, sum(r["gold_cause"] == c for r in labeled)), 3)
            for c in CLASSES if any(r["gold_cause"] == c for r in labeled)
        }
    with open(out_dir / f"metrics_{tag}.json", "w", encoding="utf-8") as fh:
        json.dump(m, fh, indent=1)
    print(f"[metrics] {json.dumps(m)}", flush=True)
    return m


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModelForImageTextToText, AutoProcessor

    import transformers

    recs = load_jsonl(args.data_jsonl)
    if args.limit:
        recs = recs[: args.limit]
    processor = AutoProcessor.from_pretrained(args.model_id)
    processor.tokenizer.padding_side = "left"   # decoder-only batched generation
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(args.model_id, dtype=torch.bfloat16, use_kernels=False)
    model.to("cuda").eval()
    load_s = round(time.time() - t0, 1)
    extra = {"model_id": args.model_id, "gpu": torch.cuda.get_device_name(0), "load_s": load_s,
             "torch": torch.__version__, "transformers": transformers.__version__}
    runner = Runner(model, processor, args.data_jsonl.parent, args.max_new_tokens)

    results = {}
    if args.adapter_dir is None:
        results["base"] = run(runner, recs, args.batch_size, args.out_dir, "base", extra)
    else:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter_dir)).eval()
        runner.model = model
        extra["adapter"] = args.adapter_dir.name if args.adapter_dir.name != "adapter" else args.adapter_dir.parent.name
        if args.also_base:
            with model.disable_adapter():
                results["base"] = run(runner, recs, args.batch_size, args.out_dir, "base", extra)
        results["adapter"] = run(runner, recs, args.batch_size, args.out_dir, "adapter", extra)
    print("[summary]", json.dumps({k: {kk: v.get(kk) for kk in ("exact_match", "parse_rate", "schema_rate", "seconds")}
                                   for k, v in results.items()}), flush=True)


if __name__ == "__main__":
    main()
