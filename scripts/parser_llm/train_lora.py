"""Text-only LoRA fine-tune of Qwen/Qwen3.5-4B: request -> QuerySpec JSON (adapted from scripts/vlm/train_vlm_lora.py).

    python scripts/parser_llm/train_lora.py --data-dir $PARSER_ROOT/data --train-file train.jsonl \
        --output-dir $PARSER_ROOT/runs/ft3000 --epochs 3

* Prompt = prompts.json["ft"] (the repo's SYSTEM_PROMPT, no schema, no few-shot) + the request as the user turn,
  chat template with thinking off. Target = the canonical compact JSON + <|im_end|>; loss on the target only.
* LoRA r=16, alpha=32, dropout 0.05 on the language model's attention, Gated-DeltaNet and MLP projections (the
  regex used in the VLM pipeline); bf16 base, fp32 adapter, AdamW, linear warm-up + cosine over all epochs.
* At the end of every epoch: adapter saved to <out>/epoch<k>/adapter, val loss on --val-loss-file, and greedy
  free generation on --val-gen-file written to <out>/epoch<k>/predictions.jsonl (same format as infer.py) for
  checkpoint selection on the Mac (score.py). Nothing here touches the held-out set.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plm_common import Grammar, generate, gpu_info, load_jsonl, load_tokenizer, render_prompt, write_jsonl  # noqa: E402

QWEN35_LM_TARGETS = (
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.(gate_proj|up_proj|down_proj))"
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--train-file", default="train.jsonl")
    p.add_argument("--val-loss-file", default="val_sel200.jsonl")
    p.add_argument("--val-gen-file", default="val_sel200.jsonl")
    p.add_argument("--variant", default="ft")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=None)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--gen-epochs", default="all", help="epochs with val generation: 'all' or e.g. '1,2,3'")
    p.add_argument("--gen-batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--final-gen", default="", help="after the last epoch, also generate on these files: "
                   "'val.jsonl:1,heldout.jsonl:1' (file:constrained) -> <out>/epoch<N>/<stem>_<free|con>/")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class Logger:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, **kw):
        kw.setdefault("time", round(time.time(), 1))
        line = json.dumps(kw)
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")


def main():
    args = parse_args()
    random.seed(args.seed)
    import torch
    import torch.nn.functional as F
    import transformers
    import peft
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(args.output_dir / "metrics.jsonl")
    tok = load_tokenizer(args.model_id)
    prefix = json.loads((args.data_dir / "prompts.json").read_text())[args.variant]
    import hashlib
    frozen = {n: hashlib.sha256((args.data_dir / "frozen" / n).read_bytes()).hexdigest()
              for n in ("query.py", "query_spec.schema.json")}
    assert json.loads((args.data_dir / "manifest.json").read_text())["frozen_sha256"] == frozen, "prompts not from frozen copy"
    train = load_jsonl(args.data_dir / args.train_file)
    val_loss_recs = load_jsonl(args.data_dir / args.val_loss_file)
    val_gen = load_jsonl(args.data_dir / args.val_gen_file)
    im_end = "<|im_end|>"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def encode(rec):
        prompt = render_prompt(tok, prefix, rec["text"])
        ids = tok(prompt + rec["target"] + im_end, add_special_tokens=False).input_ids
        pids = tok(prompt, add_special_tokens=False).input_ids
        assert ids[: len(pids)] == pids, f"prompt/answer boundary merged a token in {rec['id']}"
        labels = [-100] * len(pids) + ids[len(pids):]
        return ids, labels

    enc_train = [encode(r) for r in train]
    enc_val = [encode(r) for r in val_loss_recs]
    lens = [len(x[0]) for x in enc_train]
    log(event="start", args={k: str(v) for k, v in vars(args).items()}, frozen_sha256=frozen, n_train=len(train), n_val_loss=len(enc_val),
        n_val_gen=len(val_gen), seq_len_median=sorted(lens)[len(lens) // 2], seq_len_max=max(lens),
        torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
        gpu=torch.cuda.get_device_name(0))

    def collate(items):
        L = max(len(i[0]) for i in items)
        ids = torch.full((len(items), L), pad_id, dtype=torch.long)
        lab = torch.full((len(items), L), -100, dtype=torch.long)
        att = torch.zeros((len(items), L), dtype=torch.long)
        for k, (a, b) in enumerate(items):
            ids[k, : len(a)] = torch.tensor(a)
            lab[k, : len(b)] = torch.tensor(b)
            att[k, : len(a)] = 1
        return {"input_ids": ids.cuda(), "labels": lab.cuda(), "attention_mask": att.cuda()}

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(args.model_id, dtype=torch.bfloat16, use_kernels=False)
    model.to("cuda")
    log(event="model_loaded", seconds=round(time.time() - t0, 1), **gpu_info())

    lcfg = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha or 2 * args.lora_rank,
                      lora_dropout=args.lora_dropout, target_modules=QWEN35_LM_TARGETS, bias="none")
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, lcfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    log(event="lora", wrapped_modules=sum(1 for n, _ in model.named_modules() if n.endswith(".lora_A")),
        trainable_params=n_tr, trainable_pct=round(100 * n_tr / n_all, 3))
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)

    per_step = args.batch_size * args.grad_accum
    steps_per_epoch = len(enc_train) // per_step
    total = steps_per_epoch * args.epochs

    def lr_at(step):
        if step < args.warmup_steps:
            return args.lr * (step + 1) / args.warmup_steps
        prog = (step - args.warmup_steps) / max(1, total - args.warmup_steps)
        return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    @torch.no_grad()
    def val_loss():
        model.eval()
        tot = ntok = 0
        for i in range(0, len(enc_val), args.batch_size):
            b = collate(enc_val[i:i + args.batch_size])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**b).loss
            n = int((b["labels"][:, 1:] != -100).sum())
            tot += float(loss) * n
            ntok += n
        model.train()
        return tot / max(ntok, 1)

    gen_epochs = set(range(1, args.epochs + 1)) if args.gen_epochs == "all" else {int(x) for x in args.gen_epochs.split(",")}
    rng = random.Random(args.seed)
    step = 0
    torch.cuda.reset_peak_memory_stats()
    model.train()
    t_train = time.time()
    train_s = 0.0
    step_times = []
    for ep in range(1, args.epochs + 1):
        order = list(range(len(enc_train)))
        rng.shuffle(order)
        t_ep = time.time()
        for s in range(steps_per_epoch):
            ts = time.time()
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            tot = ntok = 0
            for a in range(args.grad_accum):
                j0 = s * per_step + a * args.batch_size
                b = collate([enc_train[k] for k in order[j0:j0 + args.batch_size]])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**b).loss
                (loss / args.grad_accum).backward()
                n = int((b["labels"][:, 1:] != -100).sum())
                tot += float(loss) * n
                ntok += n
            gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            step_times.append(time.time() - ts)
            if step % 10 == 0 or step == 1:
                log(event="train", epoch=ep, step=step, loss=round(tot / max(ntok, 1), 4), lr=round(lr_at(step - 1), 7),
                    grad_norm=round(float(gn), 3), step_s=round(step_times[-1], 2), **gpu_info())
        ep_s = time.time() - t_ep
        train_s += ep_s
        ed = args.output_dir / f"epoch{ep}"
        model.save_pretrained(ed / "adapter")
        vl = val_loss()
        rec = {"event": "epoch_end", "epoch": ep, "step": step, "epoch_train_s": round(ep_s, 1),
               "cum_train_s": round(train_s, 1), "val_loss": round(vl, 4), **gpu_info()}
        if ep in gen_epochs:
            model.eval()
            model.config.use_cache = True
            prompts = [render_prompt(tok, prefix, r["text"]) for r in val_gen]
            tg = time.time()
            res = generate(model, tok, prompts, args.gen_batch_size, args.max_new_tokens, None, log_prefix=f"[ep{ep} gen] ")
            write_jsonl(ed / "predictions.jsonl", [{"id": r["id"], **o} for r, o in zip(val_gen, res)])
            rec["val_gen_s"] = round(time.time() - tg, 1)
            model.config.use_cache = False
            model.train()
        log(**rec)
    log(event="train_done", train_s=round(train_s, 1), wall_s=round(time.time() - t_train, 1), steps=step,
        median_step_s=round(sorted(step_times)[len(step_times) // 2], 3), examples_seen=step * per_step, **gpu_info())

    if args.final_gen:
        import statistics as st
        model.eval()
        model.config.use_cache = True
        schema = json.loads((args.data_dir / "schema.json").read_text())
        grammar = None
        for item in args.final_gen.split(","):
            fname, con = item.split(":")
            con = con == "1"
            if con and grammar is None:
                grammar = Grammar(tok, model.get_output_embeddings().weight.shape[0], schema)
            recs = load_jsonl(args.data_dir / fname)
            prompts = [render_prompt(tok, prefix, r["text"]) for r in recs]
            od = args.output_dir / f"epoch{args.epochs}" / f"{Path(fname).stem}_{'con' if con else 'free'}"
            od.mkdir(parents=True, exist_ok=True)
            torch.cuda.reset_peak_memory_stats()
            tg = time.time()
            res = generate(model, tok, prompts, args.gen_batch_size, args.max_new_tokens, grammar if con else None,
                           log_prefix=f"[final {od.name}] ")
            wall = time.time() - tg
            write_jsonl(od / "predictions.jsonl", [{"id": r["id"], **o} for r, o in zip(recs, res)])
            meta = {"name": od.name, "variant": args.variant, "data": fname, "constrained": con, "thinking": False,
                    "n": len(recs), "batch_size": args.gen_batch_size, "wall_s": round(wall, 1),
                    "s_per_request_batched": round(wall / len(recs), 3), "latency_batch1": None,
                    "gen_tokens_mean": round(st.mean(o["gen_tokens"] for o in res), 1),
                    "prompt_tokens_mean": round(st.mean(o["prompt_tokens"] for o in res), 1),
                    "stopped_rate": round(sum(o["stopped"] for o in res) / len(res), 4),
                    "adapter_path_tail": f"{args.output_dir.name}/epoch{args.epochs}/adapter (unmerged, in-training)",
                    "xgrammar": grammar.version if con else None, "frozen_sha256": frozen, **gpu_info()}
            (od / "meta.json").write_text(json.dumps(meta, indent=1))
            log(event="final_gen", **{k: meta[k] for k in ("name", "n", "wall_s", "s_per_request_batched")})


if __name__ == "__main__":
    main()
