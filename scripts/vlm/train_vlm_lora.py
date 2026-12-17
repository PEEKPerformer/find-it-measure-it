#!/usr/bin/env python3
"""LoRA fine-tune of a multi-image VLM (default Qwen/Qwen3.5-4B) on the JSONL contract.

- Reads ``<data-dir>/train.jsonl`` and ``<data-dir>/val.jsonl`` (see vlm_common.py).
- Each channel is its own image, preceded by its label text, in one user turn.
- Thinking is off: the prompt ends with an empty ``<think></think>`` block, as
  produced by the chat template with ``enable_thinking=False``.
- Loss only on the assistant answer (+ ``<|im_end|>``).
- LoRA on the language model only; the vision tower and projector stay frozen
  so the public mmproj stays valid after export.
- bf16 weights, fp32 LoRA params, optional gradient checkpointing.
- Logs train loss, val loss, and exact match on ``contrast_cause`` (greedy
  generation) before and after training; writes per-example predictions.
- Checkpoints the adapter + optimizer every ``--save-every`` steps; ``--resume``
  continues from the newest one.

Example:
    python scripts/vlm/train_vlm_lora.py --data-dir data/dummy_vlm \
        --output-dir runs/dry --max-steps 100 --lora-rank 16 --lr 2e-4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_common import gold_cause, load_jsonl, parse_answer, score, user_parts, validate_record  # noqa: E402

# Language-model linear layers of Qwen3.5 (gated-attention + Gated DeltaNet
# hybrid). Vision blocks ("model.visual.*") never match.
QWEN35_LM_TARGETS = (
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.(gate_proj|up_proj|down_proj))"
)
# Generic fallback for other VLMs (e.g. Gemma 4): any attention/MLP projection
# under the language model.
GENERIC_LM_TARGETS = (
    r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--max-steps", type=int, default=100, help="optimizer steps")
    p.add_argument("--batch-size", type=int, default=4, help="micro-batch size")
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=None, help="default: 2 x rank")
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--target-regex", default=None, help="override LoRA target module regex")
    p.add_argument("--eval-every", type=int, default=50, help="val loss every N steps (0 = only start/end)")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--max-eval-gen", type=int, default=50, help="val examples for generation exact match")
    p.add_argument("--max-val-loss-examples", type=int, default=None,
                   help="val examples used for the periodic val loss (default: all)")
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--skip-zero-shot", action="store_true")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--min-pixels", type=int, default=None, help="image processor min pixels (default: model's)")
    p.add_argument("--max-pixels", type=int, default=None, help="image processor max pixels (default: model's)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--max-train-examples", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hub-kernels", action="store_true",
                   help="let transformers fetch Hugging Face hub kernels (off: they need network at train())")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check-only", action="store_true",
                   help="encode one example, print the prompt and token counts, exit (no weights loaded)")
    return p.parse_args()


# --------------------------------------------------------------------------- data


class Encoder:
    """Turns a contract record into model inputs, identically for train and eval."""

    def __init__(self, processor, data_dir: Path):
        self.processor = processor
        self.data_dir = data_dir
        tok = processor.tokenizer
        self.im_end = "<|im_end|>"
        self.im_end_id = tok.convert_tokens_to_ids(self.im_end)
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def messages_and_images(self, rec: dict):
        content, images = [], []
        for kind, val in user_parts(rec):
            if kind == "text":
                content.append({"type": "text", "text": val})
            else:
                content.append({"type": "image"})
                images.append(Image.open(self.data_dir / val).convert("RGB"))
        return [{"role": "user", "content": content}], images

    def prompt_text(self, messages) -> str:
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if not text.rstrip("\n").endswith("</think>"):
            raise RuntimeError(f"chat template did not close the think block; tail={text[-80:]!r}")
        return text

    def encode_prompt(self, rec: dict):
        messages, images = self.messages_and_images(rec)
        prompt = self.prompt_text(messages)
        return prompt, self.processor(text=[prompt], images=images, return_tensors="pt")

    def encode_train(self, rec: dict) -> dict:
        messages, images = self.messages_and_images(rec)
        prompt = self.prompt_text(messages)
        full = prompt + rec["answer"] + self.im_end
        enc_full = self.processor(text=[full], images=images, return_tensors="pt")
        enc_prompt = self.processor(text=[prompt], images=images, return_tensors="pt")
        ids = enc_full["input_ids"][0]
        pids = enc_prompt["input_ids"][0]
        n = min(len(ids), len(pids))
        neq = (ids[:n] != pids[:n]).nonzero()
        plen = int(neq[0]) if len(neq) else n
        if plen != len(pids):
            print(f"[warn] {rec['id']}: prompt/answer boundary merged a token ({plen} vs {len(pids)})", flush=True)
        labels = ids.clone()
        labels[:plen] = -100
        seq_len = ids.shape[0]
        out = {}
        for k, v in enc_full.items():
            if not torch.is_tensor(v):
                continue
            if v.dim() == 2 and v.shape[0] == 1 and v.shape[1] == seq_len:
                out[k] = v[0]
            else:
                out[k] = v
        out["labels"] = labels
        return out


def make_collate(pad_id: int):
    def collate(batch: list[dict]) -> dict:
        L = max(b["input_ids"].shape[0] for b in batch)
        out = {}
        for k in batch[0]:
            if batch[0][k].dim() == 1 and batch[0][k].shape[0] == batch[0]["input_ids"].shape[0]:
                pv = pad_id if k == "input_ids" else (-100 if k == "labels" else 0)
                out[k] = torch.stack([F.pad(b[k], (0, L - b[k].shape[0]), value=pv) for b in batch])
            else:
                out[k] = torch.cat([b[k] for b in batch], dim=0)
        return out

    return collate


class RecordDataset(torch.utils.data.Dataset):
    def __init__(self, records, encoder: Encoder):
        self.records, self.encoder = records, encoder

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        return self.encoder.encode_train(self.records[i])


# --------------------------------------------------------------------------- utils


class Logger:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, **kw):
        kw.setdefault("time", round(time.time(), 1))
        line = json.dumps(kw)
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def gpu_mem() -> dict:
    if not torch.cuda.is_available():
        return {}
    return {
        "max_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
    }


@torch.no_grad()
def val_loss(model, loader, device) -> float:
    was_training = model.training
    model.eval()
    tot, ntok = 0.0, 0
    for batch in loader:
        batch = to_device(batch, device)
        n = int((batch["labels"][:, 1:] != -100).sum())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        tot += float(loss) * n
        ntok += n
    if was_training:
        model.train()
    return tot / max(ntok, 1)


@torch.no_grad()
def gen_eval(model, encoder: Encoder, records, device, max_new_tokens: int, out_path: Path) -> dict:
    was_training = model.training
    model.eval()
    tok = encoder.processor.tokenizer
    eos = [encoder.im_end_id] + ([tok.eos_token_id] if tok.eos_token_id is not None else [])
    rows, t0, gen_tokens = [], time.time(), 0
    for rec in records:
        _, inputs = encoder.encode_prompt(rec)
        inputs = to_device(inputs, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                eos_token_id=eos, pad_token_id=encoder.pad_id, use_cache=True,
            )
        new = out[0, inputs["input_ids"].shape[1]:]
        gen_tokens += int(new.shape[0])
        text = tok.decode(new, skip_special_tokens=True)
        parsed = parse_answer(text)
        pred = parsed.get("contrast_cause") if parsed else None
        rows.append({"id": rec["id"], "gold": gold_cause(rec), "pred": pred, "raw": text})
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    res = score(rows)
    res["seconds"] = round(time.time() - t0, 1)
    res["gen_tokens_per_s"] = round(gen_tokens / max(time.time() - t0, 1e-6), 1)
    if was_training:
        model.train()
    return res


def lr_at(step: int, args) -> float:
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    prog = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
    return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


# --------------------------------------------------------------------------- main


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoProcessor

    proc_kwargs = {}
    if args.min_pixels or args.max_pixels:
        size = {}
        if args.min_pixels:
            size["shortest_edge"] = args.min_pixels
        if args.max_pixels:
            size["longest_edge"] = args.max_pixels
        proc_kwargs["size"] = size
    processor = AutoProcessor.from_pretrained(args.model_id, **proc_kwargs)
    encoder = Encoder(processor, args.data_dir)

    train_recs = load_jsonl(args.data_dir / "train.jsonl")
    val_recs = load_jsonl(args.data_dir / "val.jsonl")
    for r in train_recs[:20] + val_recs[:20]:
        validate_record(r)
    if args.max_train_examples:
        train_recs = train_recs[: args.max_train_examples]

    if args.check_only:
        ex = encoder.encode_train(train_recs[0])
        msgs, _ = encoder.messages_and_images(train_recs[0])
        prompt = encoder.prompt_text(msgs)
        img_tok = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        info = {
            "check": "ok",
            "seq_len": int(ex["input_ids"].shape[0]),
            "answer_tokens": int((ex["labels"] != -100).sum()),
            "image_pad_tokens": int((ex["input_ids"] == img_tok).sum()),
            "keys": {k: list(v.shape) for k, v in ex.items()},
            "image_grid_thw": ex.get("image_grid_thw").tolist() if "image_grid_thw" in ex else None,
        }
        print("[check] rendered prompt (image pads collapsed):")
        print(prompt.replace("<|image_pad|>", ""))
        print("[check]", json.dumps(info))
        return

    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from transformers import AutoModelForImageTextToText

    import transformers, peft  # noqa: E401

    assert torch.cuda.is_available(), "no GPU visible"
    device = torch.device("cuda")
    log = Logger(args.output_dir / "metrics.jsonl")
    log(event="start", args={k: str(v) for k, v in vars(args).items()},
        torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
        gpu=torch.cuda.get_device_name(0), n_train=len(train_recs), n_val=len(val_recs))

    t_load = time.time()
    # transformers 5.27 enables hub kernels by default and model.train() then
    # downloads kernels-community/activation; the job runs offline, so keep it off.
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id, dtype=torch.bfloat16, use_kernels=args.hub_kernels)
    model.to(device)
    log(event="model_loaded", seconds=round(time.time() - t_load, 1), **gpu_mem())

    collate = make_collate(encoder.pad_id)
    val_loader = torch.utils.data.DataLoader(
        RecordDataset(val_recs[: args.max_val_loss_examples], encoder), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate,
    )
    gen_recs = val_recs[: args.max_eval_gen]

    # ---- zero-shot baseline (base weights, before LoRA is attached)
    if not args.skip_zero_shot:
        vl = val_loss(model, val_loader, device)
        ge = gen_eval(model, encoder, gen_recs, device, args.max_new_tokens,
                      args.output_dir / "predictions_before.jsonl")
        log(event="eval_before", val_loss=round(vl, 4), **ge, **gpu_mem())
        torch.cuda.empty_cache()

    # ---- LoRA on the language model only
    if args.target_regex:
        target = args.target_regex
    elif getattr(model.config, "model_type", "") in ("qwen3_5",):
        target = QWEN35_LM_TARGETS
    else:
        target = GENERIC_LM_TARGETS
    lcfg = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha or 2 * args.lora_rank,
        lora_dropout=args.lora_dropout, target_modules=target, bias="none",
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, lcfg)
    n_wrapped = sum(1 for n, _ in model.named_modules() if n.endswith(".lora_A"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    vis_trainable = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and ".visual." in n)
    assert vis_trainable == 0, "vision tower must stay frozen"
    log(event="lora", wrapped_modules=n_wrapped, trainable_params=n_tr, total_params=n_all,
        trainable_pct=round(100 * n_tr / n_all, 3), target=target)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))

    start_step = 0
    if args.resume:
        ckpts = sorted(args.output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if ckpts:
            from safetensors.torch import load_file

            ck = ckpts[-1]
            set_peft_model_state_dict(model, load_file(str(ck / "adapter_model.safetensors")))
            st = torch.load(ck / "trainer_state.pt", map_location="cpu")
            opt.load_state_dict(st["optimizer"])
            start_step = int(st["step"])
            log(event="resumed", checkpoint=ck.name, step=start_step)

    g = torch.Generator()
    g.manual_seed(args.seed + start_step)
    train_loader = torch.utils.data.DataLoader(
        RecordDataset(train_recs, encoder), batch_size=args.batch_size, shuffle=True, generator=g,
        num_workers=args.num_workers, collate_fn=collate, drop_last=True, persistent_workers=args.num_workers > 0,
    )

    def batches():
        while True:
            for b in train_loader:
                yield b

    it = batches()
    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    step_times = []
    for step in range(start_step, args.max_steps):
        t_step = time.time()
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, args)
        tot_loss, ntok_tot = 0.0, 0
        for _ in range(args.grad_accum):
            batch = to_device(next(it), device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            (loss / args.grad_accum).backward()
            n = int((batch["labels"][:, 1:] != -100).sum())
            tot_loss += float(loss) * n
            ntok_tot += n
        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        step_times.append(time.time() - t_step)
        log(event="train", step=step + 1, loss=round(tot_loss / max(ntok_tot, 1), 4),
            lr=round(opt.param_groups[0]["lr"], 7), grad_norm=round(float(gn), 3),
            step_s=round(step_times[-1], 2), **gpu_mem())

        if args.eval_every and (step + 1) % args.eval_every == 0 and step + 1 < args.max_steps:
            log(event="val", step=step + 1, val_loss=round(val_loss(model, val_loader, device), 4))

        if args.save_every and (step + 1) % args.save_every == 0 and step + 1 < args.max_steps:
            ck = args.output_dir / f"checkpoint-{step + 1}"
            model.save_pretrained(ck)
            torch.save({"optimizer": opt.state_dict(), "step": step + 1}, ck / "trainer_state.pt")
            for old in args.output_dir.glob("checkpoint-*"):
                if old != ck and old.is_dir():
                    shutil.rmtree(old)
            log(event="checkpoint", path=ck.name)

    train_s = time.time() - t_train
    adapter_dir = args.output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    for old in args.output_dir.glob("checkpoint-*"):
        shutil.rmtree(old)
    log(event="train_done", seconds=round(train_s, 1),
        median_step_s=round(sorted(step_times)[len(step_times) // 2], 2) if step_times else None,
        examples_seen=(args.max_steps - start_step) * args.batch_size * args.grad_accum, **gpu_mem())

    model.config.use_cache = True
    vl = val_loss(model, val_loader, device)
    ge = gen_eval(model, encoder, gen_recs, device, args.max_new_tokens, args.output_dir / "predictions_after.jsonl")
    log(event="eval_after", val_loss=round(vl, 4), **ge, **gpu_mem())

    summary = {}
    for line in open(args.output_dir / "metrics.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["event"] in ("eval_before", "eval_after", "train_done", "lora", "model_loaded"):
            summary[r["event"]] = r
    with open(args.output_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print("[done]", json.dumps({k: {kk: v.get(kk) for kk in ("exact_match", "val_loss", "seconds")}
                                 for k, v in summary.items() if k.startswith("eval")}), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
