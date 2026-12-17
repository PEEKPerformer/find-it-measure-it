#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into the base checkpoint and convert it to GGUF.

Route (docs/model_recon.md section 4.4, option 1):
  1. merge W' = W + (alpha/r) * B @ A tensor by tensor, straight into copies of
     the base safetensors shards (same tensor names, same shard layout, same
     config/tokenizer files), so llama.cpp's converter sees a checkpoint that
     looks exactly like the public one;
  2. convert_hf_to_gguf.py -> intermediate GGUF (q8_0 by default, to keep
     scratch usage low; bf16 if you have the room);
  3. llama-quantize -> final quant (Q4_K_M by default);
  4. optional: --mmproj also writes the vision projector GGUF. With the vision
     tower frozen it is identical to the base model's, so the public mmproj
     (or the one from the env job) can be reused instead.

Without --adapter-dir the base model is exported (for a zero-shot baseline in
the same runtime).

Example:
    python scripts/vlm/export_vlm_gguf.py --adapter-dir runs/dry/adapter \
        --out-dir export/dry --name qwen35-4b-dummy-lora --quant Q4_K_M
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter-dir", type=Path, default=None, help="PEFT adapter dir; omit to export the base")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--name", required=True, help="file stem for the GGUF files")
    p.add_argument("--llama-cpp-src", type=Path, default=Path(os.environ.get("LLAMA_CPP_SRC", "llama.cpp")))
    p.add_argument("--llama-cpp-bin", type=Path, default=Path(os.environ.get("LLAMA_CPP_BIN", "llama.cpp/build/bin")))
    p.add_argument("--intermediate", default="q8_0", choices=["q8_0", "bf16", "f16"])
    p.add_argument("--quant", default="Q4_K_M", help="llama-quantize type, or 'none' to stop at the intermediate")
    p.add_argument("--mmproj", action="store_true", help="also convert the vision projector")
    p.add_argument("--keep-merged", action="store_true")
    p.add_argument("--keep-intermediate", action="store_true")
    return p.parse_args()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_lora_deltas(adapter_dir: Path) -> tuple[dict, float, dict]:
    cfg = json.load(open(adapter_dir / "adapter_config.json"))
    if cfg.get("use_dora"):
        raise NotImplementedError("DoRA merge not implemented")
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise NotImplementedError("rank/alpha patterns not implemented")
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))
    pairs: dict[str, dict] = {}
    for k, v in sd.items():
        if not k.startswith("base_model.model."):
            raise ValueError(f"unexpected adapter key {k}")
        body = k[len("base_model.model."):]
        if ".lora_A." in body:
            pairs.setdefault(body.split(".lora_A.")[0], {})["A"] = v
        elif ".lora_B." in body:
            pairs.setdefault(body.split(".lora_B.")[0], {})["B"] = v
        else:
            raise ValueError(f"adapter has non-LoRA tensor {k} (modules_to_save?) - not handled")
    for mod, ab in pairs.items():
        if set(ab) != {"A", "B"}:
            raise ValueError(f"incomplete LoRA pair for {mod}")
    return pairs, scale, cfg


def merge(snap: Path, adapter_dir: Path, merged_dir: Path) -> dict:
    pairs, scale, cfg = load_lora_deltas(adapter_dir)
    index = json.load(open(snap / "model.safetensors.index.json"))
    shards = sorted(set(index["weight_map"].values()))
    merged_dir.mkdir(parents=True, exist_ok=True)
    remaining = {f"{m}.weight": ab for m, ab in pairs.items()}
    rel_norms = []
    for shard in shards:
        tensors = {}
        with safe_open(str(snap / shard), framework="pt") as fh:
            meta = fh.metadata() or {"format": "pt"}
            for key in fh.keys():
                t = fh.get_tensor(key)
                if key in remaining:
                    ab = remaining.pop(key)
                    delta = scale * (ab["B"].float() @ ab["A"].float())
                    if delta.shape != t.shape:
                        raise ValueError(f"shape mismatch for {key}: {delta.shape} vs {t.shape}")
                    w = t.float()
                    rel_norms.append(float(delta.norm() / (w.norm() + 1e-12)))
                    t = (w + delta).to(t.dtype)
                tensors[key] = t.contiguous()
        save_file(tensors, str(merged_dir / shard), metadata=meta)
        print(f"[merge] wrote {shard} ({len(tensors)} tensors)", flush=True)
    if remaining:
        raise ValueError(f"{len(remaining)} adapter modules had no matching base tensor, e.g. {next(iter(remaining))}")
    for f in snap.iterdir():
        if f.suffix != ".safetensors" and f.is_file():
            shutil.copy2(f, merged_dir / f.name)  # follows HF-cache symlinks
    return {
        "merged_modules": len(pairs),
        "scale": scale,
        "r": cfg["r"],
        "lora_alpha": cfg["lora_alpha"],
        "mean_rel_delta_norm": round(sum(rel_norms) / len(rel_norms), 6),
        "max_rel_delta_norm": round(max(rel_norms), 6),
    }


def run(cmd: list, log_path: Path) -> None:
    print("[run]", " ".join(str(c) for c in cmd), flush=True)
    with open(log_path, "a") as log:
        res = subprocess.run([str(c) for c in cmd], stdout=log, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        tail = log_path.read_text().splitlines()[-40:]
        print("\n".join(tail), flush=True)
        raise SystemExit(f"command failed ({res.returncode}): {cmd[0]}")


def main() -> None:
    args = parse_args()
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / f"{args.name}.convert.log"
    snap = Path(snapshot_download(args.model_id, local_files_only=True))
    manifest = {"model_id": args.model_id, "adapter": str(args.adapter_dir) if args.adapter_dir else None}

    if args.adapter_dir:
        merged = args.out_dir / f"{args.name}-merged-hf"
        t = time.time()
        manifest["merge"] = merge(snap, args.adapter_dir, merged)
        manifest["merge"]["seconds"] = round(time.time() - t, 1)
        print("[merge]", json.dumps(manifest["merge"]), flush=True)
        src = merged
    else:
        src = snap

    convert = args.llama_cpp_src / "convert_hf_to_gguf.py"
    inter = args.out_dir / f"{args.name}-{args.intermediate}.gguf"
    t = time.time()
    run([sys.executable, convert, src, "--outtype", args.intermediate, "--outfile", inter], log_path)
    manifest["convert_seconds"] = round(time.time() - t, 1)

    finals = []
    if args.quant.lower() != "none":
        final = args.out_dir / f"{args.name}-{args.quant}.gguf"
        cmd = [args.llama_cpp_bin / "llama-quantize"]
        if args.intermediate == "q8_0":
            cmd.append("--allow-requantize")
        t = time.time()
        run(cmd + [inter, final, args.quant], log_path)
        manifest["quantize_seconds"] = round(time.time() - t, 1)
        finals.append(final)
        if not args.keep_intermediate:
            inter.unlink()
    else:
        finals.append(inter)

    if args.mmproj:
        mm = args.out_dir / f"mmproj-{args.name}-f16.gguf"
        run([sys.executable, convert, src, "--mmproj", "--outtype", "f16", "--outfile", mm], log_path)
        finals.append(mm)

    if args.adapter_dir and not args.keep_merged:
        shutil.rmtree(src)

    manifest["files"] = {f.name: {"bytes": f.stat().st_size, "sha256": sha256(f)} for f in finals}
    manifest["seconds"] = round(time.time() - t0, 1)
    with open(args.out_dir / f"{args.name}.manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=1)
    print("[export]", json.dumps(manifest), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    main()
