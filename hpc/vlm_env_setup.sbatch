#!/bin/bash
# Build the VLM fine-tuning environment inside scratch (idempotent: re-running
# skips finished steps). Runs on the debug partition (CPU is enough: the GPU
# check happens at the start of the training job).
#
#   sbatch hpc/vlm_env_setup.sbatch            # from $VLM_ROOT/code
#
#SBATCH --job-name=vlm_env
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/mic_hackathon/logs/%x_%j.out

set -euo pipefail
T0=$SECONDS
CODE=/scratch/YOUR_ACCOUNT/$USER/mic_hackathon/code
# shellcheck disable=SC1091
source "$CODE/hpc/vlm_env.sh"
cd "$VLM_ROOT"
echo "[env] host=$(hostname) start=$(date -Is)"

MODEL_ID=${MODEL_ID:-Qwen/Qwen3.5-4B}
LLAMA_TAG=${LLAMA_TAG:-b11669}   # same build as the Mac's Homebrew llama.cpp 0.7.0

# 1. venv from the RHEL9 python module ---------------------------------------
# NB: plain `python` on the nodes is the system 3.9; use the module's python3.12
if [ ! -x "$VLM_ROOT/env/bin/python" ]; then
    python3.12 -m venv "$VLM_ROOT/env"
fi
# shellcheck disable=SC1091
source "$VLM_ROOT/env/bin/activate"
python -m pip install --quiet --upgrade pip uv

if [ ! -f "$VLM_ROOT/env/.installed" ]; then
    uv pip install \
        --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cu126 \
        "torch==2.14.1+cu126" "torchvision==0.29.1+cu126" \
        "transformers==5.27.1" "peft==0.22.0" "accelerate==1.16.0" \
        "flash-linear-attention==0.6.1" \
        "huggingface_hub" "safetensors" "pillow" "numpy" \
        "sentencepiece" "protobuf" "pyyaml" "tqdm" "requests"
    touch "$VLM_ROOT/env/.installed"
fi
uv pip freeze > "$VLM_ROOT/env_freeze.txt"
echo "[env] installed $(wc -l < "$VLM_ROOT/env_freeze.txt") packages; t=$((SECONDS-T0))s"

python - <<'EOF'
import torch, transformers, peft, accelerate
print("[env] torch", torch.__version__, "cuda build", torch.version.cuda, "cuda available", torch.cuda.is_available())
print("[env] transformers", transformers.__version__, "peft", peft.__version__, "accelerate", accelerate.__version__)
try:
    import fla
    print("[env] fla", getattr(fla, "__version__", "?"))
except Exception as e:  # noqa: BLE001
    print("[env] fla import failed:", repr(e))
EOF

# 2. model weights into HF_HOME ----------------------------------------------
python - <<EOF
from huggingface_hub import snapshot_download
p = snapshot_download("$MODEL_ID")
print("[env] snapshot ok:", p.split("/hub/")[-1])
EOF
echo "[env] model downloaded; t=$((SECONDS-T0))s"

# 3. prompt/template sanity check on one dummy example (no model weights) ----
if [ -f "$VLM_ROOT/data/dummy_vlm/train.jsonl" ]; then
    python "$CODE/scripts/vlm/train_vlm_lora.py" --model-id "$MODEL_ID" \
        --data-dir "$VLM_ROOT/data/dummy_vlm" --output-dir "$VLM_ROOT/runs/_check" --check-only
fi

# 4. llama.cpp at the Mac's build tag: converter + CPU llama-quantize --------
if [ ! -x "$LLAMA_CPP_BIN/llama-quantize" ]; then
    mkdir -p "$VLM_ROOT/tools"
    cd "$VLM_ROOT/tools"
    if [ ! -d llama.cpp ]; then
        wget -q "https://github.com/ggml-org/llama.cpp/archive/refs/tags/${LLAMA_TAG}.tar.gz" -O llama.cpp.tar.gz
        tar xzf llama.cpp.tar.gz
        mv "llama.cpp-${LLAMA_TAG}" llama.cpp
        rm -f llama.cpp.tar.gz
    fi
    cd llama.cpp
    cmake -S . -B build -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
          -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release > "$VLM_ROOT/logs/llama_cmake.log" 2>&1
    cmake --build build --target llama-quantize llama-mtmd-cli -j "${SLURM_CPUS_PER_TASK:-8}" \
          > "$VLM_ROOT/logs/llama_build.log" 2>&1 || { tail -40 "$VLM_ROOT/logs/llama_build.log"; exit 1; }
    cd "$VLM_ROOT"
fi
"$LLAMA_CPP_BIN/llama-quantize" --help 2>&1 | head -2 || true
echo "[env] llama.cpp ready; t=$((SECONDS-T0))s"

# 5. converter smoke test on the base model: vocab only + vision projector ----
SNAP=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL_ID', local_files_only=True))")
mkdir -p "$VLM_ROOT/export"
python "$LLAMA_CPP_SRC/convert_hf_to_gguf.py" "$SNAP" --vocab-only \
    --outfile "$VLM_ROOT/cache/tmp/vocab_test.gguf" > "$VLM_ROOT/logs/convert_vocab.log" 2>&1 \
    && echo "[env] vocab-only conversion OK" \
    || { echo "[env] vocab-only conversion FAILED"; tail -30 "$VLM_ROOT/logs/convert_vocab.log"; }
rm -f "$VLM_ROOT/cache/tmp/vocab_test.gguf"
if [ ! -f "$VLM_ROOT/export/mmproj-base-f16.gguf" ]; then
    python "$LLAMA_CPP_SRC/convert_hf_to_gguf.py" "$SNAP" --mmproj --outtype f16 \
        --outfile "$VLM_ROOT/export/mmproj-base-f16.gguf" > "$VLM_ROOT/logs/convert_mmproj.log" 2>&1 \
        && echo "[env] mmproj conversion OK" \
        || { echo "[env] mmproj conversion FAILED"; tail -30 "$VLM_ROOT/logs/convert_mmproj.log"; }
fi

# 6. clean installer caches ---------------------------------------------------
rm -rf "${UV_CACHE_DIR:?}"/* "${PIP_CACHE_DIR:?}"/*
du -sh "$VLM_ROOT"/* 2>/dev/null | sed "s#$VLM_ROOT#\$VLM_ROOT#"
du -sh "$VLM_ROOT" | sed "s#$VLM_ROOT#\$VLM_ROOT#"
echo "[env] done; wall=$((SECONDS-T0))s end=$(date -Is)"
