#!/bin/bash
# CPU job: merge the LoRA adapter, convert to GGUF, quantize, and smoke-test the
# result with llama-server (CPU) on a few val examples before anything is
# copied to the Mac.
#
#   sbatch --export=ALL,RUN_NAME=dry_a30 hpc/vlm_export.sbatch
#
# Env vars (defaults): RUN_NAME (required) MODEL_ID=Qwen/Qwen3.5-4B NAME=qwen35-4b-$RUN_NAME
#   QUANT=Q4_K_M INTERMEDIATE=q8_0 EXPORT_BASE=0 (1: also export the untuned base
#   for a zero-shot baseline) SMOKE_N=0 DATA_DIR=$VLM_ROOT/data/dummy_vlm
#
#SBATCH --job-name=vlm_export
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=general
#SBATCH --exclude=cn[473-479]
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/mic_hackathon/logs/%x_%j.out

set -euo pipefail
T0=$SECONDS
CODE=${CODE:-/scratch/YOUR_ACCOUNT/$USER/mic_hackathon/code}   # override: --export=ALL,CODE=...
# shellcheck disable=SC1091
source "$CODE/hpc/vlm_env.sh"
export HF_HUB_OFFLINE=1

: "${RUN_NAME:?set RUN_NAME}"
MODEL_ID=${MODEL_ID:-Qwen/Qwen3.5-4B}
NAME=${NAME:-qwen35-4b-$RUN_NAME}
QUANT=${QUANT:-Q4_K_M}
INTERMEDIATE=${INTERMEDIATE:-q8_0}
EXPORT_BASE=${EXPORT_BASE:-0}
SMOKE_N=${SMOKE_N:-0}
DATA_DIR=${DATA_DIR:-$VLM_ROOT/data/dummy_vlm}
OUT=$VLM_ROOT/export/$RUN_NAME
mkdir -p "$OUT"
echo "[export] id=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) run=$RUN_NAME"

python "$CODE/scripts/vlm/export_vlm_gguf.py" --model-id "$MODEL_ID" \
    --adapter-dir "$VLM_ROOT/runs/$RUN_NAME/adapter" --out-dir "$OUT" --name "$NAME" \
    --intermediate "$INTERMEDIATE" --quant "$QUANT"
du -sh "$VLM_ROOT" | sed "s#$VLM_ROOT#\$VLM_ROOT#"

if [ "$EXPORT_BASE" = "1" ] && [ ! -f "$VLM_ROOT/export/base/qwen35-4b-base-$QUANT.gguf" ]; then
    python "$CODE/scripts/vlm/export_vlm_gguf.py" --model-id "$MODEL_ID" \
        --out-dir "$VLM_ROOT/export/base" --name qwen35-4b-base \
        --intermediate "$INTERMEDIATE" --quant "$QUANT"
fi

# Optional CPU smoke test with llama-server at the Mac's build tag. NB: at
# b11669 the llama-server target also builds its web-UI assets, which failed on
# the compute node (job 35301861); default is therefore SMOKE_N=0.
MMPROJ=$VLM_ROOT/export/mmproj-base-f16.gguf
if [ "$SMOKE_N" -gt 0 ]; then
    if [ ! -x "$LLAMA_CPP_BIN/llama-server" ]; then
        cmake --build "$LLAMA_CPP_SRC/build" --target llama-server -j "${SLURM_CPUS_PER_TASK:-8}" \
            > "$VLM_ROOT/logs/llama_build_server.log" 2>&1 || { tail -30 "$VLM_ROOT/logs/llama_build_server.log"; exit 1; }
    fi
    python "$CODE/scripts/vlm/infer_vlm_local.py" --server-bin "$LLAMA_CPP_BIN/llama-server" --ngl 0 \
        --threads "${SLURM_CPUS_PER_TASK:-8}" --port $((20000 + SLURM_JOB_ID % 20000)) \
        --model "$OUT/$NAME-$QUANT.gguf" --mmproj "$MMPROJ" \
        --data-dir "$DATA_DIR" --split val --limit "$SMOKE_N" \
        --out "$OUT/smoke_predictions.jsonl" --server-log "$OUT/smoke_server.log" \
        --compare "$VLM_ROOT/runs/$RUN_NAME/predictions_after.jsonl"
fi

ls -1s "$OUT"
du -sh "$VLM_ROOT"/* | sed "s#$VLM_ROOT#\$VLM_ROOT#"
du -sh "$VLM_ROOT" | sed "s#$VLM_ROOT#\$VLM_ROOT#"
echo "[export] done wall=$((SECONDS-T0))s end=$(date -Is)"
