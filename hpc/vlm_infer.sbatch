#!/bin/bash
# Batch inference on one GPU: base model + optional LoRA adapter over a JSONL in
# the dataset contract. Partition / GPU type / time on the sbatch command line:
#
#   sbatch --partition=general-gpu --constraint=a30 --time=00:20:00 \
#          --export=ALL,RUN_NAME=dry_r16,ALSO_BASE=1 hpc/vlm_infer.sbatch
#
# Env vars (defaults):
#   MODEL_ID=Qwen/Qwen3.5-4B
#   RUN_NAME            -> ADAPTER_DIR=$VLM_ROOT/runs/$RUN_NAME/adapter (unset both = base only)
#   ADAPTER_DIR         explicit adapter path (overrides RUN_NAME)
#   DATA_JSONL=$VLM_ROOT/data/dummy_vlm/val.jsonl
#   OUT_DIR=$VLM_ROOT/runs/$RUN_NAME/infer   (or $VLM_ROOT/infer/base_<jobid>)
#   ALSO_BASE=1         with an adapter, also run the base on the same data
#   BATCH_SIZE=8 MAX_NEW_TOKENS=192 LIMIT= (all)
#   DATA_JSONLS="x.jsonl y.jsonl"  run several sets in one job (outputs in $OUT_DIR/<stem>/)
#
#SBATCH --job-name=vlm_infer
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=general-gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/mic_hackathon/logs/%x_%j.out

set -euo pipefail
T0=$SECONDS
CODE=${CODE:-/scratch/YOUR_ACCOUNT/$USER/mic_hackathon/code}   # override: --export=ALL,CODE=...
# shellcheck disable=SC1091
source "$CODE/hpc/vlm_env.sh"
export HF_HUB_OFFLINE=1

MODEL_ID=${MODEL_ID:-Qwen/Qwen3.5-4B}
DATA_JSONL=${DATA_JSONL:-$VLM_ROOT/data/dummy_vlm/val.jsonl}
if [ -z "${ADAPTER_DIR:-}" ] && [ -n "${RUN_NAME:-}" ]; then
    ADAPTER_DIR=$VLM_ROOT/runs/$RUN_NAME/adapter
fi
if [ -n "${ADAPTER_DIR:-}" ]; then
    OUT_DIR=${OUT_DIR:-$(dirname "$ADAPTER_DIR")/infer}
    ADAPTER_ARGS=(--adapter-dir "$ADAPTER_DIR")
    [ "${ALSO_BASE:-1}" = "1" ] && ADAPTER_ARGS+=(--also-base)
else
    OUT_DIR=${OUT_DIR:-$VLM_ROOT/infer/base_$SLURM_JOB_ID}
    ADAPTER_ARGS=()
fi
LIMIT_ARGS=()
[ -n "${LIMIT:-}" ] && LIMIT_ARGS=(--limit "$LIMIT")

echo "[infer] id=$SLURM_JOB_ID host=$(hostname) start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# DATA_JSONLS="a.jsonl b.jsonl": several sets in one job, results in $OUT_DIR/<stem>/ each
if [ -n "${DATA_JSONLS:-}" ]; then
    for J in $DATA_JSONLS; do
        STEM=$(basename "$J" .jsonl)
        echo "[infer] $STEM $(date -Is)"
        python "$CODE/scripts/vlm/infer_vlm.py" --model-id "$MODEL_ID" \
            --data-jsonl "$J" --out-dir "$OUT_DIR/$STEM" \
            --batch-size "${BATCH_SIZE:-8}" --max-new-tokens "${MAX_NEW_TOKENS:-192}" \
            "${ADAPTER_ARGS[@]}" "${LIMIT_ARGS[@]}"
    done
else
python "$CODE/scripts/vlm/infer_vlm.py" --model-id "$MODEL_ID" \
    --data-jsonl "$DATA_JSONL" --out-dir "$OUT_DIR" \
    --batch-size "${BATCH_SIZE:-8}" --max-new-tokens "${MAX_NEW_TOKENS:-192}" \
    "${ADAPTER_ARGS[@]}" "${LIMIT_ARGS[@]}"
fi

du -sh "$VLM_ROOT" | sed "s#$VLM_ROOT#\$VLM_ROOT#"
echo "[infer] done wall=$((SECONDS-T0))s end=$(date -Is)"
