#!/bin/bash
# Parser inference on one GPU (base model, or base + LoRA adapter merged), free and/or constrained.
#
#   sbatch --time=01:30:00 --export=ALL,OUT_NAME=base_sel,RUNS="zs_free:zs:val_sel200.jsonl:0:0:512 ..." \
#          hpc/parser_infer.sbatch
#
# Env: OUT_NAME (-> $PARSER_ROOT/runs/$OUT_NAME), RUNS (base-model runs, space-separated
#      name:variant:file:constrained:thinking:max_new), ADAPTER (adapter dir relative to $PARSER_ROOT/runs) and
#      ADAPTER_RUNS (runs after the adapter is merged), BATCH_SIZE=16, LATENCY_N=8, LIMIT (optional)
#
#SBATCH --job-name=parser_infer
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=general-gpu
#SBATCH --constraint=a100
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/mic_hackathon/parser/logs/%x_%j.out

set -euo pipefail
T0=$SECONDS
CODE=${CODE:-/scratch/YOUR_ACCOUNT/$USER/mic_hackathon/parser/code}
# shellcheck disable=SC1091
source "$CODE/hpc/parser_env.sh"
echo "[infer] id=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) out=$OUT_NAME"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

ARGS=()
for R in ${RUNS:-}; do ARGS+=(--run "$R"); done
for R in ${ADAPTER_RUNS:-}; do ARGS+=(--adapter-run "$R"); done
[ -n "${ADAPTER:-}" ] && ARGS+=(--adapter-dir "$PARSER_ROOT/runs/$ADAPTER")
[ -n "${LIMIT:-}" ] && ARGS+=(--limit "$LIMIT")
python "$CODE/scripts/parser_llm/infer.py" --data-dir "$PARSER_ROOT/data" --out-dir "$PARSER_ROOT/runs/$OUT_NAME" \
    --batch-size "${BATCH_SIZE:-16}" --latency-n "${LATENCY_N:-8}" "${ARGS[@]}"

du -sh "$PARSER_ROOT" | sed "s#$MH_ROOT#\$MH_ROOT#"
df -h "$MH_ROOT" | tail -1
echo "[infer] done wall=$((SECONDS-T0))s end=$(date -Is)"
