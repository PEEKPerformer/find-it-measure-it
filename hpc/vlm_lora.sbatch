#!/bin/bash
# LoRA fine-tune of the VLM on one GPU. Partition, GPU type and wall time are
# set on the sbatch command line (command-line flags override the defaults
# below); training knobs are environment variables:
#
#   sbatch --partition=general-gpu --constraint=a30 --time=00:50:00 \
#          --export=ALL,RUN_NAME=dry_a30,MAX_STEPS=100,LORA_RANK=16,LR=2e-4 \
#          hpc/vlm_lora.sbatch
#
# Env vars (defaults): MODEL_ID=Qwen/Qwen3.5-4B DATA_DIR=$VLM_ROOT/data/dummy_vlm
#   RUN_NAME=run_<jobid> MAX_STEPS=100 LORA_RANK=16 LR=2e-4 BATCH_SIZE=4
#   GRAD_ACCUM=2 MAX_EVAL_GEN=50 EXTRA_ARGS="" (passed through verbatim)
#
#SBATCH --job-name=vlm_lora
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=general-gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:50:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/mic_hackathon/logs/%x_%j.out

set -euo pipefail
T0=$SECONDS
CODE=${CODE:-/scratch/YOUR_ACCOUNT/$USER/mic_hackathon/code}   # override: --export=ALL,CODE=...
# shellcheck disable=SC1091
source "$CODE/hpc/vlm_env.sh"

MODEL_ID=${MODEL_ID:-Qwen/Qwen3.5-4B}
DATA_DIR=${DATA_DIR:-$VLM_ROOT/data/dummy_vlm}
RUN_NAME=${RUN_NAME:-run_${SLURM_JOB_ID}}
RUN_DIR=$VLM_ROOT/runs/$RUN_NAME
mkdir -p "$RUN_DIR"
export HF_HUB_OFFLINE=1   # weights were fetched by the env job

echo "[job] id=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) run=$RUN_NAME"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# nvidia-smi sees every GPU on the node (and their index need not match
# CUDA_VISIBLE_DEVICES), so log per-process memory and keep our own PIDs later
nvidia-smi --query-compute-apps=timestamp,pid,used_memory --format=csv -l 10 > "$RUN_DIR/nvidia_smi.csv" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

python "$CODE/scripts/vlm/train_vlm_lora.py" \
    --model-id "$MODEL_ID" \
    --data-dir "$DATA_DIR" \
    --output-dir "$RUN_DIR" \
    --max-steps "${MAX_STEPS:-100}" \
    --lora-rank "${LORA_RANK:-16}" \
    --lr "${LR:-2e-4}" \
    --batch-size "${BATCH_SIZE:-4}" \
    --grad-accum "${GRAD_ACCUM:-2}" \
    --max-eval-gen "${MAX_EVAL_GEN:-50}" \
    --num-workers 4 \
    ${EXTRA_ARGS:-}

kill $SMI_PID 2>/dev/null || true
echo "[job] torch peak memory: see summary.json in the run dir (max_alloc_gb / max_reserved_gb)"
du -sh "$RUN_DIR" | sed "s#$VLM_ROOT#\$VLM_ROOT#"
du -sh "$VLM_ROOT" | sed "s#$VLM_ROOT#\$VLM_ROOT#"
echo "[job] done wall=$((SECONDS-T0))s end=$(date -Is)"
