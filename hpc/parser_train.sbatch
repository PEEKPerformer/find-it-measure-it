#!/bin/bash
# LoRA fine-tune of the parser on one GPU, with per-epoch adapters and val-subset generations.
#
#   sbatch --time=02:00:00 --export=ALL,RUN_NAME=ft3000,TRAIN_FILE=train.jsonl,EPOCHS=3 hpc/parser_train.sbatch
#
# Env: RUN_NAME, TRAIN_FILE=train.jsonl, EPOCHS=3, LR=2e-4, LORA_RANK=16, BATCH_SIZE=8, GRAD_ACCUM=2,
#      GEN_EPOCHS=all, EXTRA_ARGS (verbatim). Several runs in one job: RUN_SPECS="name:file:epochs ..."
#
#SBATCH --job-name=parser_train
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=general-gpu
#SBATCH --constraint=a100
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/mic_hackathon/parser/logs/%x_%j.out

set -euo pipefail
T0=$SECONDS
CODE=${CODE:-/scratch/YOUR_ACCOUNT/$USER/mic_hackathon/parser/code}
# shellcheck disable=SC1091
source "$CODE/hpc/parser_env.sh"
echo "[train] id=$SLURM_JOB_ID host=$(hostname) start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

SPECS=${RUN_SPECS:-"${RUN_NAME}:${TRAIN_FILE:-train.jsonl}:${EPOCHS:-3}"}
for S in $SPECS; do
    IFS=: read -r NAME FILE EP <<< "$S"
    echo "[train] run=$NAME file=$FILE epochs=$EP $(date -Is)"
    python "$CODE/scripts/parser_llm/train_lora.py" --data-dir "$PARSER_ROOT/data" --train-file "$FILE" \
        --output-dir "$PARSER_ROOT/runs/$NAME" --epochs "$EP" --lr "${LR:-2e-4}" --lora-rank "${LORA_RANK:-16}" \
        --batch-size "${BATCH_SIZE:-8}" --grad-accum "${GRAD_ACCUM:-2}" --gen-epochs "${GEN_EPOCHS:-all}" ${EXTRA_ARGS:-}
done

du -sh "$PARSER_ROOT" | sed "s#$MH_ROOT#\$MH_ROOT#"
df -h "$MH_ROOT" | tail -1
echo "[train] done wall=$((SECONDS-T0))s end=$(date -Is)"
