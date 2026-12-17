#!/bin/bash
# GPU job: bf16 batch inference of LoRA adapters on simulated sets (synthetic only), round two.
# TASKS="model|adapter_dir|data_jsonl ..."; outputs go to $VLM_ROOT/runs/r2_sim_pred/<model>_on_<sim>_<split>/,
# with <sim> = v1 for data/vlm_real and v2 for data/vlm_v2, <split> = the JSONL stem.
#   sbatch --export=ALL,CODE=$SCR/vlm_v2,TASKS="v2|$SCR/runs/sim2_r16/adapter|$SCR/data/vlm_v2/val.jsonl ..." \
#       hpc/vlm_siminfer.sbatch
#SBATCH --job-name=vlm2_siminfer
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=general-gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/mic_hackathon/logs/%x_%j.out
set -euo pipefail
T0=$SECONDS
CODE=${CODE:-/scratch/YOUR_ACCOUNT/$USER/mic_hackathon/vlm_v2}
source "$CODE/hpc/vlm_env.sh"
export HF_HUB_OFFLINE=1
echo "[siminfer] id=$SLURM_JOB_ID host=$(hostname) start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for T in $TASKS; do
    IFS='|' read -r MODEL ADAPTER JSONL <<< "$T"
    SIM=$(basename "$(dirname "$JSONL")"); SPLIT=$(basename "$JSONL" .jsonl)
    case $SIM in vlm_real) SIM=v1 ;; vlm_v2) SIM=v2 ;; esac
    OUT=$VLM_ROOT/runs/r2_sim_pred/${MODEL}_on_${SIM}_${SPLIT}
    if [ -f "$OUT/predictions_adapter.jsonl" ]; then echo "[siminfer] skip $MODEL on $SIM $SPLIT (done)"; continue; fi
    echo "[siminfer] $MODEL on $SIM $SPLIT $(date -Is)"
    python "$CODE/scripts/vlm/infer_vlm.py" --model-id Qwen/Qwen3.5-4B --adapter-dir "$ADAPTER" \
        --data-jsonl "$JSONL" --out-dir "$OUT" --batch-size 8 --max-new-tokens 192 2>&1 | grep -v "^\[batch" | tail -4 | sed "s#$VLM_ROOT#\$VLM_ROOT#g"
done
echo "[siminfer] done wall=$((SECONDS-T0))s end=$(date -Is)"
