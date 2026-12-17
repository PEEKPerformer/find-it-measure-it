#!/bin/bash
# CPU job: convert a PEFT LoRA adapter to a GGUF LoRA (llama.cpp convert_lora_to_gguf.py, b11669),
# so the Mac can apply it at run time to the base Q4_K_M GGUF it already has (no 2.6 GB pull).
#   sbatch --export=ALL,CODE=$SCR/vlm_v2,RUN_NAME=sim2_r16 hpc/vlm_lora2gguf.sbatch
# Writes $VLM_ROOT/export/lora/$RUN_NAME-lora-f16.gguf and prints its sha256.
#SBATCH --job-name=vlm2_lora2gguf
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/mic_hackathon/logs/%x_%j.out
set -euo pipefail
CODE=${CODE:-/scratch/YOUR_ACCOUNT/$USER/mic_hackathon/vlm_v2}
source "$CODE/hpc/vlm_env.sh"
export HF_HUB_OFFLINE=1
: "${RUN_NAME:?set RUN_NAME}"
BASE=$(ls -d $HF_HOME/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ | head -1)
OUT=$VLM_ROOT/export/lora
mkdir -p $OUT
cd $LLAMA_CPP_SRC
python convert_lora_to_gguf.py --base "$BASE" --outtype ${OUTTYPE:-f16} \
    --outfile $OUT/$RUN_NAME-lora-${OUTTYPE:-f16}.gguf $VLM_ROOT/runs/$RUN_NAME/adapter 2>&1 | tail -25 | sed "s#$VLM_ROOT#\$VLM_ROOT#g"
ls -l $OUT | sed "s#$USER#NETID#g"
sha256sum $OUT/$RUN_NAME-lora-${OUTTYPE:-f16}.gguf | sed "s#$VLM_ROOT#\$VLM_ROOT#g"
