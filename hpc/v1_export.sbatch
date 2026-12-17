#!/bin/bash
# Convert the three v1 seeds' annealed last.pt (with optimizer state, 64 MB) into weights-only fp16
# files with their own height-sd calibration on the v1 synthetic validation set; optionally run
# sim_val on both validation sets (SIMVAL=1, needs configs/sim_v2.json). CPU only. Submit from
# $ROOT/overnight:  sbatch hpc/v1_export.sbatch   |   sbatch --export=ALL,SIMVAL=1,SKIP_EXPORT=1 hpc/v1_export.sbatch
#SBATCH --job-name=v1export
#SBATCH --partition=general
#SBATCH --exclude=cn[473-479]
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=hpc/logs/%x_%j.out
set -euo pipefail
ROOT=/scratch/YOUR_ACCOUNT/$USER/mic_hackathon
export MPLCONFIGDIR=$ROOT/cache/mpl TMPDIR=$ROOT/cache/tmp PYTHONNOUSERSITE=1
module purge >/dev/null 2>&1 || true
module load python/3.12.14
source "$ROOT/env/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH=$PWD/src:$ROOT/recon/deps
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
for k in 0 1 2; do
  src=$ROOT/recon/outputs/nn/runs/full_s$k
  out=outputs/nn/runs/v1_full_s${k}_last
  mkdir -p "$out"
  if [ "${SKIP_EXPORT:-0}" != "1" ]; then
    python scripts/overnight/export_fp16.py --in "$src/last.pt" --out "$out/final_fp16.pt" --device cpu \
        --calibrate --val-config configs/sim_full.json --val-path outputs/sim/val_256_full
    cp "$src/config.json" "$src/log.csv" "$src/result.json" "$out/"
  fi
  if [ "${SIMVAL:-0}" = "1" ]; then
    python scripts/overnight/sim_val.py --ckpt "$out/final_fp16.pt" --name "v1_full_s${k}_last" --device cpu \
        --val configs/sim_full.json:outputs/sim/val_256_full --val configs/sim_v2.json:outputs/sim/val_256_v2 \
        --out "$out/sim_val.json"
  fi
done
echo done
