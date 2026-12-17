#!/bin/bash
# Simulator v2 calibration grid (synthetic only; CPU). Submit from $ROOT/overnight:
#   sbatch hpc/v2_calib_grid.sbatch
#SBATCH --job-name=v2calib
#SBATCH --partition=general
#SBATCH --exclude=cn[473-479]
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=hpc/logs/%x_%j.out
set -euo pipefail
ROOT=/scratch/YOUR_ACCOUNT/$USER/mic_hackathon
export MPLCONFIGDIR=$ROOT/cache/mpl TMPDIR=$ROOT/cache/tmp PYTHONNOUSERSITE=1
module purge >/dev/null 2>&1 || true
module load python/3.12.14
source "$ROOT/env/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH=$PWD/src:$ROOT/recon/deps
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/overnight/v2_calibrate.py grid --config configs/sim_v2.json --procs 31 --size 1000 --seeds 2
