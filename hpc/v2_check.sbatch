#!/bin/bash
# Combined check of simulator v2 at the presets' own settings beside v1 (synthetic only, CPU).
#SBATCH --job-name=v2check
#SBATCH --partition=general
#SBATCH --exclude=cn[473-479]
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=hpc/logs/%x_%j.out
set -euo pipefail
ROOT=/scratch/YOUR_ACCOUNT/$USER/mic_hackathon
export MPLCONFIGDIR=$ROOT/cache/mpl TMPDIR=$ROOT/cache/tmp PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
module purge >/dev/null 2>&1 || true
module load python/3.12.14
source "$ROOT/env/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH=$PWD/src:$ROOT/recon/deps
python scripts/overnight/v2_calibrate.py check --procs 31 --size 1000 --seeds 8 --configs configs/sim_default.json configs/sim_v2.json
