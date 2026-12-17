#!/bin/bash
# Gap-3 statistic on synthetic training draws, v1 (sim_full) vs v2. CPU only.
#SBATCH --job-name=v2longwave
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
python scripts/overnight/v2_longwave_stats.py --procs 31 --n 300 --size 512
