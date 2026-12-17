#!/bin/bash
# Quick CPU check of scripts/overnight/sim_val.py on given checkpoints (CKPTS="a b"). Synthetic only.
#SBATCH --job-name=simvaldbg
#SBATCH --partition=debug
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=hpc/logs/%x_%j.out
set -euo pipefail
ROOT=/scratch/YOUR_ACCOUNT/$USER/mic_hackathon
export MPLCONFIGDIR=$ROOT/cache/mpl TMPDIR=$ROOT/cache/tmp PYTHONNOUSERSITE=1
module purge >/dev/null 2>&1 || true
module load python/3.12.14
source "$ROOT/env/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH=$PWD/src:$ROOT/recon/deps OMP_NUM_THREADS=8
for c in $CKPTS; do
  python scripts/overnight/sim_val.py --ckpt "$c" --name "$(basename $(dirname $c))" --device cpu \
     --val configs/sim_full.json:outputs/sim/val_256_full --val configs/sim_v2.json:outputs/sim/val_256_v2 \
     --out "$(dirname $c)/sim_val.json"
done
