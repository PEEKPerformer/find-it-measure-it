#!/bin/bash
# Draft SLURM job: neural BSD reconstruction, synthetic data only (no sponsor data needed on the
# cluster; the simulator defaults are plain numbers in configs/sim_default.json).
#
# Submit from the repo root (SLURM opens the log file before the script runs, so create the log
# directory first):  mkdir -p hpc/logs
#                              sbatch hpc/train_recon.sbatch            (5-seed deep ensemble, array 0-4)
#                              sbatch --array=0 hpc/train_recon.sbatch  (one model)
# Resubmit the same command after a time-out: training resumes from out_dir/last.pt.
#
# Resources: data are generated on the fly by CPU workers (~70-100 ms per 256^2 sample per core),
# so the job is CPU-bound: 16 cores give ~9-14 it/s at batch 16 on any of the A100 / L40 / A30
# cards. 120k steps take ~3-4 h per seed. Disk: ~130 MB per seed (last.pt + best.pt + log), plus a
# ~85 MB validation set (outputs/sim/val_256.*) and a ~200 MB synthetic evaluation set
# (outputs/sim/eval_512.*), each written once; no training shards. 5 seeds: < 1 GB in total.
# Array tasks share outputs/sim/; set files are written atomically and are deterministic, so
# concurrent tasks may each generate them (about 1 min) without corrupting them.
#
# One-time environment (PLACEHOLDER: adapt to the cluster's conda setup):
#   module load cuda/12.4            # or cuda/13.0
#   conda create -y -n fimi python=3.12 && conda activate fimi
#   pip install torch --index-url https://download.pytorch.org/whl/cu124   # wheel matching the CUDA module
#   pip install -e .                 # numpy, scipy, scikit-image, ... from pyproject.toml
#
#SBATCH --job-name=fimi-recon
#SBATCH --partition=general-gpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --gres=gpu:1
##SBATCH --constraint=a100          # PLACEHOLDER: optional card type (a100 / l40 / a30); any works
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --array=0-4
#SBATCH --output=hpc/logs/%x_%A_%a.out

set -euo pipefail
mkdir -p hpc/logs

module purge
module load cuda/12.4                # PLACEHOLDER: or cuda/13.0, matching the torch wheel
# PLACEHOLDER: activate the environment created above
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fimi

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one thread per data worker
cd "${SLURM_SUBMIT_DIR}"

SEED=${SLURM_ARRAY_TASK_ID:-0}
OUT=outputs/nn/runs/full_s${SEED}
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-16} - 1 ))

nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# USR1 (5 min before the limit) -> forwarded to python, which checkpoints and exits cleanly.
python scripts/train_recon.py --config configs/recon_full.json --resume \
    --set seed=${SEED} --set out_dir=${OUT} --set train.num_workers=${WORKERS} &
PID=$!
trap 'kill -USR1 ${PID} 2>/dev/null' USR1
wait ${PID} || wait ${PID}

# Synthetic benchmark of the best checkpoint (classical and oracle baselines; ~10 min on CPU+GPU).
if [ -f "${OUT}/best.pt" ] && grep -q '"stop_reason": "steps"' "${OUT}/result.json"; then
    python scripts/train_recon.py --eval-sim "${OUT}/best.pt" --eval-n 30 --eval-size 512
fi
