#!/bin/bash
# Neural BSD reconstruction on the UConn Storrs cluster. Synthetic data only: nothing from data/
# or outputs/ is needed or copied. Cluster-specific version of hpc/train_recon.sbatch.
#
# Layout on the cluster (all inside one owner-only scratch directory):
#   $ROOT/env        Python 3.12 venv with torch (shared with the VLM jobs)
#   $ROOT/recon      this repo's src/, scripts/, configs/, hpc/ (rsynced; no data)
#   $ROOT/recon/deps scipy, tifffile, matplotlib installed with pip --target on first run
#
# Submit from $ROOT/recon:
#   sbatch --array=0 --time=00:20:00 --export=ALL,SMOKE=1 hpc/train_recon_storrs.sbatch   # smoke test
#   sbatch hpc/train_recon_storrs.sbatch                                                  # 3 seeds
# Resubmitting resumes each seed from its last checkpoint.
#
#SBATCH --job-name=fimi-recon
#SBATCH --partition=general-gpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --array=0-2
#SBATCH --output=hpc/logs/%x_%A_%a.out

set -euo pipefail

ROOT=/scratch/YOUR_ACCOUNT/$USER/mic_hackathon
export PIP_CACHE_DIR=$ROOT/cache/pip MPLCONFIGDIR=$ROOT/cache/mpl TMPDIR=$ROOT/cache/tmp
export TORCH_HOME=$ROOT/cache/torch CUDA_CACHE_PATH=$ROOT/cache/nv PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$MPLCONFIGDIR" "$TMPDIR" hpc/logs

module purge >/dev/null 2>&1 || true
module load python/3.12.14
source "$ROOT/env/bin/activate"

cd "${SLURM_SUBMIT_DIR}"
DEPS=$PWD/deps
# Light dependencies the shared env lacks. --no-deps so the env's numpy/torch are never shadowed.
# mkdir is atomic, so only one array task installs; the others wait for the marker file.
if mkdir "$DEPS.lock" 2>/dev/null; then
    if [ ! -f "$DEPS/.ok" ]; then
        pip install --quiet --no-deps --target "$DEPS" scipy tifffile matplotlib contourpy cycler \
            fonttools kiwisolver packaging pillow pyparsing python-dateutil six
        touch "$DEPS/.ok"
    fi
    rmdir "$DEPS.lock"
fi
for _ in $(seq 60); do [ -f "$DEPS/.ok" ] && break; sleep 10; done
[ -f "$DEPS/.ok" ] || { echo "dependency install did not finish"; exit 1; }
export PYTHONPATH=$PWD/src:$DEPS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one thread per data worker

SEED=${SLURM_ARRAY_TASK_ID:-0}
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-16} - 1 ))
EXTRA=()
OUT=outputs/nn/runs/full_s${SEED}
if [ "${SMOKE:-0}" = "1" ]; then
    OUT=outputs/nn/runs/smoke_s${SEED}
    EXTRA=(--set train.steps=300 --set train.val_every=150 --set train.ckpt_every=150 --set train.max_minutes=10)
fi

nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import torch, scipy, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'scipy', scipy.__version__, 'numpy', numpy.__version__)"

# USR1 arrives 5 min before the wall limit; the trainer checkpoints and exits cleanly on it.
python scripts/train_recon.py --config configs/recon_full_storrs.json --resume \
    --set seed=${SEED} --set out_dir=${OUT} --set train.num_workers=${WORKERS} "${EXTRA[@]}" &
PID=$!
trap 'kill -USR1 ${PID} 2>/dev/null' USR1
wait ${PID} || wait ${PID}

if [ "${SMOKE:-0}" != "1" ] && [ -f "${OUT}/best.pt" ] && grep -q '"stop_reason": "steps"' "${OUT}/result.json"; then
    python scripts/train_recon.py --eval-sim "${OUT}/best.pt" --eval-n 30 --eval-size 512
fi
