#!/bin/bash
# CPU job: simulated contrast-explainer dataset (synthetic only; no sponsor data is read or written).
# Code lives in $VLM_ROOT/vlm_real (src/, configs/, scripts/, hpc/), data goes to $VLM_ROOT/data/vlm_real.
#
#   sbatch --export=ALL,CODE=/scratch/YOUR_ACCOUNT/$USER/mic_hackathon/vlm_real hpc/vlm_gen_data.sbatch
#
# Env vars (defaults): N_TRAIN=20000 N_VAL=1000 N_SHIFTED=1000 WORKERS=30 SPLITS="val shifted train"
#   DATA=$VLM_ROOT/data/vlm_real  GEN_ARGS="" (passed to make_sim_vlm_data.py; round two:
#   GEN_ARGS="--config $CODE/configs/sim_v2.json" DATA=$VLM_ROOT/data/vlm_v2)
#
#SBATCH --job-name=vlm_gen
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=general
#SBATCH --exclude=cn[473-479]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/mic_hackathon/logs/%x_%j.out

set -euo pipefail
T0=$SECONDS
CODE=${CODE:-/scratch/YOUR_ACCOUNT/$USER/mic_hackathon/vlm_real}
# shellcheck disable=SC1091
source "$CODE/hpc/vlm_env.sh"
DATA=${DATA:-$VLM_ROOT/data/vlm_real}
mkdir -p "$DATA"
DEPS=$CODE/deps
if [ ! -f "$DEPS/.ok" ]; then
    # scipy is the only extra the shared env lacks; --no-deps keeps the env's numpy
    pip install --quiet --no-deps --target "$DEPS" scipy
    touch "$DEPS/.ok"
fi
export PYTHONPATH=$CODE/src:$DEPS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "[gen] id=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) cpus=$SLURM_CPUS_PER_TASK"
python -c "import numpy, scipy, PIL; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'pillow', PIL.__version__)"

for SPLIT in ${SPLITS:-val shifted train}; do
    case $SPLIT in
        train) N=${N_TRAIN:-20000} ;;
        val) N=${N_VAL:-1000} ;;
        shifted) N=${N_SHIFTED:-1000} ;;
    esac
    echo "[gen] $SPLIT n=$N $(date -Is)"
    python "$CODE/scripts/vlm/make_sim_vlm_data.py" --split "$SPLIT" --n-examples "$N" \
        --workers "${WORKERS:-30}" --out-dir "$DATA" ${GEN_ARGS:-} 2>&1 | grep -v "^\[w" | tail -3 | cut -c1-2000
    du -sh "$DATA" | sed "s#$VLM_ROOT#\$VLM_ROOT#"
done
find "$DATA" -name '*.png' | wc -l
du -sh "$VLM_ROOT" | sed "s#$VLM_ROOT#\$VLM_ROOT#"
echo "[gen] done wall=$((SECONDS-T0))s end=$(date -Is)"
