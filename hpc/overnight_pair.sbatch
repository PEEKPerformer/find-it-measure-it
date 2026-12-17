#!/bin/bash
# Two reconstruction trainings on ONE GPU (the simulator, on CPU workers, is the bottleneck, so two
# runs share a GPU with little slow-down). Synthetic data only: nothing from data/ is needed or copied.
# Env/deps logic identical to hpc/train_recon_storrs.sbatch.
#
# Submit from $ROOT/recon (env vars; RUN_B may be empty for a single run):
#   DL=$(date -d "2026-12-15 06:30" +%s)
#   sbatch --job-name=ovn-ctrl --export=ALL,RUN_A=v2_ctrl_s0,CFG_A=configs/recon_v2_ctrl.json,SEED_A=0,\
#RUN_B=v2_ctrl_s1,CFG_B=configs/recon_v2_ctrl.json,SEED_B=1,DEADLINE=$DL hpc/overnight_pair.sbatch
#   EXTRA_A / EXTRA_B: extra "--set key=value" arguments, space separated (no spaces inside a value).
#   SMOKE=1: 300 steps, 12-minute budget, out dirs smoke_<run>, no sim_val.
# Each run trains with a time-budgeted cosine (train.time_budget_minutes = minutes to DEADLINE - 30,
# floor 20), so the learning rate is annealed before the deadline whenever the job starts; it writes
# snap_fp16.pt every export_every steps and final_fp16.pt (+ calibration) at the end. Resubmitting
# resumes from last.pt (elapsed time carries over).
#
#SBATCH --job-name=ovn-pair
#SBATCH --partition=general-gpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=80G
#SBATCH --time=11:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=hpc/logs/%x_%j.out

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
# mkdir is atomic, so only one job installs; the others wait for the marker file.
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

: "${RUN_A:?RUN_A is required}" "${CFG_A:?CFG_A is required}"
RUN_B=${RUN_B:-}; CFG_B=${CFG_B:-}; SEED_A=${SEED_A:-0}; SEED_B=${SEED_B:-0}
EXTRA_A=${EXTRA_A:-}; EXTRA_B=${EXTRA_B:-}
NOW=$(date +%s)
DEADLINE=${DEADLINE:-$(( NOW + 8 * 3600 ))}
BUDGET=$(( (DEADLINE - NOW) / 60 - 30 ))
[ "$BUDGET" -lt 20 ] && BUDGET=20
NRUN=1; [ -n "$RUN_B" ] && NRUN=2
CPUS=${SLURM_CPUS_PER_TASK:-32}
WORKERS=$(( (CPUS - 2) / NRUN ))
SMOKE_ARGS=()
PREFIX=""
if [ "${SMOKE:-0}" = "1" ]; then
    PREFIX="smoke_"
    BUDGET=12
    SMOKE_ARGS=(--set train.steps=300 --set train.val_every=150 --set train.ckpt_every=150 --set train.export_every=150 \
                --set train.max_minutes=15 --set train.warmup_steps=50)
fi
echo "job ${SLURM_JOB_ID:-local} on $(hostname -s) start $(date -Is); deadline $(date -d @${DEADLINE} -Is); budget ${BUDGET} min; ${NRUN} run(s), ${WORKERS} workers each"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import torch, scipy, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'scipy', scipy.__version__, 'numpy', numpy.__version__)"

PIDS=()
launch() {   # name config seed extra
    local name=$1 cfg=$2 seed=$3 extra=$4
    local out=outputs/nn/runs/${PREFIX}${name}
    mkdir -p "$out"
    # shellcheck disable=SC2086
    python scripts/train_recon.py --config "$cfg" --resume --set seed="$seed" --set out_dir="$out" \
        --set train.num_workers=${WORKERS} --set train.export_fp16=true --set train.time_budget_minutes=${BUDGET} \
        "${SMOKE_ARGS[@]}" $extra >> "$out/train.log" 2>&1 &
    PIDS+=($!)
    echo "launched ${PREFIX}${name} (config $cfg, seed $seed, extra '${extra}') pid $!"
}
launch "$RUN_A" "$CFG_A" "$SEED_A" "$EXTRA_A"
[ -n "$RUN_B" ] && launch "$RUN_B" "$CFG_B" "$SEED_B" "$EXTRA_B"

# USR1 arrives 10 min before the wall limit; each trainer checkpoints, exports and exits cleanly on it.
trap 'for p in "${PIDS[@]}"; do kill -USR1 "$p" 2>/dev/null || true; done' USR1
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader || true; done ) &
MON=$!
for p in "${PIDS[@]}"; do
    while kill -0 "$p" 2>/dev/null; do wait "$p" || true; done
done
kill "$MON" 2>/dev/null || true
echo "training finished $(date -Is)"

if [ "${SMOKE:-0}" != "1" ]; then
    for name in "$RUN_A" $RUN_B; do
        out=outputs/nn/runs/${name}
        if [ -f "$out/final_fp16.pt" ]; then
            python scripts/overnight/sim_val.py --ckpt "$out/final_fp16.pt" --name "$name" \
                --val configs/sim_full.json:outputs/sim/val_256_full \
                --val configs/sim_v2.json:outputs/sim/val_256_v2 \
                --out "$out/sim_val.json" >> "$out/train.log" 2>&1 || echo "sim_val failed for $name"
        else
            echo "no final_fp16.pt for $name"
        fi
    done
fi
for name in "$RUN_A" $RUN_B; do
    out=outputs/nn/runs/${PREFIX}${name}
    echo "== ${PREFIX}${name}"; tail -n 3 "$out/train.log" || true; ls "$out" || true
done
echo "done $(date -Is)"
