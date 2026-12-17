#!/bin/bash
# Build the synthetic validation sets of simulator v2 once, before the training jobs start (the
# pair jobs depend on this job, so no two processes write the same set at once). Synthetic only.
#SBATCH --job-name=v2valsets
#SBATCH --partition=general
#SBATCH --exclude=cn[473-479]
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=hpc/logs/%x_%j.out
set -euo pipefail
ROOT=/scratch/YOUR_ACCOUNT/$USER/mic_hackathon
export MPLCONFIGDIR=$ROOT/cache/mpl TMPDIR=$ROOT/cache/tmp PYTHONNOUSERSITE=1
module purge >/dev/null 2>&1 || true
module load python/3.12.14
source "$ROOT/env/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH=$PWD/src:$ROOT/recon/deps
python - <<'PY'
import json
from fimi import sim
from fimi.nn import data as D
for rc in ["configs/recon_v2_ctrl.json", "configs/recon_v2_nuis.json", "configs/recon_full_storrs.json"]:
    c = json.load(open(rc)); v = c["val"]
    s = D.ensure_set(v["path"], v["n"], v["size"], v["seed"], sim.load_config(c["sim_config"]))
    print(rc, v["path"], c["sim_config"], s["x"].shape)
PY
