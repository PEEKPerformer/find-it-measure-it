#!/bin/bash
# CPU job: install xgrammar into $PARSER_ROOT/pylib (pip --target; the shared venv is not modified),
# then compile the QuerySpec grammar and check that every gold target passes it (no weights loaded).
#
#   sbatch hpc/parser_setup.sbatch            (from $PARSER_ROOT/code on a login node)
#
#SBATCH --job-name=parser_setup
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/mic_hackathon/parser/logs/%x_%j.out

set -euo pipefail
T0=$SECONDS
CODE=${CODE:-/scratch/YOUR_ACCOUNT/$USER/mic_hackathon/parser/code}
# shellcheck disable=SC1091
source "$CODE/hpc/parser_env.sh"
echo "[setup] id=$SLURM_JOB_ID host=$(hostname) start=$(date -Is)"

mkdir -p "$PARSER_ROOT/pylib"
if [ ! -d "$PARSER_ROOT/pylib/xgrammar" ]; then
    python -m pip install --no-cache-dir --no-deps --target "$PARSER_ROOT/pylib" "xgrammar${XGR_SPEC:-}"
fi
# Install each declared requirement that is missing, one by one and --no-deps, so torch / transformers /
# triton from the shared env are never replaced (pip --target would otherwise pull a second torch).
# Repeated so that requirements of newly installed packages are resolved too.
for PASS in 1 2 3; do
    MISSING=$(python "$CODE/scripts/parser_llm/missing_reqs.py" "$PARSER_ROOT/pylib")
    echo "[setup] pass $PASS missing requirements: ${MISSING:-none}"
    [ -z "$MISSING" ] && break
    for P in $MISSING; do
        python -m pip install --no-cache-dir --no-deps --target "$PARSER_ROOT/pylib" "$P"
    done
done
python - <<'PYEOF'
import importlib.metadata as md, inspect, xgrammar as xgr
print("[setup] compile_json_schema", inspect.signature(xgr.GrammarCompiler.compile_json_schema))
print("[setup] xgrammar requires", md.requires("xgrammar"))
for p in ("xgrammar", "apache-tvm-ffi", "tiktoken", "ninja"):
    try: print("[setup]", p, md.version(p))
    except Exception as e: print("[setup]", p, "n/a", e)
PYEOF
python "$CODE/scripts/parser_llm/setup_check.py" --data-dir "$PARSER_ROOT/data" --out "$PARSER_ROOT/runs/setup_check.json"
du -sh "$PARSER_ROOT/pylib" "$PARSER_ROOT" | sed "s#$MH_ROOT#\$MH_ROOT#"
echo "[setup] done wall=$((SECONDS-T0))s"
