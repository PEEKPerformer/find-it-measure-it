# Sourced by every parser_* job (never run on a login node).
# Reuses the VLM pipeline's venv and Hugging Face cache READ-ONLY; everything this
# experiment writes (extra packages, caches, data, runs, logs) stays in $PARSER_ROOT.

export MH_ROOT=/scratch/YOUR_ACCOUNT/$USER/mic_hackathon
export PARSER_ROOT=$MH_ROOT/parser

export HF_HOME=$MH_ROOT/hf_home              # shared, read-only (weights already downloaded)
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export HF_MODULES_CACHE=$PARSER_ROOT/cache/hf_modules
export PIP_CACHE_DIR=$PARSER_ROOT/cache/pip
export XDG_CACHE_HOME=$PARSER_ROOT/cache/xdg
export TRITON_CACHE_DIR=$PARSER_ROOT/cache/triton
export TRITON_HOME=$PARSER_ROOT/cache/triton_home
export TORCH_HOME=$PARSER_ROOT/cache/torch
export CUDA_CACHE_PATH=$PARSER_ROOT/cache/nv
export MPLCONFIGDIR=$PARSER_ROOT/cache/mpl
export TMPDIR=$PARSER_ROOT/cache/tmp
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=NO                    # see docs/findings/vlm_pipeline.md, pitfall 3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$HF_MODULES_CACHE" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TRITON_HOME" \
         "$TORCH_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$TMPDIR" "$PARSER_ROOT/logs" "$PARSER_ROOT/runs"

module purge >/dev/null 2>&1 || true
module load python/3.12.14   # also loads gcc/15.3.0 (do not load another gcc)

# shellcheck disable=SC1091
source "$MH_ROOT/env/bin/activate"
# packages missing from the shared env (xgrammar) are installed with pip --target here
export PYTHONPATH=$PARSER_ROOT/pylib${PYTHONPATH:+:$PYTHONPATH}
