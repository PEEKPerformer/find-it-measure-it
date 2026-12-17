# Sourced by every VLM job script (never run on a login node).
# Keeps every cache, env and artifact inside one scratch directory so nothing
# lands in the (nearly full) home directory.

export VLM_ROOT=${VLM_ROOT:-/scratch/YOUR_ACCOUNT/$USER/mic_hackathon}

export HF_HOME=$VLM_ROOT/hf_home
export HF_HUB_DISABLE_TELEMETRY=1
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PIP_CACHE_DIR=$VLM_ROOT/cache/pip
export UV_CACHE_DIR=$VLM_ROOT/cache/uv
export XDG_CACHE_HOME=$VLM_ROOT/cache/xdg
export TRITON_CACHE_DIR=$VLM_ROOT/cache/triton
export TRITON_HOME=$VLM_ROOT/cache/triton_home
export TORCH_HOME=$VLM_ROOT/cache/torch
export CUDA_CACHE_PATH=$VLM_ROOT/cache/nv
export MPLCONFIGDIR=$VLM_ROOT/cache/mpl
export TMPDIR=$VLM_ROOT/cache/tmp
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
# transformers 5.27 enables Hugging Face hub kernels by default and downloads
# them at model.train(); jobs run with HF_HUB_OFFLINE=1, so switch them off.
export USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" \
         "$TRITON_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$TMPDIR" "$VLM_ROOT/logs"

module purge >/dev/null 2>&1 || true
module load python/3.12.14   # also loads its dependency gcc/15.3.0 (do not load another gcc)

if [ -f "$VLM_ROOT/env/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$VLM_ROOT/env/bin/activate"
fi

export LLAMA_CPP_SRC=$VLM_ROOT/tools/llama.cpp
export LLAMA_CPP_BIN=$VLM_ROOT/tools/llama.cpp/build/bin
