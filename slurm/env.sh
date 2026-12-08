# Settings shared by every script in slurm/. Load it in your shell with:
#   source slurm/env.sh && cellgemma_activate
# Do not run it as a program.
#
# EDIT THE TWO PATHS BELOW ONCE (see docs/setup.md), or export CELLGEMMA_MODEL_DIR and
# CELLGEMMA_VENV in your ~/.bashrc before sourcing this file. Use your lab's Fast storage
# (for example /fh/fast/lastname_f/...): every chorus GPU node can read it, and one copy can
# serve the whole lab. Your home folder is too small for the ~31 GB they need.

# Model download (16 GB), made once by slurm/setup.sh and read by every job.
export CELLGEMMA_MODEL_DIR="${CELLGEMMA_MODEL_DIR:-/fh/fast/CHANGE_ME/cellgemma/models/cellgemma-e4b}"

# Python environment with vLLM, Transformers and cellgemma_kit (15 GB), made once by slurm/setup.sh.
export CELLGEMMA_VENV="${CELLGEMMA_VENV:-/fh/fast/CHANGE_ME/cellgemma/envs/cellgemma}"

# Engine for `cellgemma predict` and the notebooks on a GPU node: vLLM's in-process engine.
export CELLGEMMA_BACKEND="${CELLGEMMA_BACKEND:-vllm}"

# Optional: run vLLM from an Apptainer image instead of the venv (made with build_apptainer.sh).
# Leave empty to use the venv.
export CELLGEMMA_SIF="${CELLGEMMA_SIF:-}"

# Extra comma-separated folders to bind into the Apptainer image. Job scripts add their own
# run folder and control profile automatically.
export CELLGEMMA_EXTRA_BINDS="${CELLGEMMA_EXTRA_BINDS:-}"

# Where vLLM caches compiled kernels. Use fast node-local or scratch storage.
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${TMPDIR:-/tmp}/vllm-cache-$USER}"

# Never touch the Hub from compute nodes; everything comes from CELLGEMMA_MODEL_DIR.
export HF_HUB_OFFLINE=1
export HF_HOME="${HF_HOME:-${TMPDIR:-/tmp}/hf-home-$USER}"
# vLLM otherwise reports anonymous usage statistics over the internet.
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# Use vLLM's built-in sampler: FlashInfer's would compile CUDA code with nvcc on the node.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

# Repository checkout (for the chat template and scripts).
export CELLGEMMA_REPO="${CELLGEMMA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

cellgemma_activate() {
  if [[ -n "$CELLGEMMA_SIF" ]]; then
    return 0
  fi
  if [[ ! -f "$CELLGEMMA_VENV/bin/activate" ]]; then
    echo "No Python environment at $CELLGEMMA_VENV. Run slurm/setup.sh first." >&2
    return 1
  fi
  # shellcheck disable=SC1091
  source "$CELLGEMMA_VENV/bin/activate"
  # Load cellgemma_kit from this checkout, so it matches these scripts even when the
  # environment is shared by a lab and was installed from another member's checkout.
  export PYTHONPATH="$CELLGEMMA_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
}

# Run a command either in the venv or inside the Apptainer image (with GPU access).
# With --cleanenv the container starts with a clean environment, so the variables the
# scripts need are forwarded explicitly through APPTAINERENV_* (never on the command line).
cellgemma_exec() {
  if [[ -n "$CELLGEMMA_SIF" ]]; then
    local v
    for v in HF_HUB_OFFLINE HF_HOME VLLM_CACHE_ROOT VLLM_API_KEY VLLM_HOST VLLM_PORT \
             CELLGEMMA_MODEL_DIR VLLM_GPU_MEMORY_UTILIZATION VLLM_MAX_NUM_SEQS VLLM_EXTRA_ARGS \
             VLLM_USE_FLASHINFER_SAMPLER VLLM_NO_USAGE_STATS DO_NOT_TRACK; do
      if [[ -n "${!v:-}" ]]; then export "APPTAINERENV_${v}=${!v}"; fi
    done
    export APPTAINERENV_PYTHONPATH="$CELLGEMMA_REPO/src"
    apptainer exec --nv --cleanenv --writable-tmpfs \
      --bind "$CELLGEMMA_MODEL_DIR,$CELLGEMMA_REPO,$VLLM_CACHE_ROOT,$HF_HOME${CELLGEMMA_EXTRA_BINDS:+,$CELLGEMMA_EXTRA_BINDS}" \
      "$CELLGEMMA_SIF" "$@"
  else
    "$@"
  fi
}

# The cellgemma command line, from the venv or the Apptainer image.
cellgemma_cli() {
  cellgemma_exec python -m cellgemma_kit.cli "$@"
}
