#!/usr/bin/env bash
# One-time setup, as a regular user (no root, no administrator help). Run it on a login node,
# or in a short CPU job if downloads are not allowed there. Needs internet access but no GPU.
#   1. A Python 3.12 environment at $CELLGEMMA_VENV with vLLM, Transformers and cellgemma_kit,
#      installed from the pinned versions in requirements/linux-cuda13-py312.txt.
#   2. The pinned model download at $CELLGEMMA_MODEL_DIR (15.6 GB).
# Everything goes in the folders set in env.sh, except uv itself (~40 MB in ~/.local/bin).
# Files you create are made readable, so lab members can share the environment and model.
#
#   bash slurm/setup.sh          # lists the steps and asks first
#   bash slurm/setup.sh --yes
#
# Then, on a GPU node: cellgemma_activate && python scripts/linux_gpu.py verify (docs/check-gpu.md).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

for v in CELLGEMMA_VENV CELLGEMMA_MODEL_DIR; do
  if [[ "${!v}" == *CHANGE_ME* ]]; then
    echo "Set $v to a folder you can write, such as your lab's /fh/fast folder: edit slurm/env.sh or export it first (docs/setup.md)." >&2
    exit 1
  fi
done

# Keep the large pieces next to the environment instead of in your home folder: uv's Python
# (the environment links to it, so it must be readable wherever the environment is used)
# and uv's download cache (about 10 GB).
SHARED="$(dirname "$CELLGEMMA_VENV")"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$SHARED/python}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$SHARED/uv-cache-$USER}"

if ! command -v uv >/dev/null && [[ ! -x "$HOME/.local/bin/uv" ]]; then
  echo "Installing uv (Python package manager) to ~/.local/bin ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

"$CELLGEMMA_REPO/scripts/linux_gpu.py" setup --venv "$CELLGEMMA_VENV" --model-dir "$CELLGEMMA_MODEL_DIR" "$@"

# Let others who can reach these folders (your lab) read them. Only your own files change.
for d in "$CELLGEMMA_MODEL_DIR" "$CELLGEMMA_VENV" "$UV_PYTHON_INSTALL_DIR"; do
  if [[ -d "$d" ]]; then find "$d" -user "$(id -u)" \( -type f -o -type d \) -exec chmod a+rX {} +; fi
done
echo "Next, on a GPU node: source slurm/env.sh && cellgemma_activate && python scripts/linux_gpu.py verify"
