#!/usr/bin/env bash
# Run a personal or lab CellGemma API server on one GPU node for the length of the job.
#
#   sbatch slurm/vllm_server.sbatch
#   See docs/interactive.md for SSH access through the login node.
#
#SBATCH --job-name=cellgemma-vllm
#SBATCH --partition=chorus
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
source "${CELLGEMMA_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cellgemma_activate
mkdir -p "$VLLM_CACHE_ROOT" "$HF_HOME"

PORT=$(( 20000 + RANDOM % 20000 ))
export VLLM_API_KEY="${VLLM_API_KEY:-$(openssl rand -hex 24)}"
INFO="$HOME/cellgemma-server-${SLURM_JOB_ID}.info"
umask 077   # the info file holds the key: readable only by you
TEMP=$(mktemp "${INFO}.XXXXXX")
cat > "$TEMP" <<EOF
# CellGemma vLLM server, SLURM job $SLURM_JOB_ID (ends at the job time limit)
export CELLGEMMA_NODE=$(hostname -f)
export CELLGEMMA_PORT=$PORT
export CELLGEMMA_BASE_URL=http://127.0.0.1:$PORT/v1
export CELLGEMMA_MODEL=cellgemma-e4b
EOF
printf 'export CELLGEMMA_API_KEY=%q\n' "$VLLM_API_KEY" >> "$TEMP"
mv "$TEMP" "$INFO"
echo "Server info written to $INFO (source it in your shell or notebook)."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# SSH must terminate on the allocated compute node.
VLLM_HOST=127.0.0.1 VLLM_PORT=$PORT CELLGEMMA_MODEL_DIR="$CELLGEMMA_MODEL_DIR" \
  cellgemma_exec bash "$CELLGEMMA_REPO/vllm/serve_cellgemma.sh"
