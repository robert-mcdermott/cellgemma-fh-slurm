#!/usr/bin/env bash
# JupyterLab on a GPU node, for interactive work with the Transformers or vLLM backends.
#
#   sbatch slurm/jupyter.sbatch
#   See docs/interactive.md for the SSH tunnel and token.
#
#SBATCH --job-name=cellgemma-jupyter
#SBATCH --partition=chorus
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
source "${CELLGEMMA_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cellgemma_activate
mkdir -p "$VLLM_CACHE_ROOT" "$HF_HOME"

PORT=$(( 20000 + RANDOM % 20000 ))
TOKEN=$(openssl rand -hex 24)
NODE=$(hostname -f)
umask 077
INFO="$HOME/cellgemma-jupyter-${SLURM_JOB_ID}.info"
TEMP=$(mktemp "${INFO}.XXXXXX")
cat > "$TEMP" <<EOF
# JupyterLab for SLURM job $SLURM_JOB_ID
export CELLGEMMA_NODE=$NODE
export CELLGEMMA_PORT=$PORT
export JUPYTER_TOKEN=$TOKEN
EOF
mv "$TEMP" "$INFO"
echo "Connection details in $INFO"
cd "$CELLGEMMA_REPO"
export JUPYTER_TOKEN="$TOKEN"
LOG=$(mktemp "$HOME/cellgemma-jupyter-${SLURM_JOB_ID}.XXXXXX")
echo "Private Jupyter log: $LOG"
exec jupyter lab --no-browser --ip=127.0.0.1 --port="$PORT" --ServerApp.port_retries=0 >"$LOG" 2>&1
