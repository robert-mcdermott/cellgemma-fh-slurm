#!/usr/bin/env bash
# The smallest CellGemma batch job: one perturbation, three samples, written to JSON.
# Copy it and change the perturbation lines for your own single predictions.
#
#   sbatch slurm/predict_one.sbatch
#   # result: results/panobinostat-<jobid>.json, log: cellgemma-predict-<jobid>.out
#
# Run from the repository root after slurm/setup.sh. At Fred Hutch only the chorus
# partition has GPUs that can run CellGemma (L40S).
#
#SBATCH --job-name=cellgemma-predict
#SBATCH --partition=chorus
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
source "${CELLGEMMA_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cellgemma_activate
mkdir -p "$VLLM_CACHE_ROOT" "$HF_HOME" results

OUT="results/panobinostat-${SLURM_JOB_ID:-local}.json"
cellgemma_cli predict --backend "${BACKEND:-vllm}" --hf-model "$CELLGEMMA_MODEL_DIR" \
  --decoder tahoe --cell-index 0 \
  --drug Panobinostat --smiles 'Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1' --concentration 0.5 \
  --replicates 3 --max-new-tokens 1024 --seed 42 --top 25 --out "$OUT"
echo "Wrote $OUT"
