#!/usr/bin/env bash
# Build a control-cell profile from your own .h5ad of raw counts on a CPU node, for
# submit_screen.sh --control-json. Settings come from environment variables:
#
#   H5AD=my_experiment.h5ad DECODER=tahoe CONTROL_KEY=treatment CONTROL_VALUE=DMSO \
#     LAYER=counts OUT=controls/my_control.json sbatch slurm/preprocess_control.sbatch
#
# It needs the Python environment from slurm/setup.sh: the vLLM Apptainer image lacks anndata.
# Large files need memory. At Fred Hutch memory is not scheduled, so request about one CPU
# per 4 GB you expect to use (for example --cpus-per-task=8 for ~32 GB).
#
#SBATCH --job-name=cellgemma-preprocess
#SBATCH --partition=campus-new
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
source "${CELLGEMMA_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
CELLGEMMA_SIF=""   # always use the venv here
cellgemma_activate
: "${H5AD:?set H5AD}" "${DECODER:?set DECODER}" "${CONTROL_KEY:?set CONTROL_KEY}" "${CONTROL_VALUE:?set CONTROL_VALUE}"
OUT="${OUT:-control.json}"
mkdir -p "$(dirname "$OUT")"
ARGS=(preprocess --h5ad "$H5AD" --decoder "$DECODER" --control-key "$CONTROL_KEY" --control-value "$CONTROL_VALUE" --out "$OUT")
if [[ -n "${LAYER:-}" ]]; then ARGS+=(--layer "$LAYER"); fi
if [[ -n "${GENE_SYMBOL_COLUMN:-}" ]]; then ARGS+=(--gene-symbol-column "$GENE_SYMBOL_COLUMN"); fi
cellgemma "${ARGS[@]}"
