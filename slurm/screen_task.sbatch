#!/usr/bin/env bash
# One shard of a batch screen with vLLM's in-process engine: no server, one GPU per array task.
#
# Usually submitted by slurm/submit_screen.sh, which validates the CSV, shards it, saves
# the settings in <run-dir>/run.env and submits this array plus a merge job. Direct use, with
# settings from the environment when the run folder has no run.env:
#
#   cellgemma shard examples/screens/drug_screen_example.csv --shards 4 --out screens/run1/shards
#   READOUT=CD274 sbatch --array=0-3 slurm/screen_task.sbatch screens/run1
#
# Each task is resumable: resubmitting the same array index skips finished perturbations.
# Edit the #SBATCH lines for your cluster. At Fred Hutch only the chorus partition has GPUs
# that can run CellGemma (L40S); chorus allows at most 8 CPUs per job.
#
#SBATCH --job-name=cellgemma-screen
#SBATCH --partition=chorus
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
RUN_DIR="${1:?usage: sbatch --array=0-N screen_task.sbatch <run-dir>}"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
source "${CELLGEMMA_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
# Settings saved by submit_screen.sh win over the environment, so resubmitted tasks match.
if [[ -f "$RUN_DIR/run.env" ]]; then source "$RUN_DIR/run.env"; fi
cellgemma_activate
mkdir -p "$VLLM_CACHE_ROOT" "$HF_HOME"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
SHARD=$(printf "%s/shards/shard_%03d.csv" "$RUN_DIR" "$TASK")
OUT=$(printf "%s/out_%03d" "$RUN_DIR" "$TASK")

BACKEND="${BACKEND:-vllm}"                 # vllm (batch engine), transformers (slow reference) or mock (pipeline test)
DECODER="${DECODER:-}"                     # defaults to the profile decoder or tahoe
CELL_INDEX="${CELL_INDEX:-0}"              # bundled control cell, or set CONTROL_JSON
CONTROL_JSON="${CONTROL_JSON:-}"           # profile from `cellgemma preprocess` (overrides CELL_INDEX)
REPLICATES="${REPLICATES:-10}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"   # 8192 = full length (Google's evaluation setting), ~8x slower
READOUT="${READOUT:-}"                     # e.g. "GPNMB"
CHUNK_SIZE="${CHUNK_SIZE:-256}"            # perturbations per checkpoint
NO_VECTORS="${NO_VECTORS:-}"               # 1 = skip the full LFC vectors
SEED="${SEED:-$(( ${BASE_SEED:-1000} + TASK ))}"

ARGS=(screen --backend "$BACKEND" --hf-model "$CELLGEMMA_MODEL_DIR"
      --perturbations "$SHARD" --out "$OUT" --replicates "$REPLICATES"
      --max-new-tokens "$MAX_NEW_TOKENS" --seed "$SEED" --chunk-size "$CHUNK_SIZE")
if [[ -n "$DECODER" ]]; then ARGS+=(--decoder "$DECODER"); fi
if [[ -n "$CONTROL_JSON" ]]; then ARGS+=(--control-json "$CONTROL_JSON"); else ARGS+=(--cell-index "$CELL_INDEX"); fi
if [[ -n "$NO_VECTORS" ]]; then ARGS+=(--no-vectors); fi
if [[ -n "$READOUT" ]]; then read -ra GENES <<< "$READOUT"; ARGS+=(--readout "${GENES[@]}"); fi

# Apptainer sees only bound folders: add this run folder and the control profile's folder.
BINDS="$RUN_DIR"
if [[ -n "$CONTROL_JSON" ]]; then BINDS="$BINDS,$(cd "$(dirname "$CONTROL_JSON")" && pwd)"; fi
export CELLGEMMA_EXTRA_BINDS="$BINDS${CELLGEMMA_EXTRA_BINDS:+,$CELLGEMMA_EXTRA_BINDS}"

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | paste -sd, - || true)
echo "Task $TASK: $SHARD -> $OUT on $(hostname) (${GPU:-no GPU visible}), backend $BACKEND, seed $SEED"
cellgemma_cli "${ARGS[@]}"
