#!/usr/bin/env bash
# Merge the shards of a finished screen into <run-dir>/merged (CPU only, no GPU).
# submit_screen.sh submits this to run after the array job, whether or not every task
# succeeded. It merges only when every task is complete; otherwise it lists the
# unfinished tasks and exits with an error.
#
#   sbatch slurm/merge_screen.sbatch <run-dir>
#
# Edit the partition for your cluster. At Fred Hutch, chorus only accepts GPU jobs, so
# the merge runs in campus-new.
#
#SBATCH --job-name=cellgemma-merge
#SBATCH --partition=campus-new
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
RUN_DIR="${1:?usage: sbatch merge_screen.sbatch <run-dir>}"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
source "${CELLGEMMA_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
if [[ -f "$RUN_DIR/run.env" ]]; then source "$RUN_DIR/run.env"; fi
cellgemma_activate
export CELLGEMMA_EXTRA_BINDS="$RUN_DIR${CELLGEMMA_EXTRA_BINDS:+,$CELLGEMMA_EXTRA_BINDS}"

if [[ -f "$RUN_DIR/merged/summary.csv" ]]; then
  echo "Already merged: $RUN_DIR/merged/summary.csv"
  exit 0
fi
if ! cellgemma_cli screen-status "$RUN_DIR" --require-complete; then
  echo "Not merging: some tasks are unfinished (see above)." >&2
  exit 1
fi

# Name every expected shard explicitly so a missing task cannot vanish from the merge.
N=$(find "$RUN_DIR/shards" -maxdepth 1 -name 'shard_*.csv' | wc -l | tr -d ' ')
DIRS=()
for ((i = 0; i < N; i++)); do DIRS+=("$(printf '%s/out_%03d' "$RUN_DIR" "$i")"); done
GENES=()
if [[ -n "${READOUT:-}" ]]; then read -ra GENES <<< "$READOUT"; fi

rm -rf "$RUN_DIR/merged.partial"
cellgemma_cli merge-screens --out "$RUN_DIR/merged.partial" --readout ${GENES[@]+"${GENES[@]}"} -- "${DIRS[@]}"
mv "$RUN_DIR/merged.partial" "$RUN_DIR/merged"
echo "Merged $N task(s): $RUN_DIR/merged/summary.csv"
