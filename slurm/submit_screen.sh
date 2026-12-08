#!/usr/bin/env bash
# Submit a CellGemma screen to SLURM in one step: check the CSV, split it into shards, submit
# an array job (one GPU per task) and a merge job that runs when the array finishes.
# Run it on maestro (or another login node); it needs the environment from slurm/setup.sh but no GPU.
#
#   slurm/submit_screen.sh --csv screen.csv --out /path/to/runs/screen1 \
#       --shards 8 --decoder tahoe --replicates 10 --readout "CD274 B2M"
#   slurm/submit_screen.sh --resume /path/to/runs/screen1
#
# --resume resubmits only unfinished tasks (time limit, node failure) and a new merge job.
# See docs/screens.md and docs/examples.md.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CELLGEMMA_REPO="$REPO"

usage() {
  cat <<'EOF'
Usage:
  submit_screen.sh --csv FILE --out RUN_DIR [options]   start a new screen
  submit_screen.sh --resume RUN_DIR                       resubmit unfinished tasks and the merge

Options for a new screen (the same settings are reused by every task and by --resume):
  --shards N             array tasks, one GPU each (default 4; at most the number of CSV rows)
  --decoder NAME         decoder (default: from --control-json, otherwise tahoe)
  --cell-index I         bundled control cell (default 0)
  --control-json FILE    control profile from `cellgemma preprocess`
  --replicates R         samples per perturbation (default 10)
  --max-new-tokens T     tokens per sample (default 1024; 8192 is full length, about 8x slower)
  --readout "G1 G2"      genes to score and rank across the screen
  --seed S               base seed; task i uses S + i (default 1000)
  --no-vectors           skip the full log-fold-change vectors (much smaller output)
  --chunk-size N         perturbations per checkpoint (default 256)
  --time HH:MM:SS        time limit per task (default: the #SBATCH line in screen_task.sbatch)
  --backend NAME         vllm (default), transformers (slow reference) or mock (pipeline test, no model)
  --allow-decoder-mismatch   accept CSV rows whose type differs from the decoder's
  --dry-run              check and prepare the run folder, print the sbatch commands, submit nothing

Extra sbatch options for both jobs, such as an account or e-mail when the merge finishes:
  SBATCH_ARGS="--account=mylab --mail-type=END,FAIL" submit_screen.sh ...
EOF
}

die() { echo "submit_screen.sh: $*" >&2; exit 1; }
need() { if [[ $# -lt 2 || -z "$2" ]]; then die "$1 needs a value"; fi; }
abspath() { echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; }
is_int() { [[ "$1" =~ ^[0-9]+$ ]]; }

CSV="" OUT="" RESUME="" SHARDS=4 DECODER="" CELL_INDEX=0 CONTROL_JSON="" REPLICATES=10
MAX_NEW_TOKENS=1024 READOUT="" BASE_SEED=1000 NO_VECTORS="" CHUNK_SIZE=256 TIME="" BACKEND=vllm
ALLOW_MISMATCH="" DRY_RUN=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --csv) need "$@"; CSV="$2"; shift 2 ;;
    --out) need "$@"; OUT="$2"; shift 2 ;;
    --resume) need "$@"; RESUME="$2"; shift 2 ;;
    --shards) need "$@"; SHARDS="$2"; shift 2 ;;
    --decoder) need "$@"; DECODER="$2"; shift 2 ;;
    --cell-index) need "$@"; CELL_INDEX="$2"; shift 2 ;;
    --control-json) need "$@"; CONTROL_JSON="$2"; shift 2 ;;
    --replicates) need "$@"; REPLICATES="$2"; shift 2 ;;
    --max-new-tokens) need "$@"; MAX_NEW_TOKENS="$2"; shift 2 ;;
    --readout) need "$@"; READOUT="$2"; shift 2 ;;
    --seed) need "$@"; BASE_SEED="$2"; shift 2 ;;
    --chunk-size) need "$@"; CHUNK_SIZE="$2"; shift 2 ;;
    --time) need "$@"; TIME="$2"; shift 2 ;;
    --backend) need "$@"; BACKEND="$2"; shift 2 ;;
    --no-vectors) NO_VECTORS=1; shift ;;
    --allow-decoder-mismatch) ALLOW_MISMATCH=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option $1 (see --help)" ;;
  esac
done

source "$REPO/slurm/env.sh"
cellgemma_activate

EXTRA=()
if [[ -n "${SBATCH_ARGS:-}" ]]; then read -ra EXTRA <<< "$SBATCH_ARGS"; fi

sbatch_id() {
  local id
  id=$(sbatch --parsable "$@") || die "sbatch failed"
  echo "${id%%;*}"
}

submit_merge() {  # [dependency]
  local dep=()
  if [[ -n "${1:-}" ]]; then dep=(--dependency="afterany:$1"); fi
  local cmd=(--output="$OUT/logs/merge-%j.out" ${dep[@]+"${dep[@]}"} ${EXTRA[@]+"${EXTRA[@]}"}
             --export="ALL,CELLGEMMA_REPO=$REPO" "$REPO/slurm/merge_screen.sbatch" "$OUT")
  if [[ -n "$DRY_RUN" ]]; then echo "sbatch --parsable ${cmd[*]}" >&2; echo "DRYRUN"; return; fi
  sbatch_id "${cmd[@]}"
}

submit_array() {  # array spec, e.g. 0-7 or 1,4
  local time_args=()
  if [[ -n "$TIME" ]]; then time_args=(--time="$TIME"); fi
  local cmd=(--array="$1" --output="$OUT/logs/screen-%A_%a.out" ${time_args[@]+"${time_args[@]}"}
             ${EXTRA[@]+"${EXTRA[@]}"} --export="ALL,CELLGEMMA_REPO=$REPO"
             "$REPO/slurm/screen_task.sbatch" "$OUT")
  if [[ -n "$DRY_RUN" ]]; then echo "sbatch --parsable ${cmd[*]}" >&2; echo "DRYRUN"; return; fi
  sbatch_id "${cmd[@]}"
}

report() {  # array id (or empty), tasks, merge id
  if [[ -n "$DRY_RUN" ]]; then
    echo "Dry run: nothing submitted. The run folder is ready; submit it later with: $0 --resume $OUT"
    return
  fi
  echo "$(date '+%Y-%m-%d %H:%M:%S') array=${1:-none} tasks=${2:-none} merge=$3" >> "$OUT/jobs.log"
  echo
  echo "Submitted $OUT"
  if [[ -n "$1" ]]; then echo "  array job $1 (tasks $2), merge job $3 (runs when the array finishes)"; else echo "  merge job $3"; fi
  echo "Monitor:   squeue -u $USER"
  echo "Progress:  source $REPO/slurm/env.sh && cellgemma_activate && cellgemma screen-status $OUT"
  echo "Logs:      $OUT/logs/"
  echo "Results:   $OUT/merged/summary.csv after the merge job finishes"
  echo "If tasks fail or reach the time limit: $0 --resume $OUT"
}

# ------------------------------------------------------------------ resume
if [[ -n "$RESUME" ]]; then
  [[ -z "$CSV$OUT" ]] || die "--resume takes only the run folder"
  [[ -d "$RESUME" ]] || die "no such run folder: $RESUME"
  OUT="$(cd "$RESUME" && pwd)"
  [[ -f "$OUT/run.env" && -d "$OUT/shards" ]] || die "$OUT was not prepared by submit_screen.sh (no run.env or shards)"
  mkdir -p "$OUT/logs"
  # Two jobs writing the same shard corrupt it: refuse while any job of this run is active.
  if [[ -f "$OUT/jobs.log" ]] && command -v squeue >/dev/null; then
    recorded=$(grep -oE '(array|merge)=[0-9]+' "$OUT/jobs.log" | cut -d= -f2 | sort -u || true)
    active=$(squeue -h -u "$USER" -o %F 2>/dev/null | sort -u || true)
    busy=$(comm -12 <(echo "$recorded") <(echo "$active") | paste -sd, -)
    [[ -z "$busy" ]] || die "jobs $busy of this run are still queued or running. Wait for them or scancel them, then retry."
  fi
  missing=$(cellgemma_cli screen-status "$OUT" --incomplete)
  if [[ -z "$missing" ]]; then
    if [[ -f "$OUT/merged/summary.csv" ]]; then
      echo "All tasks are done and merged: $OUT/merged/summary.csv"
      exit 0
    fi
    echo "All tasks are done; submitting the merge job."
    merge=$(submit_merge)
    report "" "" "$merge"
    exit 0
  fi
  echo "Resubmitting unfinished task(s) $missing."
  array=$(submit_array "$missing")
  merge=$(submit_merge "$array")
  report "$array" "$missing" "$merge"
  exit 0
fi

# -------------------------------------------------------------- new screen
[[ -n "$CSV" && -n "$OUT" ]] || { usage >&2; die "give --csv and --out, or --resume RUN_DIR"; }
[[ -f "$CSV" ]] || die "no such CSV: $CSV"
case "$BACKEND" in vllm|transformers|mock) ;; *) die "--backend must be vllm, transformers or mock" ;; esac
for v in SHARDS CELL_INDEX REPLICATES MAX_NEW_TOKENS BASE_SEED CHUNK_SIZE; do
  is_int "${!v}" || die "$v must be a whole number (got ${!v})"
done
if [[ -e "$OUT" && -n "$(ls -A "$OUT" 2>/dev/null)" ]]; then
  die "$OUT already exists and is not empty. Choose a new --out, or use --resume $OUT"
fi
CSV="$(abspath "$CSV")"
if [[ -n "$CONTROL_JSON" ]]; then
  [[ -f "$CONTROL_JSON" ]] || die "no such control profile: $CONTROL_JSON"
  CONTROL_JSON="$(abspath "$CONTROL_JSON")"
fi

CHECK=(screen --check --perturbations "$CSV" --replicates "$REPLICATES" --max-new-tokens "$MAX_NEW_TOKENS"
       --chunk-size "$CHUNK_SIZE")
if [[ -n "$DECODER" ]]; then CHECK+=(--decoder "$DECODER"); fi
if [[ -n "$CONTROL_JSON" ]]; then CHECK+=(--control-json "$CONTROL_JSON"); else CHECK+=(--cell-index "$CELL_INDEX"); fi
if [[ -n "$ALLOW_MISMATCH" ]]; then CHECK+=(--allow-decoder-mismatch); fi
if [[ -n "$READOUT" ]]; then read -ra GENES <<< "$READOUT"; CHECK+=(--readout "${GENES[@]}"); fi
cellgemma_cli "${CHECK[@]}"

mkdir -p "$OUT/logs"
OUT="$(cd "$OUT" && pwd)"
cp "$CSV" "$OUT/input.csv"
cellgemma_cli shard "$OUT/input.csv" --shards "$SHARDS" --out "$OUT/shards" >/dev/null
{
  echo "# Screen settings written by submit_screen.sh on $(date '+%Y-%m-%d %H:%M:%S') from $CSV."
  echo "# Every task, resubmission and the merge job read these values."
  for v in BACKEND DECODER CELL_INDEX CONTROL_JSON REPLICATES MAX_NEW_TOKENS READOUT BASE_SEED CHUNK_SIZE NO_VECTORS; do
    printf '%s=%q\n' "$v" "${!v}"
  done
  echo "SEED=''  # task i uses BASE_SEED + i"
} > "$OUT/run.env"
echo "Prepared $OUT with $SHARDS shard(s)."

array=$(submit_array "0-$((SHARDS - 1))")
merge=$(submit_merge "$array")
report "$array" "0-$((SHARDS - 1))" "$merge"
