# Batch screens

A screen is a CSV of perturbations run against one control cell. `slurm/submit_screen.sh` runs
the whole batch workflow with one command on maestro:

1. **Checks** the CSV, decoder, control cell and readout genes without a GPU, so mistakes fail
   in seconds instead of after hours in the queue. It refuses rows whose type does not match the
   decoder, for example knockdowns with the default `tahoe` drug decoder.
2. **Prepares** a run folder: a copy of the CSV, the shards, and `run.env` with every setting.
3. **Submits an array job**: one task per shard, each on one L40S, running vLLM in the job.
4. **Submits a merge job** on a CPU node that waits for the whole array. It merges only when
   every shard is complete, then writes the ranked `merged/summary.csv`.

Every command on this page runs on maestro with the environment loaded:

```bash
cd ~/cellgemma-fh-slurm
module purge
source slurm/env.sh && cellgemma_activate
RUNS=/fh/fast/lastname_f/cellgemma/runs/$USER      # your run folders
```

## 1. Write the screen CSV

One row per perturbation. The header names the columns; order does not matter, and extra
columns (such as notes or a mechanism of action) are ignored.

| Column | Used for |
|---|---|
| `id` | unique name for the row. Optional, but needed when the same drug appears at several doses |
| `type` | `drug`, `knockdown`, `activation`, `cytokine`, `clinical` or `raw` |
| `name`, `smiles`, `concentration`, `unit` | drugs; `unit` defaults to `uM`. Combinations: separate values with `;` |
| `genes` | gene symbols for genetic perturbations and cytokines. Combinations: `MYC+MAX` |
| `text` | `raw` only: pre-formatted perturbation text |

Drugs (`examples/screens/drug_screen_example.csv` has 14):

```csv
id,type,name,smiles,concentration,unit
panobinostat_0.5uM,drug,Panobinostat,Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1,0.5,uM
vorinostat_0.5uM,drug,Vorinostat,O=C(CCCCCCC(=O)Nc1ccccc1)NO,0.5,uM
pano_vorino,drug,Panobinostat;Vorinostat,Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1;O=C(CCCCCCC(=O)Nc1ccccc1)NO,0.1;0.5,uM
```

Knockdowns (`examples/screens/k562_knockdown_example.csv` has 22), including a dual knockdown:

```csv
id,type,genes
kd_MYC,knockdown,MYC
kd_MAX,knockdown,MAX
kd_MYC_MAX,knockdown,MYC+MAX
```

Tools for building CSVs:

* `cellgemma smiles Panobinostat Vorinostat` looks drugs up in PubChem and prints RDKit
  canonical SMILES (this sends the names to PubChem).
* `python scripts/make_knockdown_screen.py --decoder k562 --out genome_wide_k562.csv` writes a
  knockdown screen of every gene that has a knowledge-graph sentence and a decoder entry
  (18,238 genes for K562). Add `--limit 20` for a pilot, or `--genes-file my_genes.txt` for
  your own list (one symbol per line).

## 2. Check it

Submission checks automatically, but you can check while editing:

```bash
cellgemma screen --check --perturbations my_screen.csv --decoder k562 --readout GYPB HBG2 --replicates 10
```

```
Screen check passed: 22 perturbations (22 knockdown) on k562:GGGACCTGTCATGGCC-1, 10 replicate(s) of
up to 1024 tokens, readouts: GYPB HBG2. At most 225,280 output tokens.
```

A failure names the problem and, for a bad row, its line number: an unknown gene, a gene without a
knowledge-graph sentence, a missing SMILES, a duplicate `id`, a readout gene the decoder does not
know, or a decoder that does not match the rows' type.

## 3. Run a pilot

Time 20 perturbations before a large screen:

```bash
python scripts/make_knockdown_screen.py --decoder k562 --limit 20 --out pilot_k562.csv
slurm/submit_screen.sh --csv pilot_k562.csv --out $RUNS/pilot --shards 1 \
  --decoder k562 --replicates 10 --readout GYPB
```

When it finishes, `seconds_per_perturbation` in `$RUNS/pilot/merged/summary.csv` is the real
speed on an L40S with your settings. Use it to choose shards and time limits
([sizing](#sizing-shards-and-time-limits)).

## 4. Submit the screen

```bash
slurm/submit_screen.sh --csv examples/screens/drug_screen_example.csv --out $RUNS/drugs \
  --shards 2 --decoder tahoe --replicates 10 --max-new-tokens 8192 --readout "CD274 B2M"
```

```
Screen check passed: 14 perturbations (14 drug) on tahoe:95_006_105-lib_1873, 10 replicate(s) ...
Prepared /fh/fast/lastname_f/cellgemma/runs/you/drugs with 2 shard(s).

Submitted /fh/fast/lastname_f/cellgemma/runs/you/drugs
  array job 41234567 (tasks 0-1), merge job 41234568 (runs when the array finishes)
Monitor:   squeue -u you
Progress:  source .../slurm/env.sh && cellgemma_activate && cellgemma screen-status .../drugs
Logs:      .../drugs/logs/
Results:   .../drugs/merged/summary.csv after the merge job finishes
If tasks fail or reach the time limit: slurm/submit_screen.sh --resume .../drugs
```

You can log off now.

| Option | Default | Meaning |
|---|---|---|
| `--csv FILE` | required | the screen definition |
| `--out RUN_DIR` | required | a new, empty run folder (in your lab storage) |
| `--shards N` | 4 | array tasks, one GPU each; at most the number of rows |
| `--decoder NAME` | from `--control-json`, else `tahoe` | must match the perturbation type |
| `--cell-index I` | 0 | bundled control cell (0-99 for `tahoe` and `k562`) |
| `--control-json FILE` | none | your own control profile ([own cells](own-cells.md)) |
| `--replicates R` | 10 | independent samples per perturbation |
| `--max-new-tokens T` | 1024 | 1,024 is quick and covers about the top 512 genes; 8192 is full length ([choosing the output length](#choosing-the-output-length)) |
| `--readout "G1 G2"` | none | genes scored and ranked across the screen. Choose them now; they cannot be added later |
| `--seed S` | 1000 | base seed; task *i* uses S + *i*, recorded in each task's `provenance.json` |
| `--no-vectors` | off | skip full log-fold-change vectors (they take about 0.1-0.2 MB per perturbation) |
| `--chunk-size N` | 256 | perturbations per checkpoint |
| `--time HH:MM:SS` | 24:00:00 | time limit per task (`chorus` allows up to 5 days) |
| `--backend NAME` | `vllm` | `transformers` is the slow reference path; `mock` runs the pipeline without the model |
| `--allow-decoder-mismatch` | off | accept rows whose type differs from the decoder's (rarely right) |
| `--dry-run` | off | check and prepare the folder, print the `sbatch` commands, submit nothing |

Extra `sbatch` options for both jobs go in `SBATCH_ARGS`, for example an e-mail when the merge
finishes or fails:

```bash
SBATCH_ARGS="--mail-type=END,FAIL --mail-user=you@fredhutch.org" slurm/submit_screen.sh ...
```

## 5. The run folder

```
runs/you/drugs/
  input.csv              copy of the submitted CSV
  run.env                settings read by every task, resubmission and the merge
  shards/shard_NNN.csv   one per array task
  out_NNN/               each task's results, written as it goes (resumable)
  logs/                  screen-ARRAYID_TASK.out and merge-JOBID.out
  jobs.log               submitted job IDs
  merged/                summary.csv, rows.jsonl, replicates.jsonl, vectors/, provenance.json
```

## 6. Monitor

```bash
squeue -u $USER                          # queued (PD) and running (R) jobs
cellgemma screen-status $RUNS/drugs      # perturbations done per task
tail -f $RUNS/drugs/logs/screen-*_0.out  # one task's log
```

```
task      done      of  state
0            7       7  done
1            3       7  partial

10 of 14 perturbations done in 2 task(s).

Jobs of this run in the queue:
  41234567_1      RUNNING     harmony07
  41234568        PENDING     (Dependency)
Tasks are still queued or running. Check again later; the merge job writes merged/summary.csv when they finish.
```

Right after you submit, every task shows `not started` while the jobs wait in the queue and load
the model (a few minutes). The merge job stays `PENDING` with reason `(Dependency)` until every
task has ended. A task's log shows the node and GPU, then `[screen] N/M perturbations complete`
after each checkpoint. To see why a job is still pending: `squeue -j JOBID -o "%.18i %.9T %.30r"`.

**Results exist only after the merge job finishes**, when `screen-status` prints
`Merged results`. Then read [the results](results.md). If tasks are unfinished and none of the
run's jobs is in the queue any more, `screen-status` says so: see the next section.

## 7. When tasks fail or reach the time limit

Each task saves its results every `--chunk-size` perturbations. If a task stops early (time
limit, node failure, cancellation), the merge job lists the unfinished tasks and exits with an
error instead of merging. Read the task's log in `logs/`, fix any real problem, then:

```bash
slurm/submit_screen.sh --resume $RUNS/drugs
```

`--resume` resubmits only the unfinished tasks, with the settings in `run.env`, plus a new merge
job. Finished perturbations are skipped. It refuses while any job of that run is still queued
or running, because two jobs writing one shard would corrupt it. When everything is done but
not merged, it submits only the merge; when everything is merged, it says so. A `--dry-run`
folder is submitted the same way.

To stop a run, cancel the job IDs listed in `jobs.log`:

```bash
scancel 41234567 41234568
```

## Choosing the output length

`--max-new-tokens` decides how many genes the model writes in each sample, and therefore which
readout genes can be scored at all: a gene the model never writes carries only the shared
baseline. The 14-drug example ran on the cluster at both lengths (December 2026, 10 samples per
drug, readouts CD274 and B2M):

| | 1,024 tokens | 8,192 tokens (full length) |
|---|---:|---:|
| Genes written per sample (median) | 512 | 1,806 |
| Samples cut off at the limit | 89% | 36% |
| Drugs whose samples called CD274 | 0 of 14 | 5 of 14 |
| Drugs whose samples called B2M | 4 of 14 | 10 of 14 |
| GPU time per drug | 3.8 s | 29 s |

At full length most samples end on their own (about 4,100 tokens on average), so 8,192 costs
about 7.6 times the GPU time of 1,024.

* **Use 8,192 (full length)** when readout genes matter, for whole-transcriptome signatures
  (similarity, clustering) and for final rankings. It is Google's evaluation setting. Screens of
  hundreds of perturbations take minutes to a few GPU-hours.
* **Use 1,024 for quick looks**: checking the pipeline, each perturbation's strongest responders
  (`top_up`, `top_down`), or readout genes known to respond strongly. Genes outside a
  perturbation's top ~500 changes are not scored: no drug's samples called CD274 at 1,024.
* **Large screens: two stages.** Run every perturbation at full length with one sample to
  shortlist, then the top few hundred at full length with 10 samples
  ([worked example](examples.md#4-a-genome-wide-knockdown-screen-in-two-stages)). Full length
  with 10 samples for all 18,238 K562 knockdowns would take about 150 GPU-hours.
* **Check the pilot.** If a readout gene is baseline-only for most perturbations, or most samples
  hit the limit, raise the length before the full screen.

## Sizing shards and time limits

Run time is set by the number of samples (perturbations x replicates) and their length. Measured
on `chorus` L40S GPUs in December 2026 (two tasks of 7 drugs, 10 samples each):

* **1,024 tokens: 0.38 s per sample** (about 2,550 output tokens per second per GPU);
* **8,192 tokens: 2.9 s per sample** (about 1,400 output tokens per second; samples averaged
  about 4,100 tokens);
* **about 4 minutes per task to start**: loading the model and compiling GPU kernels.

Tasks with more perturbations batch more sequences at once and may run faster. Time a pilot for
your own settings (`seconds_per_perturbation` in `summary.csv`).

| Screen | Samples | Length | One GPU | 8 GPUs (8 tasks) |
|---|---:|---:|---:|---:|
| 14 drugs x 10 replicates (the example) | 140 | 8,192 | ~7 min | - |
| 100 drugs x 3 replicates | 300 | 1,024 | ~2 min | - |
| 100 drugs x 10 replicates | 1,000 | 8,192 | ~50 min | ~6 min |
| 15,000 compounds x 1 replicate | 15,000 | 1,024 | ~1.6 h | ~12 min |
| 15,000 compounds x 10 replicates | 150,000 | 1,024 | ~16 h | ~2 h |
| 18,238 K562 knockdowns x 1 replicate | 18,238 | 8,192 | ~15 h | ~2 h |
| 18,238 K562 knockdowns x 10 replicates | 182,380 | 1,024 | ~20 h | ~2.5 h |
| 18,238 K562 knockdowns x 10 replicates | 182,380 | 8,192 | ~150 h | ~18 h |
| 300 shortlisted knockdowns x 10 replicates | 3,000 | 8,192 | ~2.4 h | ~18 min |

Add about 4 minutes per task to start, plus time waiting in the queue. Choose shards so each task
finishes well within a day: shorter tasks start sooner and resume cheaply. `chorus` has 32 GPUs
shared by everyone, so arrays wider than a handful of tasks mostly wait.

Storage: with vectors, allow about 0.2 MB per perturbation; `replicates.jsonl` grows with
replicates and tokens (about 8 KB per 1,024-token sample). `--no-vectors` keeps readouts and
top genes only.

## What the scripts run

For reference, the manual equivalent of `submit_screen.sh`:

```bash
cellgemma screen --check --perturbations screen.csv --decoder tahoe --readout CD274
cellgemma shard screen.csv --shards 4 --out runs/run1/shards
DECODER=tahoe REPLICATES=10 READOUT="CD274" sbatch --array=0-3 slurm/screen_task.sbatch runs/run1
# after the array finishes:
READOUT="CD274" sbatch slurm/merge_screen.sbatch runs/run1
```

Without `run.env`, `slurm/screen_task.sbatch` reads its settings from the environment, so
resubmitting a task (`sbatch --array=3 ...`) needs the same variables. Each task runs
`cellgemma screen --backend vllm ...` on its shard; re-running the same command resumes. The
merge names every shard explicitly, so a missing task cannot drop out silently.
