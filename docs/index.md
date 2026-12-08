# CellGemma on the Fred Hutch cluster

This guide shows Fred Hutch researchers how to run Google DeepMind's **CellGemma** as batch
jobs on the Fred Hutch SLURM cluster (gizmo). You submit work from maestro, the head node for
the cluster's L40S GPU nodes, log off, and collect the results later. Everything runs under your own account. You need no root access,
no software installed by administrators, and no service run on your behalf.

> **Research use only.** CellGemma predictions are hypotheses that need laboratory
> validation. Do not use them for clinical diagnosis, patient care or medical decisions.

## What CellGemma does

CellGemma (`google/cellgemma-e4b`) predicts how a human cell's gene expression changes after a
perturbation: a small-molecule drug, a CRISPR knockdown or activation, a cytokine, or a clinical
treatment. It is built on the Gemma 4 language model, but it is **not a chatbot**. You give it a
control cell and a perturbation, and it returns a ranked list of genes that go up or down. A
small decoder turns that list into a predicted log-fold change for about 20,000 genes.

A typical use is a **virtual screen**: thousands of drugs or gene knockdowns on one cell type,
ranked by their predicted effect on genes you care about. Google's own example screened about
20,000 knockdowns and 15,000 compounds to find ways to raise a CAR T target. This guide's
batch workflow runs screens like that across the cluster's GPUs. See
[CellGemma concepts](concepts.md) for how it works and what it can and cannot tell you.

## How the pieces fit

```mermaid
flowchart LR
    A["maestro (head node, same OS as the GPU nodes)<br/>slurm/setup.sh: environment + model, once<br/>slurm/submit_screen.sh: check, shard, submit"] --> B["chorus partition (harmony nodes)<br/>array job: one NVIDIA L40S per task<br/>vLLM runs CellGemma in the job"]
    B --> C["campus-new partition<br/>merge job: combine shards,<br/>rank perturbations"]
    C --> D["Your lab folder<br/>merged/summary.csv<br/>vectors, provenance, logs"]
```

* **One-time setup** installs a Python environment and downloads the model (16 GB) into your
  lab's storage. One lab member can do it for the whole lab.
* **Batch jobs** each load the model on one GPU, run their share of the work, and exit.
* **A merge job** combines the shards into one ranked table when the array finishes.

## Quick start

These are the commands for someone who has done this before. The full walk-through follows
in the next pages. Replace `lastname_f` with your lab's folder name.

```bash
# 1. On maestro (ssh maestro): get the scripts and point them at your lab storage
git clone https://github.com/robert-mcdermott/cellgemma-fh-slurm.git ~/cellgemma-fh-slurm
cd ~/cellgemma-fh-slurm
export CELLGEMMA_VENV=/fh/fast/lastname_f/cellgemma/envs/cellgemma
export CELLGEMMA_MODEL_DIR=/fh/fast/lastname_f/cellgemma/models/cellgemma-e4b

# 2. Install the environment and download the model (once, about 30 minutes)
bash slurm/setup.sh

# 3. Check the GPU stack once, on an L40S node
srun --partition=chorus --gpus=l40s:1 --cpus-per-task=8 --time=01:00:00 --pty bash
source slurm/env.sh && cellgemma_activate && python scripts/linux_gpu.py verify
exit

# 4. Submit a screen; you can log off while it runs
source slurm/env.sh && cellgemma_activate
slurm/submit_screen.sh --csv examples/screens/drug_screen_example.csv \
  --out /fh/fast/lastname_f/cellgemma/runs/$USER/drugs --shards 2 --replicates 10 \
  --max-new-tokens 8192 --readout "CD274 B2M"

# 5. Later: the jobs wait in the queue, load the model (a few minutes) and run.
#    Results exist once squeue no longer lists them and screen-status says "Merged results".
squeue -u $USER
cellgemma screen-status /fh/fast/lastname_f/cellgemma/runs/$USER/drugs
python scripts/analyze_screen.py /fh/fast/lastname_f/cellgemma/runs/$USER/drugs
```

## Read the guide in this order

| Step | Page | What you do |
|---|---|---|
| 1 | [Before you start](before-you-start.md) | Check access, storage and the cluster facts that matter |
| 2 | [CellGemma concepts](concepts.md) | Learn perturbations, decoders, control cells and replicates |
| 3 | [One-time setup](setup.md) | Install the environment and model, or join your lab's installation |
| 4 | [Check the GPU node](check-gpu.md) | Run the built-in checks on an L40S once |
| 5 | [Your first batch job](first-job.md) | Predict one perturbation in a batch job |
| 6 | [Batch screens](screens.md) | Run screens of any size, monitor them and recover from failures |
| 7 | [Reading the results](results.md) | Interpret the summary table, scores and vectors |
| 8 | [Your own control cells](own-cells.md) | Use your own single-cell data as the starting state |
| 9 | [Interactive work](interactive.md) | Shells, Jupyter notebooks and an API server on a GPU node |
| 10 | [Worked examples](examples.md) | Complete examples from a single drug to a genome-wide screen |

Reference pages: [command reference](reference.md), [troubleshooting](troubleshooting.md),
and [limits, sources and maintenance](about.md).

## What this repository contains

| Folder | Contents |
|---|---|
| `slurm/` | setup, settings, screen submission and resume, array and merge jobs, single-prediction, preprocessing, Jupyter and API-server jobs |
| `scripts/` | GPU checks and setup, model download, screen CSV builder, results summary, smoke test, benchmark |
| `examples/screens/` | ready-to-run drug, K562 knockdown and dose-response screens |
| `notebooks/` | quick start, virtual drug screen, your own control cells |
| `src/cellgemma_kit/` | the Python toolkit and the `cellgemma` command |
| `vllm/` | the CellGemma chat template and server start script |
| `requirements/` | pinned package versions for the cluster's GPU nodes |
| `tests/` | tests that run on a laptop without a GPU |
| `docs/` | this guide |
