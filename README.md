# CellGemma on the Fred Hutch cluster

Run Google DeepMind's **CellGemma** (`google/cellgemma-e4b`) as batch jobs on Fred Hutch's
SLURM cluster. This repository has everything you need: setup and GPU-check scripts, one-command
screen submission with automatic merging and resume, worked examples, notebooks, and a
step-by-step guide. It runs entirely under your own account, with no root access, no
administrator-installed software and no services.

> **Research use only.** CellGemma predictions are hypotheses that need laboratory validation.
> Do not use them for clinical diagnosis, patient care or medical decisions.

CellGemma predicts how a human cell's gene expression changes after a drug, a CRISPR knockdown
or activation, a cytokine or a clinical treatment. It is not a chatbot: you give it a control
cell and a perturbation, and it returns ranked up- and down-regulated genes, which a decoder turns
into predicted log-fold changes for about 20,000 genes. Virtual screens of thousands of
perturbations run here as SLURM array jobs on the `chorus` partition's NVIDIA L40S GPUs.

## Start here

**Read the guide: [docs/index.md](docs/index.md).**

| Step | Page |
|---|---|
| 1 | [Before you start](docs/before-you-start.md): access, storage, cluster facts |
| 2 | [CellGemma concepts](docs/concepts.md): perturbations, decoders, control cells, replicates |
| 3 | [One-time setup](docs/setup.md): environment and model, or join your lab's installation |
| 4 | [Check the GPU node](docs/check-gpu.md): built-in checks on an L40S |
| 5 | [Your first batch job](docs/first-job.md): one prediction |
| 6 | [Batch screens](docs/screens.md): submit, monitor, resume, size |
| 7 | [Reading the results](docs/results.md): summary columns, scores, vectors |
| 8 | [Your own control cells](docs/own-cells.md): from your `.h5ad` |
| 9 | [Interactive work](docs/interactive.md): shells, Jupyter, an API server |
| 10 | [Worked examples](docs/examples.md) |

Reference: [commands](docs/reference.md), [troubleshooting](docs/troubleshooting.md),
[limits, sources and maintenance](docs/about.md).

## Quick start

Run these on maestro, the head node for the GPU nodes (`ssh maestro`). Replace `lastname_f`
with your lab's folder name.

```bash
git clone https://github.com/robert-mcdermott/cellgemma-fh-slurm.git ~/cellgemma-fh-slurm
cd ~/cellgemma-fh-slurm
export CELLGEMMA_VENV=/fh/fast/lastname_f/cellgemma/envs/cellgemma
export CELLGEMMA_MODEL_DIR=/fh/fast/lastname_f/cellgemma/models/cellgemma-e4b
bash slurm/setup.sh                                   # once: environment + model (~31 GB)

srun --partition=chorus --gpus=l40s:1 --cpus-per-task=8 --time=01:00:00 --pty bash
source slurm/env.sh && cellgemma_activate && python scripts/linux_gpu.py verify
exit

source slurm/env.sh && cellgemma_activate
slurm/submit_screen.sh --csv examples/screens/drug_screen_example.csv \
  --out /fh/fast/lastname_f/cellgemma/runs/$USER/drugs --shards 2 --replicates 10 \
  --max-new-tokens 8192 --readout "CD274 B2M"

# later, once screen-status says "Merged results" (the jobs queue, load the model and run first)
cellgemma screen-status /fh/fast/lastname_f/cellgemma/runs/$USER/drugs
python scripts/analyze_screen.py /fh/fast/lastname_f/cellgemma/runs/$USER/drugs
```

## Repository layout

```
slurm/              setup.sh, env.sh, submit_screen.sh, array and merge jobs, single prediction,
                    preprocessing, Jupyter and API-server jobs, Apptainer image
scripts/            GPU check, setup and verification; model download; screen CSV builder;
                    results summary; server smoke test and benchmark
examples/screens/   drug, K562 knockdown and dose-response screens
notebooks/          quick start, virtual drug screen, your own control cells
src/cellgemma_kit/  the Python toolkit and the `cellgemma` command
vllm/               CellGemma chat template and server start script
requirements/       pinned package versions for the GPU nodes (and the website build)
tests/              tests that run on a laptop, without a GPU or SLURM
docs/               the guide (also builds as a website with mkdocs.yml)
```

## Status

On 7 December 2026 the [GPU check](docs/check-gpu.md) passed on a `chorus` L40S (harmony06,
driver 595.91.07): PyTorch with BF16, the Transformers reference path, vLLM's in-process engine
that batch jobs use, and the vLLM server smoke test. Both engines recovered all eight known
HDAC-inhibitor response genes in Google's reference example. The 14-drug example screen then ran
end to end on the cluster (two array tasks on `chorus`, the merge on `campus-new`) at 1,024 and
8,192 tokens, which gave the measured speeds and the output-length guidance in
[Batch screens](docs/screens.md#choosing-the-output-length). Some paths have not run on the
cluster yet; see [what has been tested](docs/about.md#what-has-run-on-the-cluster). Run a pilot
with your own settings before a large screen, and report problems with the details listed in
[troubleshooting](docs/troubleshooting.md#getting-help).
