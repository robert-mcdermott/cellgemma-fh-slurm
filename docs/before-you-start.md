# Before you start

This page lists what you need and the cluster facts that shape every command in this guide.

## What you need

* **A Fred Hutch cluster account** that can log in to maestro and submit jobs with `sbatch`,
  `srun`, `squeue` and `scancel`, with access to the `chorus` partition. If a job submitted to
  `chorus` is rejected, ask Scientific Computing for access.
* **Write access to your home folder and a lab folder** that the GPU nodes can read, such as
  your lab's Fast storage (`/fh/fast/lastname_f/`, where `lastname_f` is your PI's last name and
  first initial).
* **About 31 GB free in that lab folder** for one shared installation: 15 GB for the Python
  environment and 16 GB for the model. Your screens need more (see
  [Sizing](screens.md#sizing-shards-and-time-limits)).
* **Internet access once**, during setup, from maestro or a CPU job: GitHub, the Python
  Package Index (PyPI), Hugging Face and the `uv` installer. Jobs run offline after that.
* **A terminal with SSH to maestro**, on campus or through the VPN.

You do **not** need root, `sudo`, Docker, systemd, a module installed by administrators, or a
service run by Scientific Computing. The scripts install everything into your own folders.

## Fred Hutch cluster facts

These come from the Scientific Computing wiki
([GPU computing](https://sciwiki.fredhutch.org/scicomputing/compute_gpu/) and
[partitions](https://sciwiki.fredhutch.org/compdemos/gizmo_partition_index/)). Check them for
changes before planning a large run.

| Fact | What it means for CellGemma |
|---|---|
| **Only the `chorus` partition can run CellGemma.** Its 8 harmony nodes each have 4 NVIDIA L40S GPUs (compute capability 8.9, about 44 GB usable) and AMD EPYC x86_64 CPUs | every GPU job here requests `--partition=chorus --gpus=l40s:1` |
| The GTX 1080 Ti and RTX 2080 Ti GPUs in `campus-new`, `short` and on rhino have about 11 GB and no native BF16 | CellGemma cannot run on them. A generic GPU request or `grabnode` session can land there, so always ask for `chorus` |
| `chorus` jobs must request a GPU (1 to 4) and at most 8 CPUs. Default time limit 1 day, maximum 5 days | the job scripts request 1 GPU and 8 CPUs. Screens are split so each task finishes well within a day |
| `chorus` has 32 GPUs in total, shared by everyone | very wide arrays mostly wait in the queue |
| CPU-only work goes to `campus-new` | merging results and preprocessing `.h5ad` files run there |
| Memory is not scheduled; `--mem` is advisory | request about one CPU per 4 GB you need |
| **maestro**, the head node for `chorus`, runs the same operating system as the harmony nodes and has two L40S GPUs for interactive use | use it for setup, checks and submitting jobs. Jobs inherit the environment of the shell that submits them, and maestro's matches the GPU nodes |
| The harmony nodes run a newer operating system than rhino and need their own environment modules | the scripts use no modules. If you submit from rhino instead, run `module purge` first so nothing from rhino leaks into jobs |
| Each harmony node has 3 TB of node-local disk (`/loc`) | jobs keep temporary caches in `$TMPDIR`, which is removed when the job ends |

## Where files go

| What | Where | Size |
|---|---|---|
| This repository (scripts, examples, notebooks) | your home folder, for example `~/cellgemma-fh-slurm` | a few MB |
| `uv`, the Python package manager (its installer also adds `~/.local/bin` to your shell's `PATH`) | `~/.local/bin` | about 40 MB |
| Python environment (`CELLGEMMA_VENV`) | lab folder | about 15 GB |
| Python 3.12 used by the environment | lab folder, next to the environment | about 100 MB |
| Package download cache (safe to delete after setup) | lab folder, next to the environment | about 10 GB |
| Model (`CELLGEMMA_MODEL_DIR`) | lab folder | 16 GB |
| Your run folders: inputs, results, job logs | lab folder, for example `/fh/fast/lastname_f/cellgemma/runs/$USER/` | depends on the screen |
| vLLM and Hugging Face caches during jobs | node-local `$TMPDIR` | removed with the job |
| Connection files for the API server and Jupyter jobs | home folder | small |

Keep the environment, model and run folders out of your home folder: it is too small, and jobs
on every node need to read them.

## What only administrators control

Three things are outside a user's control:

* **The NVIDIA driver on the harmony nodes must be R580 or newer.** The pinned PyTorch and vLLM
  packages use CUDA 13, which needs that driver. The GPU check in
  [Check the GPU node](check-gpu.md) reports the version. If it is older, ask Scientific
  Computing about an update. Otherwise a package set for CUDA 12 would have to be prepared and
  tested for this repository.
* **SSH from maestro to a node running your job.** Only the Jupyter and API-server tunnels in
  [Interactive work](interactive.md) need it. Batch jobs do not.
* **Apptainer**, only if you choose the optional container route in [setup](setup.md#alternative-apptainer).

## Data you may use

Public data and cell-line data are fine. Patient-derived expression profiles may be sensitive
research data: follow your data-use agreements, keep inputs and outputs on approved Fred Hutch
storage, and do not send them to outside services. Everything in this guide runs on the
cluster. The only outside lookups are the optional `cellgemma smiles` command, which sends drug
names to PubChem, and the Enrichr cell in one notebook, which is off by default.
