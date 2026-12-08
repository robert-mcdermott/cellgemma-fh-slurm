# Check the GPU node

Before your first batch job, confirm that the environment works on an L40S. You do this once
per environment, and again after an update or if jobs start failing. It takes about 10 minutes.

**Quick requirements check on maestro.** maestro has the same operating system and L40S GPUs as
the `chorus` nodes, so `check` (step 2) gives a meaningful answer there without waiting for an
allocation:

```bash
ssh maestro
cd ~/cellgemma-fh-slurm && source slurm/env.sh && cellgemma_activate
python scripts/linux_gpu.py check
```

For the full verification (step 3), which loads the model and holds most of a GPU's memory for
several minutes, get a `chorus` allocation as below. That also proves the batch jobs' nodes
work. You can run it on maestro instead if Scientific Computing allows interactive GPU work
there and `nvidia-smi` shows an idle GPU: `verify` picks the suitable GPU with the least memory
in use.

## 1. Get an interactive session on an L40S

```bash
srun --partition=chorus --gpus=l40s:1 --cpus-per-task=8 --time=01:00:00 --pty bash
```

The prompt changes to a harmony node's name when the session starts. `grabnode` also works if
you choose the `chorus` partition and one GPU; a session elsewhere gets a GPU that cannot run
CellGemma. Confirm with `nvidia-smi`, which must list `NVIDIA L40S`.

## 2. Check the requirements

```bash
cd ~/cellgemma-fh-slurm
source slurm/env.sh && cellgemma_activate
python scripts/linux_gpu.py check
```

Output on harmony06, a `chorus` node, in December 2026 (your folders and free space will differ):

```
Checking this machine:
  OK  Linux x86_64, glibc 2.39
  OK  NVIDIA driver 595.91.07
  OK  GPU 0: NVIDIA L40S, 45 GiB, compute capability 8.9, 0.0 GiB in use
  OK  Disk for the environment: 3507215 GB free at /fh/fast/lastname_f/cellgemma/envs/cellgemma (ready)
  OK  Disk for the model: 3507215 GB free at /fh/fast/lastname_f/cellgemma/models/cellgemma-e4b (ready)
  OK  C compiler for vLLM's GPU kernels: /usr/bin/gcc
  OK  uv: /home/you/.local/bin/uv
```

Every line must start with `OK`, except `uv`, which only setup needs. A `NO` line names the
problem:

| Message | Meaning |
|---|---|
| `NO  NVIDIA driver ... (R580 or newer is required ...)` | the node's driver is too old for the installed packages. Users cannot fix this; tell Scientific Computing (see [Before you start](before-you-start.md#what-only-administrators-control)) |
| `NO  GPU 0: NVIDIA GeForce ... (needs compute capability 8.0+ ...)` | the session is not on a `chorus` node. Exit and request `--partition=chorus --gpus=l40s:1` |
| `NO  nvidia-smi reported no usable GPU` | the session has no GPU allocated |
| `NO  C compiler for vLLM's GPU kernels: none found` | vLLM needs `gcc` or `clang` on the GPU node when it starts ([troubleshooting](troubleshooting.md#gpu-check-and-jobs)) |

The driver must be R580 or newer. maestro and harmony06 both reported driver 595.91.07 (CUDA 13.2)
in December 2026, which is compatible; the check confirms the same for the node you are on.

## 3. Run the verification

```bash
python scripts/linux_gpu.py verify
```

It runs four checks with Google's reference example: the HDAC inhibitor Panobinostat (0.5 uM)
on a bundled A549 lung cancer cell.

| Check | What it proves | Rough time |
|---|---|---|
| `torch` | PyTorch sees the GPU and supports BF16 | seconds |
| `transformers` | the reference implementation predicts one 256-token sample | 2-3 minutes |
| `vllm` | vLLM's in-process engine, which every batch job uses, predicts two samples | about 3 minutes |
| `server` | a vLLM server starts on a private port, passes the smoke test and stops | about 2 minutes |

A prediction passes when every sample contains signed genes. The server check also requires the
prompt to be exactly 4,128 tokens, which proves the chat template and special tokens are right.
The end of the output on harmony06 in December 2026 (times vary from run to run):

```
PASS  torch (0 s): {'torch': '2.14.0+cu130', 'cuda': '13.0', 'available': True, 'device': 'NVIDIA L40S', 'bf16': True}
PASS  transformers (145.5 s): 1 sample(s), genes called [128], finish ['length'], known HDAC-inhibitor genes in the top 40 each way: ['CA12', 'DHRS2', 'H1-0', 'H3-3B', 'HSP90AA1', 'MDM2', 'NDRG1', 'SMAD3']
PASS  vllm (172.4 s): 2 sample(s), genes called [128, 128], finish ['length', 'length'], known HDAC-inhibitor genes in the top 40 each way: ['CA12', 'DHRS2', 'H1-0', 'H3-3B', 'HSP90AA1', 'MDM2', 'NDRG1', 'SMAD3']
PASS  server (101.3 s): see /home/you/cellgemma-fh-slurm/results/verify-harmony06-20261207-231850/smoke_test.log
All checks passed. Report and logs: /home/you/cellgemma-fh-slurm/results/verify-harmony06-20261207-231850
```

The known HDAC-inhibitor response genes (such as `H1-0`, `H3-3B`, `DHRS2` and `MDM2`) usually
appear, but sampling varies, so their absence is not a failure.

## 4. Keep the report and release the GPU

The report folder holds `report.json` (GPU, driver, package versions, model revision, timings and
results), `nvidia-smi.txt`, `packages.txt`, both predictions as JSON, and every log. Keep it with
your records. Then end the session so the GPU returns to the queue:

```bash
exit
```

If a check fails, read its log in the report folder and see [Troubleshooting](troubleshooting.md).
To skip the slower checks when re-checking, use `--skip server` or `--skip transformers server`.

Next: [your first batch job](first-job.md).
