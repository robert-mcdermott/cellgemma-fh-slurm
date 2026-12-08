# Check the GPU node

Before your first batch job, confirm that the environment works on a `chorus` GPU node. You do
this once per environment, and again after an update or if jobs start failing. It takes about
15 minutes.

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

Example output (the cluster's versions may differ):

```
Checking this machine:
  OK  Linux x86_64, glibc 2.35
  OK  NVIDIA driver 580.95.05
  OK  GPU 0: NVIDIA L40S, 45 GiB, compute capability 8.9
  OK  Disk for the environment: 2400 GB free at /fh/fast/lastname_f/cellgemma/envs/cellgemma (ready)
  OK  Disk for the model: 2400 GB free at /fh/fast/lastname_f/cellgemma/models/cellgemma-e4b (ready)
  --  uv: not found. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh
```

Every line must start with `OK`, except `uv`, which only setup needs. A `NO` line names the
problem:

| Message | Meaning |
|---|---|
| `NO  NVIDIA driver ... (R580 or newer is required ...)` | the node's driver is too old for the installed packages. Users cannot fix this; tell Scientific Computing (see [Before you start](before-you-start.md#what-only-administrators-control)) |
| `NO  GPU 0: NVIDIA GeForce ... (needs compute capability 8.0+ ...)` | the session is not on a `chorus` node. Exit and request `--partition=chorus --gpus=l40s:1` |
| `NO  nvidia-smi reported no usable GPU` | the session has no GPU allocated |

## 3. Run the verification

```bash
python scripts/linux_gpu.py verify
```

It runs four checks with Google's reference example: the HDAC inhibitor Panobinostat (0.5 uM)
on a bundled A549 lung cancer cell.

| Check | What it proves | Rough time |
|---|---|---|
| `torch` | PyTorch sees the GPU and supports BF16 | seconds |
| `transformers` | the reference implementation predicts one 256-token sample | 1-2 minutes |
| `vllm` | vLLM's in-process engine, which every batch job uses, predicts two samples | 2-5 minutes |
| `server` | a vLLM server starts on a private port, passes the smoke test and stops | 3-6 minutes |

A prediction passes when every sample contains signed genes. The server check also requires the
prompt to be exactly 4,128 tokens, which proves the chat template and special tokens are right.
The end of the output looks like this (an illustration: times, genes and paths will differ):

```
PASS  torch (0 s): {'torch': '2.14.0', 'cuda': '13.0', 'available': True, 'device': 'NVIDIA L40S', 'bf16': True}
PASS  transformers (71.4 s): 1 sample(s), genes called [128], finish ['length'], known HDAC-inhibitor genes in the top 40 each way: ['DHRS2', 'H1-0']
PASS  vllm (184.2 s): 2 sample(s), genes called [128, 128], finish ['length', 'length'], known HDAC-inhibitor genes ...
PASS  server (262.9 s): see .../smoke_test.log
All checks passed. Report and logs: /home/you/cellgemma-fh-slurm/results/verify-harmony3-20261208-101500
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
