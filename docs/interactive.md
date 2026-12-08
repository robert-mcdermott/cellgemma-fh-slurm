# Interactive work

Batch jobs suit anything you can describe in advance. For exploring, you can also work directly
on a GPU node: a shell, JupyterLab, or an API server that other tools call. All three run inside
a SLURM job under your account and stop when the job ends. Cancel them when you are done so the
GPU returns to the queue.

## A shell on a GPU node

```bash
srun --partition=chorus --gpus=l40s:1 --cpus-per-task=8 --time=04:00:00 --pty bash
cd ~/cellgemma-fh-slurm && source slurm/env.sh && cellgemma_activate
cellgemma predict --decoder k562 --knockdown MYC --replicates 3 --max-new-tokens 1024 --readout GYPB HBZ NPM1
```

`slurm/env.sh` sets the vLLM engine and the model folder as defaults, so `cellgemma predict`
needs only the perturbation. Each command loads the model again (a few minutes); for many
predictions, put them in a CSV and use `cellgemma screen --backend vllm --perturbations my.csv
--out results/my_screen` in the session, or a [batch screen](screens.md).

The Python toolkit works the same way:

```python
import os
from cellgemma_kit import CellGemma, make_backend

cg = CellGemma(make_backend("vllm", model=os.environ["CELLGEMMA_MODEL_DIR"]))   # load once
control = cg.control("k562", 0)
for gene in ["MYC", "MAX", "GATA1"]:
    result = cg.predict(cg.knockdown(gene), control, replicates=3, max_new_tokens=1024, seed=1)
    print(gene, result.readout("GYPB"))
```

## JupyterLab on a GPU node

The repository's notebooks run here: `01_quickstart`, `02_virtual_drug_screen` and
`03_your_own_control_cells`.

### Allowed only if you can SSH to the node

Jupyter listens on the compute node's private loopback address. You reach it with an SSH tunnel
through maestro to the node running your job. Ask Scientific Computing whether SSH to a node
running your job is permitted. If it is not, use the shell above or batch jobs. Never make the
server listen on the cluster network.

### 1. Start the job

```bash
cd ~/cellgemma-fh-slurm
sbatch slurm/jupyter.sbatch                  # 1 L40S, 8 CPUs, 4 hours
```

When it starts, its log (`cellgemma-jupyter-JOBID.out`) names a private connection file,
`~/cellgemma-jupyter-JOBID.info`, with the node, port and access token. Only you can read it.

```bash
cat ~/cellgemma-jupyter-JOBID.info
```

### 2. Open a tunnel from your laptop

In a terminal on your laptop (on campus or on the VPN):

```bash
read -rp 'Your maestro login (for example you@maestro): ' jump
read -rp 'You at the compute node (for example you@harmony3, CELLGEMMA_NODE): ' target
read -rp 'CELLGEMMA_PORT from the info file: ' port
ssh -N -o ExitOnForwardFailure=yes -J "$jump" -L "127.0.0.1:18888:127.0.0.1:$port" "$target"
```

Leave it running. The SSH session ends on the compute node itself, so both network hops are
encrypted.

### 3. Open JupyterLab

Browse to `http://127.0.0.1:18888/lab` on your laptop and paste the `JUPYTER_TOKEN` from the info
file. Open `notebooks/01_quickstart.ipynb`. The notebooks use vLLM on the job's GPU by default;
change `BACKEND` in their first cell to `"transformers"` for the reference implementation or
`"mock"` to try them without a model. Notebook results are saved under `notebooks/results/`.

### 4. Finish

Save your work, then cancel the job, close the tunnel (Ctrl-C) and delete the info file:

```bash
scancel JOBID
rm ~/cellgemma-jupyter-JOBID.info
```

## An API server on a GPU node (advanced)

`slurm/vllm_server.sbatch` runs vLLM's OpenAI-compatible server for the length of a job (8 hours
by default), protected by a random API key. Use it from tools that speak that API, or to measure
throughput for planning large screens.

```bash
sbatch slurm/vllm_server.sbatch
cat ~/cellgemma-server-JOBID.info          # node, port, base URL and API key
```

The server listens only on the compute node's loopback address. The simplest client is a shell
attached to the same job, which needs no SSH to the node:

```bash
srun --jobid=JOBID --overlap --pty bash
cd ~/cellgemma-fh-slurm && source slurm/env.sh && cellgemma_activate
source ~/cellgemma-server-JOBID.info       # sets CELLGEMMA_BASE_URL and CELLGEMMA_API_KEY
export NO_PROXY=127.0.0.1 no_proxy=127.0.0.1   # keep local requests away from any web proxy
python scripts/smoke_test.py               # wait until the job log says the server started
```

The smoke test sends Google's reference example and checks that the prompt is exactly 4,128
tokens and the output is a signed gene list. From the same shell:

```bash
# predictions through the server (the openai backend sends the required stop token)
cellgemma predict --backend openai --decoder k562 --knockdown MYC --replicates 3

# throughput at several concurrency levels, for sizing screens
python scripts/benchmark_vllm.py --concurrency 1 8 32 64 --max-tokens 1024 --out bench_l40s.json
```

Clients must send exactly one user message containing a complete CellGemma prompt, plus
`"stop_token_ids": [106]`. To use the server from your laptop instead, open an SSH tunnel as for
Jupyter, with local port 18000, if SSH to compute nodes is permitted.

`scancel` the job when you are done and delete the info file.
