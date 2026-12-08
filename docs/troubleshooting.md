# Troubleshooting

Start with the log of the step that failed: setup prints to your terminal (or `setup-JOBID.out`),
the GPU check writes a report folder, and every batch job writes a log (screens put theirs in
`RUN_DIR/logs/`).

## Setup

| Symptom | Cause and fix |
|---|---|
| `Set CELLGEMMA_VENV to a folder you can write` | `slurm/env.sh` still has the `CHANGE_ME` placeholders. Export your lab paths in `~/.bashrc` or edit the file ([setup](setup.md#2-choose-where-the-environment-and-model-go)) |
| `env: 'uv': No such file or directory` | uv was just installed and this shell does not have it on `PATH` yet. Run `source ~/.local/bin/env`, or open a new shell |
| `Not enough disk space` | the lab folder lacks the space listed; free some, or choose another folder |
| `Run setup in a terminal to confirm, or add --yes` | setup was run without a terminal (for example as a job); add `--yes` |
| package installation fails | read the error above it. A different Python environment at `CELLGEMMA_VENV` can conflict: choose a new folder |
| `Refusing to download over unrecognized files` | `CELLGEMMA_MODEL_DIR` points at a folder with other files; choose an empty or new folder |
| `Different checkpoint revision` | the folder holds another revision of the model; use a new folder |
| `... you cannot write to it. Ask its owner` | the environment or model belongs to another lab member; ask them to rerun `slurm/setup.sh`, or set your own `CELLGEMMA_VENV` |
| `bad interpreter` or `python: No such file or directory` with a shared environment | it was created with Python in someone's home folder. Its owner should recreate it with `slurm/setup.sh`, which keeps Python next to the environment |
| download is slow or stalls | run setup again: it resumes. Run it as a batch job so you can log off |
| home folder quota exceeded | move caches and runs to lab storage: setup already puts uv's cache next to the environment |

## GPU check and jobs

| Symptom | Cause and fix |
|---|---|
| `No Python environment at ...` | run `slurm/setup.sh`, or set `CELLGEMMA_VENV` to the existing environment |
| `check` reports a GeForce GPU or `compute capability ... BF16` | the job is not on a `chorus` node. Keep `--partition=chorus --gpus=l40s:1` |
| `check` reports a driver older than R580 | only Scientific Computing can update the driver ([what administrators control](before-you-start.md#what-only-administrators-control)) |
| CUDA errors such as "no kernel image" or "driver version is insufficient" | same as above: the packages need a newer driver than the node has |
| CUDA out of memory | another process shares the GPU, or `--gpu-memory-utilization` is too high; jobs here request a whole L40S, so check that nothing else runs in the job |
| empty output, or `Backend returned no valid signed genes` | the model ran in FP16 or with a wrong prompt wrapper. The toolkit always uses BF16; run `python scripts/linux_gpu.py verify` to find which part fails |
| `transformers` passes but `vllm` and `server` fail with `Engine core initialization failed` | the real error is earlier in the log; `verify` lists it under `errors in the log`. Two known causes follow |
| `CUDA compiler and CUDA toolkit headers are incompatible`, or `Ninja build failed` from `flashinfer` | vLLM's FlashInfer sampler tried to compile CUDA code with the environment's `nvcc`, which does not match the installed CUDA headers. This repository turns that sampler off (`VLLM_USE_FLASHINFER_SAMPLER=0` in the toolkit, `slurm/env.sh` and the server script) so nothing is compiled with `nvcc`. Update your clone (`git pull`) and run the check again; do not set the variable to 1 |
| `Failed to find C compiler` (or `check` reports `NO  C compiler`) | vLLM, through Triton, builds small GPU helpers with `gcc` or `clang` each time it starts, so the GPU node needs a C compiler. Check with `which gcc`; if there is none, load a compiler module (`module avail GCC`, then `module load GCC`) or ask Scientific Computing which compiler the chorus nodes provide |
| first job on a node is slow to start | vLLM compiles GPU kernels on first start (a few minutes). Expected |
| `module` conflicts or odd library errors | submit from maestro, or run `module purge` before submitting from rhino; the scripts need no modules |

## Screens

| Symptom | Cause and fix |
|---|---|
| `Screen check failed: decoder tahoe expects drug perturbations` | pass the decoder that matches the CSV, such as `--decoder k562` for knockdowns |
| `Screen check failed: FILE line N (id X): ...` | that row has a problem (unknown gene, no knowledge-graph sentence, missing SMILES); fix it and resubmit |
| `Readout genes not in the ... gene list` | choose readout genes the decoder knows (uppercase HGNC symbols) |
| `Duplicate perturbation ids` | give every row a unique `id`, especially repeated drugs at several doses |
| `already exists and is not empty` | choose a new `--out`, or `--resume` the existing run |
| jobs stay pending (`PD`) | `squeue -j JOBID -o "%.18i %.9T %.30r"` shows the reason. `chorus` has 32 GPUs shared by everyone; fewer, longer tasks may start sooner |
| merge log says `Not merging` | some tasks did not finish. Read their logs in `logs/`, then `slurm/submit_screen.sh --resume RUN_DIR` |
| `--resume` says jobs are still queued or running | wait for them, or `scancel` them first |
| `Incompatible screen inputs or settings` | the shard's existing results were made with different settings. Resume with the same `run.env`, or start a new run folder |
| `Inconsistent replicate file` | a task was interrupted while writing. Keep the folder for reference and start a new run |
| tasks are slow | compare `seconds_per_perturbation` with your pilot. Long `--max-new-tokens` and many replicates scale time almost linearly |
| `--resume` resubmits the same task again and again | its log will show a real error (for example out of memory); fix that before resuming |

## Interactive work

| Symptom | Cause and fix |
|---|---|
| the SSH tunnel fails to the compute node | SSH to compute nodes may not be allowed; use an `srun --jobid=JOBID --overlap` shell or batch jobs instead |
| `smoke_test.py` cannot connect | the server is still loading (watch the job log), or a proxy intercepts local requests: `export NO_PROXY=127.0.0.1 no_proxy=127.0.0.1` |
| `400 ... CellGemma is not a chat model` | send exactly one user message with a complete CellGemma prompt; no system prompt or conversation |
| prompt is not 4,128 tokens in the smoke test | the server was started without `vllm/cellgemma_chat_template.jinja`; use `slurm/vllm_server.sbatch` |
| notebook says `MOCK BACKEND` | `CELLGEMMA_BACKEND` is `mock`; set `BACKEND = "vllm"` in the first cell |

## Results

| Symptom | Cause and fix |
|---|---|
| a readout gene is `baseline_only` for most rows | the model rarely wrote that gene in its top list. Raise `--max-new-tokens`, or choose a readout the model calls |
| z-scores are blank | one sample per perturbation gives no spread; use several replicates |
| results differ between runs | expected with sampling at temperature 0.7. Use replicates, compare consensus, and record seeds and versions |
| many samples hit the token limit (`frac_truncated` near 1) | expected at 1,024 tokens; raise `--max-new-tokens` if genes of interest are missing |

## Getting help

When asking for help, include the command you ran, the log or report folder, and the output of:

```bash
cd ~/cellgemma-fh-slurm && git log -1 --oneline
source slurm/env.sh && cellgemma_activate && python scripts/linux_gpu.py check
```

For the cluster itself (accounts, partitions, drivers, storage), contact Fred Hutch Scientific
Computing.
