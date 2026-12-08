# Command reference

## Settings (`slurm/env.sh`)

Load with `source slurm/env.sh && cellgemma_activate`. Set the first two in `~/.bashrc` or in
the file itself; the others have working defaults.

| Variable | Default | Meaning |
|---|---|---|
| `CELLGEMMA_VENV` | `/fh/fast/CHANGE_ME/...` | the Python environment (lab storage) |
| `CELLGEMMA_MODEL_DIR` | `/fh/fast/CHANGE_ME/...` | the model download (lab storage) |
| `CELLGEMMA_BACKEND` | `vllm` | engine for `cellgemma predict`/`screen` and the notebooks |
| `CELLGEMMA_SIF` | empty | an Apptainer image to run instead of the environment |
| `CELLGEMMA_EXTRA_BINDS` | empty | extra comma-separated folders to bind into the image |
| `VLLM_CACHE_ROOT`, `HF_HOME` | in `$TMPDIR` | job-local caches |
| `HF_HUB_OFFLINE` | `1` | jobs never contact Hugging Face |
| `VLLM_NO_USAGE_STATS`, `DO_NOT_TRACK` | `1` | vLLM sends no usage statistics |
| `CELLGEMMA_REPO` | this checkout | where job scripts find the repository |

Functions: `cellgemma_activate` (activate the environment and use this checkout's toolkit),
`cellgemma_exec CMD` (run a command in the environment or the image), `cellgemma_cli ARGS`
(run the `cellgemma` command the same way).

## Job scripts (`slurm/`)

| Script | Runs on | What it does |
|---|---|---|
| `setup.sh [--yes]` | maestro or a CPU job | installs the environment and downloads the model ([setup](setup.md)) |
| `submit_screen.sh` | maestro | checks, shards and submits a screen with its merge job; `--resume RUN_DIR` resubmits unfinished tasks |
| `screen_task.sbatch RUN_DIR` | `chorus`, 1 L40S, 8 CPUs, 24 h | one shard of a screen (submitted as an array) |
| `merge_screen.sbatch RUN_DIR` | `campus-new`, 2 CPUs, 2 h | merges a finished screen into `RUN_DIR/merged` |
| `predict_one.sbatch` | `chorus`, 1 L40S, 1 h | one prediction to JSON; copy and edit for your own |
| `preprocess_control.sbatch` | `campus-new`, 4 CPUs, 2 h | builds a control profile from an `.h5ad` (settings in environment variables) |
| `jupyter.sbatch` | `chorus`, 1 L40S, 4 h | JupyterLab on the node ([interactive](interactive.md)) |
| `vllm_server.sbatch` | `chorus`, 1 L40S, 8 h | vLLM's API server on the node |
| `build_apptainer.sh PATH.sif` | maestro | pulls the vLLM container image (optional) |

Change a job's resources on the command line, which overrides the script's `#SBATCH` lines, for
example `sbatch --time=08:00:00 slurm/predict_one.sbatch`.

### `submit_screen.sh`

```
submit_screen.sh --csv FILE --out RUN_DIR [options]   start a new screen
submit_screen.sh --resume RUN_DIR                       resubmit unfinished tasks and the merge
```

| Option | Default | Meaning |
|---|---|---|
| `--shards N` | 4 | array tasks, one GPU each |
| `--decoder NAME` | profile's, else `tahoe` | decoder |
| `--cell-index I` | 0 | bundled control cell |
| `--control-json FILE` | none | your own control profile |
| `--replicates R` | 10 | samples per perturbation |
| `--max-new-tokens T` | 1024 | tokens per sample |
| `--readout "G1 G2"` | none | genes scored and ranked across the screen |
| `--seed S` | 1000 | base seed; task *i* uses S + *i* |
| `--no-vectors` | off | skip whole-genome vectors |
| `--chunk-size N` | 256 | perturbations per checkpoint |
| `--time HH:MM:SS` | 24:00:00 | time limit per task |
| `--backend NAME` | `vllm` | `vllm`, `transformers` or `mock` |
| `--allow-decoder-mismatch` | off | accept rows whose type differs from the decoder's |
| `--dry-run` | off | prepare and print, submit nothing |
| `SBATCH_ARGS="..."` (environment) | none | extra `sbatch` options for both jobs |

## The `cellgemma` command

Run `cellgemma COMMAND --help` for every option.

| Command | Needs a GPU | What it does |
|---|---|---|
| `cellgemma info [--controls]` | no | lists the 13 decoders (and bundled control cells) |
| `cellgemma kg GENE` | no | prints a gene's knowledge-graph sentence |
| `cellgemma prompt ...` | no | prints the exact prompt for a perturbation and control |
| `cellgemma smiles NAME ...` | no | looks drugs up in PubChem and prints canonical SMILES (sends names to PubChem) |
| `cellgemma predict ...` | yes | predicts one perturbation |
| `cellgemma screen --check ...` | no | validates a screen CSV, decoder, control and readouts |
| `cellgemma screen ...` | yes | runs or resumes a screen in one process |
| `cellgemma shard CSV --shards N --out DIR` | no | splits a screen CSV for an array job |
| `cellgemma merge-screens --out DIR [--readout G ...] -- SHARD_DIR ...` | no | merges finished shards |
| `cellgemma screen-status RUN_DIR [--json \| --incomplete] [--require-complete]` | no | progress per task |
| `cellgemma preprocess ...` | no | builds control profiles from an `.h5ad` |

Common options for `predict` and `screen`:

| Option | Default | Meaning |
|---|---|---|
| `--backend` | `$CELLGEMMA_BACKEND` | `vllm` (in-process, batched), `transformers` (reference), `openai` (a server), `mock` (synthetic) |
| `--hf-model PATH` | `$CELLGEMMA_MODEL_DIR` | model folder for `vllm` and `transformers` |
| `--gpu-memory-utilization F` | 0.90 | share of GPU memory vLLM may use |
| `--base-url URL`, `--model NAME` | `$CELLGEMMA_BASE_URL`, `cellgemma-e4b` | the server for `openai` (API key from `$CELLGEMMA_API_KEY`) |
| `--decoder`, `--cell-index`, `--control-json` | `tahoe`, 0 | the control cell |
| `--replicates`, `--max-new-tokens`, `--temperature`, `--seed` | 3 (predict and screen), 1024, 0.7, none | sampling |

Perturbation options for `predict` and `prompt`: `--drug NAME --smiles S --concentration C
[--unit uM]`, `--knockdown GENE [GENE ...]`, `--activation GENE ...`, `--cytokine GENE ...`,
`--clinical NAME`, `--raw-text TEXT_OR_FILE`.

`screen` adds `--perturbations CSV`, `--out DIR`, `--readout GENE ...`, `--chunk-size`,
`--no-vectors`, `--check` and `--allow-decoder-mismatch`. `predict` adds `--top N`,
`--readout GENE ...` and `--out FILE.json`.

## Python scripts (`scripts/`)

| Script | What it does |
|---|---|
| `linux_gpu.py check \| setup \| verify` | requirements report, installation, GPU verification ([setup](setup.md), [GPU check](check-gpu.md)) |
| `make_knockdown_screen.py --decoder D --out CSV [--limit N] [--genes-file F]` | knockdown or activation screen CSVs |
| `analyze_screen.py RUN_DIR [--readout G ...] [--top N] [--csv OUT]` | run quality and top hits, once the merge job has finished |
| `download_model.py --local-dir DIR [--helpers-only]` | the pinned model download (setup runs it) |
| `smoke_test.py [--base-url URL]` | checks a vLLM server end to end |
| `benchmark_vllm.py --concurrency 1 8 32 --out FILE` | measures a server's throughput |

## Python toolkit

```python
from cellgemma_kit import CellGemma, make_backend
from cellgemma_kit.screen import run_screen, load_vectors, screen_status

cg = CellGemma(make_backend("vllm", model="/fh/fast/lastname_f/cellgemma/models/cellgemma-e4b"))
control = cg.control("tahoe", 0)                 # bundled A549 cell 0
# your own: from cellgemma_kit.controls import ControlProfile; ControlProfile.load("profile.json", cg.store)
pert = cg.drug("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", 0.5)
result = cg.predict(pert, control, replicates=3, max_new_tokens=1024, seed=42)
result.to_dataframe(top=15)                      # consensus genes
result.readout("MDM2")                           # one gene's predicted change and consistency
vorinostat = cg.drug("Vorinostat", "O=C(CCCCCCC(=O)Nc1ccccc1)NO", 0.5)
results = cg.predict_many([pert, vorinostat], control, replicates=3)   # batched in one call
```

Other perturbations: `cg.knockdown("MYC", "MAX")`, `cg.activation(...)`, `cg.cytokine("IFNG")`,
`cg.clinical("anti-PD-1")`, `cg.raw(text)`, and `cg.from_spec(row)` for a CSV row.
