# Limits, sources and maintenance

## Responsible use

* **Research use only.** CellGemma predictions are hypotheses that need laboratory validation.
  They must not be used for clinical diagnosis, patient care or medical decisions, matching
  Google's model card.
* **Data.** Cell-line and public data are low risk. Patient-derived expression profiles may be
  sensitive research data: follow your data-use agreements and keep inputs and outputs on
  approved Fred Hutch storage. Everything in this guide runs on the cluster; the only outside
  lookups are the optional PubChem (`cellgemma smiles`) and Enrichr (one notebook cell, off by
  default) calls.
* **Record keeping.** Keep the run folder's `run.env`, `jobs.log` and `merged/provenance.json`,
  your input CSV and control profile, and the GPU check report with anything you publish.

## Known limits

* Outputs vary from run to run; replicate spread is the model's variability, not biology.
* Short outputs (1,024 tokens) cover about the top 512 genes; uncalled genes carry only the
  baseline. Use full length (8,192) for readouts and final rankings
  ([choosing the output length](screens.md#choosing-the-output-length)).
* Decoders are tied to their assay and dataset; new assays need a retrained decoder.
* Accuracy falls as questions move away from the training data. There are no independent
  benchmarks yet.
* Not everything has run on the cluster yet; see the next section. Run a pilot with your own
  settings before a large screen.

## What has run on the cluster

As of December 2026:

| Path | On the cluster | Notes |
|---|---|---|
| Setup (`slurm/setup.sh`) on maestro | yes | shared lab installation in `/fh/fast` |
| GPU check (`linux_gpu.py check` and `verify`) | yes | harmony06, driver 595.91.07; all four checks passed |
| Batch screen: submit, array tasks, merge, `screen-status`, analysis | yes | the 14-drug example at 1,024 and 8,192 tokens |
| Resuming unfinished tasks (`--resume`) | not yet | tested with a simulated `sbatch` |
| Single prediction (`slurm/predict_one.sbatch`) | not yet | same engine and command as a screen task |
| Preprocessing your own `.h5ad` (`slurm/preprocess_control.sbatch`) | not yet | tested on a laptop |
| JupyterLab and API-server jobs, SSH tunnels | not yet | the server itself passed in the GPU check; tunnels depend on site policy |
| Apptainer image | not yet | optional route |

## What is pinned

| Component | Version |
|---|---|
| Model | `google/cellgemma-e4b`, revision `6212145e0131d3744171739ea5232afc6aaa7c76` |
| Python | 3.12 (uv's standalone build) |
| vLLM | 0.34.0 |
| PyTorch | 2.14.0 with CUDA 13 (needs NVIDIA driver R580 or newer) |
| Transformers | 5.22.2 |
| Everything else | `requirements/linux-cuda13-py312.txt` |

## Sources

* Google DeepMind, CellGemma: <https://deepmind.google/models/gemma/cellgemma/>
* Model card and files, `google/cellgemma-e4b`: <https://huggingface.co/google/cellgemma-e4b>
* Technical report, *Predicting Transcriptional Responses to Diverse Perturbations with
  CellGemma*: <https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf>
  (prompt formats, decoders, preprocessing and library depths, the GPNMB screen and its
  replicate-consistency statistic)
* Gemma documentation, CellGemma inference guide: <https://gemma.ai/models/cellgemma/inference/>
* Community field guide (benchmarks, the FP16 failure): <https://github.com/ghchinoy/cellgemma>
* vLLM: <https://docs.vllm.ai/> and its Gemma 4 recipe:
  <https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html>
* Fred Hutch Scientific Computing wiki: [GPU computing](https://sciwiki.fredhutch.org/scicomputing/compute_gpu/),
  [partitions](https://sciwiki.fredhutch.org/compdemos/gizmo_partition_index/) and
  [jobs](https://sciwiki.fredhutch.org/scicomputing/compute_jobs/)
* PubChem PUG REST: <https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest>; RDKit: <https://www.rdkit.org>

## Licenses

CellGemma's weights are released by Google under the Apache 2.0 license. The toolkit in this
repository is declared Apache-2.0 in `pyproject.toml`.

## Maintenance

### Run the tests

The tests run on a laptop without a GPU or SLURM; they simulate GPUs and `sbatch`.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,preprocess,notebook]" torch
.venv/bin/python -m pytest -q                         # offline; some tests skip
.venv/bin/python scripts/download_model.py --local-dir models/cellgemma-e4b --helpers-only
CELLGEMMA_MODEL_DIR=models/cellgemma-e4b .venv/bin/python -m pytest -q   # all tests
```

The optional reference replay compares the decoder with a published run of the reference
example on an NVIDIA L4 (community field guide):

```bash
mkdir -p models/reference
for f in rung1_l4_bf16.json rung2_panobinostat_top_degs.csv; do
  curl -fLsS "https://raw.githubusercontent.com/ghchinoy/cellgemma/main/examples/outputs/$f" -o "models/reference/$f"
done
CELLGEMMA_MODEL_DIR=models/cellgemma-e4b CELLGEMMA_REFERENCE_DIR=models/reference .venv/bin/python -m pytest -q
```

### Update the pinned packages

Write a file `linux.in` with two lines, `cellgemma-kit[hf,notebook,preprocess] @ file:///path/to/this/repo`
and `vllm==NEW_VERSION`, then:

```bash
uv pip compile linux.in --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
  --no-emit-package cellgemma-kit -o new.txt
```

Keep the comment header of `requirements/linux-cuda13-py312.txt`, replace the rest with
`new.txt`, update `VLLM_VERSION` in `scripts/linux_gpu.py`, check the CUDA version the new
packages need against the cluster's driver, and run the GPU check on a `chorus` node before
announcing the update.

The resolved set mixes CUDA releases: PyTorch's runtime and headers are 13.0, while a vLLM
dependency pulls in `nvcc` 13.5. Nothing here compiles with `nvcc`, because the toolkit, `slurm/env.sh`
and the server script set `VLLM_USE_FLASHINFER_SAMPLER=0` (FlashInfer's sampler would compile CUDA
code at startup and fails with "CUDA compiler and CUDA toolkit headers are incompatible"). Keep that
setting unless a future package set aligns the two.

### Build and publish the website

This guide also builds as a website with MkDocs (configuration in `mkdocs.yml`):

```bash
uv venv --python 3.12 .docs-venv
uv pip install --python .docs-venv/bin/python -r requirements/docs.txt
.docs-venv/bin/mkdocs serve          # preview at http://127.0.0.1:8000
.docs-venv/bin/mkdocs build --strict # check links and build into site/
```

To publish on GitHub Pages, run `.docs-venv/bin/mkdocs gh-deploy` (it pushes the built site to
the `gh-pages` branch), then choose that branch under the repository's Settings > Pages.
Material for MkDocs receives fixes until May 2027; its successor, Zensical, reads the same
`mkdocs.yml` if the site needs to move. The site uses the Fred Hutch palette, the official
reverse logo and the approved fallback fonts (`docs/stylesheets/fredhutch.css`); have the brand
team (brand@fredhutch.org) review it before publishing it outside Fred Hutch.
