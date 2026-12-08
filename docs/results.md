# Reading the results

When the merge job finishes, the run folder's `merged/` folder holds the whole screen:

| File | Content |
|---|---|
| `summary.csv` | one row per perturbation, ranked by the first readout gene's z-score |
| `rows.jsonl` | the same rows as JSON, one per line |
| `replicates.jsonl` | every sample's raw output, parsed up and down genes, prompt digest and finish reason |
| `vectors/chunk_*.npz` | predicted values for all ~20,000 genes per perturbation (unless `--no-vectors`) |
| `provenance.json` | every shard's settings: model revision, decoder, control cell, sampling, seed, backend and versions |

## Quick summary

```bash
python scripts/analyze_screen.py $RUNS/drugs --top 10
python scripts/analyze_screen.py $RUNS/kd --readout GYPB --top 25 --csv top_gypb.csv
```

It takes the run folder (or its `merged/` folder) and prints run quality (median genes called per
sample, the share of samples that hit the token limit), then each readout's highest and lowest
z-scores, and optionally writes the ranked table. Before the merge job has finished it says that
the results are not ready yet.

## `summary.csv` columns

Per perturbation:

| Column | Meaning |
|---|---|
| `id`, `label`, `kind` | the perturbation |
| `backend` | `vllm-offline` for batch jobs, or `mock` for synthetic test output |
| `n_replicates` | samples per perturbation |
| `mean_genes_called` | genes the model wrote per sample, on average |
| `frac_truncated` | fraction of samples that hit the token limit. High values mean lists were cut short and may omit genes of interest |
| `replicate_overlap_top50` | mean Jaccard overlap of the samples' top 50 genes (0 to 1): how consistent the samples were |
| `top_up`, `top_down` | consensus top genes in each direction, strongest first |
| `seconds_per_perturbation` | GPU time per perturbation in this run, for sizing |

Per readout gene `G` (only for genes given with `--readout`):

| Column | Meaning |
|---|---|
| `G_mean_lfc` | mean predicted log-fold change across samples (includes the dataset's shared mean shift) |
| `G_mean_residual` | mean perturbation-specific change beyond that shift |
| `G_frac_up`, `G_frac_down` | fraction of samples that called `G` up or down |
| `G_baseline_only` | true when no sample called `G`: its value comes only from the shared baseline |
| `G_sd_lfc` | standard deviation across samples |
| `G_t` | consistency statistic: mean log-fold change / max(sd / sqrt(samples), 0.001) |
| `G_reference_z` | `G_t` standardized across all rows of the screen |
| `G_z` | the candidate score: equal to `G_reference_z` when at least one sample called `G`, blank when `G_baseline_only` is true |

## How to rank

* **Sort by `G_z`** (the default order for the first readout). Never by `G_reference_z` or `G_t`
  alone: a shared baseline can give a large `t` even when the model never called the gene.
  Rows with a blank `G_z` are unranked and listed last.
* A z-score ranks a perturbation **relative to the rest of this screen**. These are consistency
  scores, not tests of statistical significance.
* Check `G_frac_up` / `G_frac_down` and `G_mean_residual` for every hit. A strong candidate is
  called in most samples, in the direction you want, with a residual of the same sign.
* With one sample per perturbation, SD, t and both z-scores are blank and rows keep their input
  order. Use several replicates for any ranking.

## Whole-genome vectors

```python
from cellgemma_kit.screen import load_vectors

ids, genes, residual = load_vectors("/fh/fast/lastname_f/cellgemma/runs/you/drugs/merged",
                                    field="mean_residual")   # or "mean_lfc", "sd_lfc"
print(residual.shape)   # perturbations x genes
```

Compare perturbations on `mean_residual`: the total `mean_lfc` includes the shift every
perturbation shares, which makes unrelated perturbations look alike. The
`notebooks/02_virtual_drug_screen.ipynb` notebook shows a heatmap of the most variable residuals
and a perturbation similarity matrix; drugs with the same mechanism should cluster.

## Per-sample output

`replicates.jsonl` has one line per sample:

```json
{"id": "kd_MYC", "replicate": 0, "text": "+GYPB +HBZ ... -NPM1 ...", "up": ["GYPB", "HBZ"], "down": ["NPM1"],
 "prompt_sha256": "...", "seed": null, "n_unknown_tokens": 0, "completion_tokens": 1024, "finish_reason": "length"}
```

`finish_reason` is `stop` when the model ended its list and `length` when it hit the token limit.
`n_unknown_tokens` counts output words that are not valid genes (normally 0). The vLLM engine
does not report a seed per sample; the base and task seeds are in `provenance.json`.

## Provenance and record keeping

Keep `run.env`, `jobs.log`, `merged/provenance.json` and your GPU check report with any result
you share or publish. Provenance records the model revision, toolkit version, decoder, control
cell and its digest, sampling settings, seeds, backend, vLLM version and an input digest. The
prompt digest identifies each prompt but cannot reconstruct it, so keep your input CSV and
control profile too.

## Caveats

* Predictions are hypotheses. Validate hits in the lab before drawing conclusions.
* Sample-to-sample spread measures the model's own variability, not biological variability.
* Results can shift slightly across hardware, precision and software versions; compare runs made
  with the same environment.
* Performance depends on how close your cells and perturbations are to the training data
  ([concepts](concepts.md#how-good-is-it)).
