# Your own control cells

The bundled cells cover one A549 line (`tahoe` decoder) and one K562 line (`k562` decoder). For
your own cell type, build a **control profile** from your own single-cell data and pass it to
predictions and screens with `--control-json`.

## What the input must be

An `.h5ad` file (AnnData) with:

* **raw integer counts** of **unperturbed control cells**, for example DMSO-treated cells or
  cells with non-targeting guides. Normalized or log-transformed values are rejected;
* gene names as **uppercase human HGNC symbols** (`var_names`, or a `var` column you name);
* an `obs` column that marks the control cells (for example `treatment == "DMSO"`).

The preprocessing command reproduces how the training data were prepared: it pseudobulks the
control cells (sums their counts), keeps the decoder's protein-coding genes, normalizes to the
decoder's library depth, and applies log1p. Never hand-normalize a profile.

**Choose the decoder that matches your assay** ([decoders](concepts.md#decoders)). A 10x
single-cell control is reasonable for drug questions in cancer lines with `tahoe`, or for
knockdowns with `k562`, `hepg2`, `jurkat` or `rpe1`. Bulk RNA-seq is not single-cell data;
use `l1000` only with L1000-like data.

## Build the profile in a batch job

Preprocessing runs on a CPU node. Settings are environment variables:

```bash
cd ~/cellgemma-fh-slurm
source slurm/env.sh && cellgemma_activate
H5AD=/fh/fast/lastname_f/data/a549_screen.h5ad DECODER=tahoe \
  CONTROL_KEY=treatment CONTROL_VALUE=DMSO LAYER=counts \
  OUT=/fh/fast/lastname_f/cellgemma/controls/a549_dmso.json \
  sbatch slurm/preprocess_control.sbatch
```

| Variable | Meaning |
|---|---|
| `H5AD` | the input file |
| `DECODER` | the decoder the profile is for |
| `CONTROL_KEY`, `CONTROL_VALUE` | the `obs` column and value that select control cells |
| `LAYER` | the layer that holds raw counts (omit to use `X`) |
| `GENE_SYMBOL_COLUMN` | a `var` column with HGNC symbols, when `var_names` are Ensembl IDs |
| `OUT` | the profile to write (`.json`) |

Large files need memory. Memory is not scheduled on the cluster, so request CPUs as a proxy,
about one per 4 GB: `sbatch --cpus-per-task=8 ...` for about 32 GB.

For small files you can run the same thing directly in a shell on a login node or an
interactive session:

```bash
cellgemma preprocess --h5ad a549_screen.h5ad --decoder tahoe --control-key treatment \
  --control-value DMSO --layer counts --out a549_dmso.json
```

## Check the quality numbers

The job log (`cellgemma-preprocess-JOBID.out`) ends like this (example numbers):

```
Wrote 1 control profile(s) to /fh/fast/lastname_f/cellgemma/controls/a549_dmso.json
Decoder gene coverage: 93.1% (18,402/19,763); counts kept in decoder genes: 88.4%
```

* **Decoder gene coverage** should be above about 70%. Low coverage usually means the gene names
  are Ensembl IDs or mouse symbols: set `GENE_SYMBOL_COLUMN` to a column of HGNC symbols. The
  command warns when coverage is under 70%.
* **Counts kept in decoder genes** is the share of counts in the protein-coding genes the decoder
  uses.

## Use the profile

```bash
# one prediction (in a batch job or a GPU session)
cellgemma predict --backend vllm --control-json /fh/fast/lastname_f/cellgemma/controls/a549_dmso.json \
  --drug Panobinostat --smiles 'Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1' --concentration 0.5

# a screen
slurm/submit_screen.sh --csv examples/screens/drug_screen_example.csv --out $RUNS/drugs_own \
  --shards 2 --control-json /fh/fast/lastname_f/cellgemma/controls/a549_dmso.json \
  --replicates 10 --readout CD274
```

The decoder comes from the profile; passing a different `--decoder` is an error.

## Several profiles from one population

`--mode micro` (command line) builds several smaller pseudobulks of `--k` cells each instead of
one pooled profile. The default `k` is the decoder's training value (20 for `tahoe`, 3 for the
CRISPR decoders). Use them as alternative starting states to see how much a prediction depends
on the exact control:

```bash
cellgemma preprocess --h5ad a549_screen.h5ad --decoder tahoe --control-key treatment \
  --control-value DMSO --layer counts --mode micro --max-profiles 5 --out controls/a549_micro/
```

This writes one profile per pseudobulk into the folder. Other options: `--use-raw` (counts in
`adata.raw`), `--library-depth` (required for `l1000` and `tisch`, which have no fixed depth),
`--seed` and `--id-prefix`.

## The profile file

```json
{"decoder": "tahoe", "cell_id": "control",
 "expression": {"GAPDH": 3.91, "ACTB": 3.77, "...": 0.12},
 "metadata": {"n_cells": 412, "decoder_gene_coverage": 0.93, "...": "..."}}
```

`expression` holds log1p-normalized values for the expressed genes. Keep the profile with your
results: screens record its digest in their provenance.

The notebook `notebooks/03_your_own_control_cells.ipynb` walks through the same steps with a
synthetic example.
