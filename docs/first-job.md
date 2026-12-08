# Your first batch job

This page submits one prediction as an unattended batch job, so you can see the whole cycle
(submit, wait, read the result) before running a screen.

## Submit it

From your clone, on a login node:

```bash
cd ~/cellgemma-fh-slurm
module purge
source slurm/env.sh && cellgemma_activate
sbatch slurm/predict_one.sbatch
```

`sbatch` prints the job ID. The job asks for one L40S in `chorus` for up to an hour, loads the
model with vLLM, predicts the HDAC inhibitor Panobinostat (0.5 uM) on a bundled A549 cell with
three 1,024-token samples, and exits. You can log off while it waits and runs.

## Watch it

```bash
squeue -u $USER                       # PD = pending, R = running; gone when finished
tail -f cellgemma-predict-JOBID.out   # the job's log, in the folder you submitted from
```

Loading the model and compiling GPU kernels takes a few minutes; the prediction itself takes
about a minute. The log ends with a table of the top 25 consensus genes:

```
dir  gene          freq   rank   mean LFC       sd
up   H1-0          1.00    0.3     0.4120   0.0251
...
```

and `Wrote results/panobinostat-JOBID.json`.

## Read the result

`results/panobinostat-JOBID.json` contains:

| Field | Meaning |
|---|---|
| `perturbation` | what was predicted (type, label, the exact perturbation text) |
| `decoder`, `control_id` | the decoder and the control cell |
| `sampling` | temperature, top-p, top-k, token limit and base seed |
| `replicates` | each sample's ranked `up` and `down` gene lists, `finish_reason` (`stop` = the model finished, `length` = it hit the token limit) and token count |
| `replicate_overlap_top50` | mean Jaccard overlap of the samples' top 50 genes: how consistent the samples were |
| `top_genes` | consensus table: per gene and direction, `frequency` (fraction of samples that called it), `mean_rank` (0 = strongest), `mean_lfc`, `sd_lfc` and `mean_residual` |
| `genes`, `mean_lfc`, `sd_lfc`, `mean_residual` | the decoded values for all ~20,000 genes |
| `provenance` | model revision, toolkit version, backend and versions, prompt digest, timestamp |

In Python:

```python
import json
import pandas as pd

r = json.load(open("results/panobinostat-JOBID.json"))
print(pd.DataFrame(r["top_genes"]).head(15))
lfc = dict(zip(r["genes"], r["mean_lfc"]))
print("MDM2 predicted log-fold change:", lfc["MDM2"])
```

Trust genes with frequency 1.0 (called in every sample) more than single calls, and compare
perturbations on `mean_residual` ([concepts](concepts.md#how-a-prediction-works)).

## Make it your own

Copy the script and change the `cellgemma predict` lines. Examples of perturbation options:

```bash
# A drug at another concentration (look SMILES up with: cellgemma smiles Vorinostat)
--decoder tahoe --drug Vorinostat --smiles 'O=C(CCCCCCC(=O)Nc1ccccc1)NO' --concentration 1 --unit uM

# A CRISPRi knockdown, or a dual knockdown, on a bundled K562 cell
--decoder k562 --cell-index 0 --knockdown MYC
--decoder k562 --cell-index 0 --knockdown MYC MAX

# Your own control cells (see the own-cells page); the decoder comes from the profile
--control-json /fh/fast/lastname_f/cellgemma/controls/a549_dmso.json --drug ...

# A CRISPRa activation, a cytokine, a clinical treatment: these decoders ship no bundled
# cells, so they need a control profile built for them
--control-json k562_norman.json --activation CEBPA
--control-json pbmc_parse.json --cytokine IFNG
--control-json tumor_tisch.json --clinical anti-PD-1
```

Other options: `--replicates` (samples), `--max-new-tokens` (1,024 is about the top 512 genes;
8,192 is full length and about 8 times slower), `--seed`, `--top` (rows in the table),
`--readout GENE ...` (print those genes' predicted change). `cellgemma predict --help` lists them all.

To see the exact prompt without a GPU:

```bash
cellgemma prompt --decoder k562 --knockdown MYC
```

For more than a few perturbations, use a [batch screen](screens.md) instead: it loads the model
once per GPU and batches all predictions together.
