# CellGemma concepts

Read this page before planning a screen. It explains what goes into a prediction, what comes
out, and the choices that decide whether the result means anything.

## The model in one paragraph

CellGemma (`google/cellgemma-e4b`) is an open-weights model from Google DeepMind, released in
December 2026 under the Apache 2.0 license. It is built on the Gemma 4 E4B language model, but
it reads one tightly formatted prompt describing a **control cell** and a **perturbation**, and
writes back a ranked list of genes that go up (`+GENE`) or down (`-GENE`). A small
dataset-specific **decoder** then turns that list into a predicted expression value and
log-fold change for about 20,000 genes. You never write the prompt yourself: the toolkit
builds it exactly as the model was trained.

## How a prediction works

```mermaid
flowchart LR
    A["Prompt<br/>fixed preamble<br/>+ perturbation<br/>+ control cell's top 1,000 genes<br/>+ the same genes after the dataset's mean shift"] --> B["CellGemma on one GPU<br/>writes +GENE -GENE ... in ranked order"]
    B --> C["Decoder (CPU, milliseconds)<br/>predicted expression and<br/>log-fold change for ~20,000 genes"]
```

**Cells as sentences.** A cell's expression profile is written as its genes ranked from most to
least expressed, a "cell sentence". Each of 19,881 human protein-coding gene symbols, such as
`CD274` or `MYC`, is a single token for the model.

**Mean shift and residual.** Each training dataset has a mean shift: the average change across
all perturbations in that dataset. The prompt includes the control cell after that shift, and
the model predicts the **residual**, the perturbation-specific change on top of it. The total
predicted log-fold change therefore includes a part every perturbation shares. **Compare
perturbations on the residual**, not only on the total change.

**The output is truncated by design.** The model writes about 2 tokens per gene (`+` and the
symbol). With `--max-new-tokens 1024` you get roughly the top 512 genes; 8,192 tokens is a
full-length prediction (Google's evaluation setting). On the cluster, full-length samples wrote a
median of about 1,800 genes and mostly ended before the limit, at about 7.6 times the GPU time of
1,024. A gene the model never wrote in a sample gets only the baseline value from the decoder for
that sample, so short outputs can leave readout genes unscored
([choosing the output length](screens.md#choosing-the-output-length)).

## Perturbations

| Type | What you supply | Example | Decoders |
|---|---|---|---|
| `drug` | name, SMILES, concentration and unit | Panobinostat, `Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1`, 0.5 uM | tahoe, sciplex, emeraldbay, l1000 |
| `knockdown` (CRISPRi) | gene symbol(s) | `MYC`, or `MYC+MAX` for a dual knockdown | k562, hepg2, jurkat, rpe1, vcc |
| `activation` (CRISPRa) | gene symbol(s) | `CEBPA` | norman |
| `cytokine` | the cytokine's gene symbol | `IFNG` | parse, dong |
| `clinical` | a treatment name | `anti-PD-1` | tisch |
| `raw` | pre-formatted perturbation text (advanced) | | any |

For genetic perturbations the toolkit adds the gene's **knowledge-graph sentence**, its
protein-interaction neighbors (for example `MYC functional MAX`), from the model's
`kg_sentences.json`. A gene without a sentence cannot be used; the screen check reports it.

Drug structures should be **RDKit canonical SMILES**. `cellgemma smiles Panobinostat` looks up a
drug in PubChem and canonicalizes the structure (this sends the drug name to PubChem). Drug
combinations separate names, SMILES and concentrations with `;`.

## Decoders

A decoder encodes one dataset's normalization. Decoders are **not interchangeable** across assay
types: a knockdown predicted with a drug decoder is meaningless. The screen check refuses that
mistake. Two decoders ship with 100 example control cells each, so you can start without your
own data.

| Decoder | Assay and context | Library depth | Bundled control cells |
|---|---|---:|---|
| `tahoe` | single-cell drug screen, about 50 cancer cell lines (Tahoe-100M) | 1,543 | 100 A549 lung cancer cells |
| `emeraldbay` | single-cell cancer pharmacology, targeted drugs and combinations | 1,988 | |
| `sciplex` | A549, K562 and MCF7 across concentrations (SciPlex 3) | 1,063 | |
| `l1000` | **bulk** LINCS L1000 drug screen; do not mix with single-cell data | n/a | |
| `k562` | K562 CRISPRi Perturb-seq | 12,142 | 100 K562 leukemia cells |
| `hepg2`, `jurkat`, `rpe1` | CRISPRi Perturb-seq in those lines | 12,142 | |
| `norman` | K562 single and pairwise CRISPRa | 12,441 | |
| `vcc` | embryonic stem cell knockdowns (Virtual Cell Challenge) | 52,343 | |
| `parse` | PBMCs from many donors stimulated with cytokines | 52,998 | |
| `dong` | PBMC single and combined cytokines | 2,856 | |
| `tisch` | patient tumor microenvironments under clinical therapies (pre-normalized) | n/a | |

`cellgemma info` prints this list. The default decoder is `tahoe`, so **pass `--decoder` for
anything that is not a drug.**

## Control cells

The control cell is the unperturbed starting state. You can use:

* a **bundled cell**: `--cell-index 0` to `99` for `tahoe` (A549) or `k562`;
* **your own cells**: a profile built from raw counts of your own single-cell data with
  `cellgemma preprocess` ([Your own control cells](own-cells.md)).

Inputs must be prepared exactly as the training data were: pseudobulked raw counts,
protein-coding genes, normalized to the decoder's library depth, log1p, uppercase HGNC symbols.
The preprocessing command does all of this; never hand-normalize.

## Replicates, sampling and seeds

CellGemma samples its output (temperature 0.7, top-p 0.95, top-k 64, Google's evaluation
settings), so two runs differ. Each **replicate** is an independent sample for the same prompt.
Run several (the batch scripts default to 10) and trust genes called in most of them. Replicate
spread measures how much the model's own output varies. It is **not** biological variability
and not a measure of accuracy.

A seed makes a run repeatable on the same hardware and software. Screens record the base seed
and each task's seed in their provenance files.

## How good is it?

Google reports that across 32 held-out test settings CellGemma recovered 49% of the achievable
signal on differential-expression correlation, against 33% for a mean-shift baseline, and beat
that baseline in every setting. There are no independent benchmarks yet. Selected results
(Pearson correlation of predicted versus measured change, higher is better):

| Dataset and split | CellGemma | Mean-shift baseline |
|---|---:|---:|
| Tahoe drugs, unseen perturbation | 0.56 | 0.26 |
| Tahoe drugs, unseen cell line | 0.73 | 0.59 |
| Norman CRISPRa, both genes seen | 0.74 | 0.53 |
| K562 knockdown, unseen perturbation | 0.45 | 0.34 |
| TISCH clinical, cross-study | 0.28 | 0.05 |
| Virtual Cell Challenge, unseen perturbation | 0.16 | 0.11 |

Performance depends on how close your question is to the training data. Check the
[model card](https://huggingface.co/google/cellgemma-e4b) and
[technical report](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf)
before relying on a new cell type or assay.

## Good uses

* **Drug prioritization**: rank a compound library by predicted effect on a pathway or target gene.
* **Antigen and checkpoint modulation**: drugs or knockdowns that raise a CAR T or antibody target
  (for example `CD274`, `B2M`, HLA genes) on cancer cells.
* **Target nomination**: genome-wide knockdown screens in K562, HepG2, Jurkat or RPE1.
* **Combination hypotheses**: dual knockdowns and drug pairs where lab data are sparse.
* **Mechanism of action**: compare a new compound's predicted signature with known drugs.
* **Cytokine biology**: predicted PBMC responses to cytokines and their combinations.

## Limits

* **Research use only.** Every prediction is a hypothesis for laboratory validation.
* **Outputs vary run to run.** Use replicates and look for consensus.
* **The decoder must match the assay.** New assay types need a retrained decoder.
* **Short outputs omit genes.** Check how often samples hit the token limit.
* **Totals include the shared mean shift.** Rank perturbations on residuals and on the screen's
  z-scores ([Reading the results](results.md)).

## Glossary

| Term | Meaning |
|---|---|
| Perturbation | what is done to the cell: a drug, knockdown, activation, cytokine or treatment |
| Control cell, control profile | the unperturbed starting state, as log1p-normalized expression |
| Decoder | small per-dataset network that turns ranked genes into numbers |
| Pseudobulk | counts summed over several cells to reduce noise |
| Mean shift | average change across a dataset's perturbations, shared by all of them |
| Residual | perturbation-specific change beyond the mean shift |
| LFC | log-fold change: predicted minus control, natural-log scale |
| Replicate, sample | one independent model output for the same prompt |
| Token | unit the model reads and writes; about 2 per predicted gene |
| Readout gene | a gene you choose to score and rank across a whole screen |
| Shard | one slice of a screen, run by one array task on one GPU |
| SMILES | text encoding of a chemical structure |
