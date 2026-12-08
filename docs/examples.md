# Worked examples

Complete examples, from one drug to a genome-wide screen. Each is submitted from maestro and
needs no GPU until it runs. Do the [setup](setup.md) and [GPU check](check-gpu.md) first. In
each new login shell:

```bash
cd ~/cellgemma-fh-slurm
module purge
source slurm/env.sh && cellgemma_activate
RUNS=/fh/fast/lastname_f/cellgemma/runs/$USER
```

## 1. One drug on one cell

```bash
sbatch slurm/predict_one.sbatch
```

Predicts Panobinostat (0.5 uM, an HDAC inhibitor) on a bundled A549 lung cancer cell with three
1,024-token samples and writes `results/panobinostat-JOBID.json`. The log
(`cellgemma-predict-JOBID.out`) ends with the top 25 genes. Expect histone and HDAC-inhibitor
response genes such as `H1-0`, `H3-3B` and `DHRS2` near the top. Details:
[your first batch job](first-job.md).

## 2. A drug mechanism screen

Fourteen approved drugs with different mechanisms (HDAC, MEK, proteasome, BCL-2, CDK4/6,
PARP and others), ten samples each, scored on two immune genes:

```bash
slurm/submit_screen.sh --csv examples/screens/drug_screen_example.csv --out $RUNS/drugs \
  --shards 2 --decoder tahoe --replicates 10 --readout "CD274 B2M"
# later: progress per task and the run's jobs in the queue
cellgemma screen-status $RUNS/drugs
# once screen-status says "Merged results":
python scripts/analyze_screen.py $RUNS/drugs --top 5
```

`scripts/analyze_screen.py` shows, for CD274 (PD-L1) and B2M, which drugs' samples called the gene
and how they rank. In the first cluster run (December 2026) the model never wrote CD274 within
1,024 tokens for any drug. It called B2M up for four drugs (Erlotinib, Decitabine, Dasatinib and
Trametinib), but their residuals were within 0.02 of the shared baseline: no strong drug-specific
change at this output length. To probe genes outside the top ~512, rerun with
`--max-new-tokens 8192`. To see whether drugs with the same mechanism look alike, load the residual
vectors with
`cellgemma_kit.screen.load_vectors("$RUNS/drugs/merged", field="mean_residual")`; the heatmap and
similarity cells of `notebooks/02_virtual_drug_screen.ipynb` show one way to plot them.

## 3. CRISPR knockdowns in K562

Twenty single and two dual knockdowns, asking which genes hold back erythroid maturation. MYC
and its partner MAX should rank high for induction of GYPB and HBG2:

```bash
slurm/submit_screen.sh --csv examples/screens/k562_knockdown_example.csv --out $RUNS/k562_small \
  --shards 1 --decoder k562 --replicates 10 --readout "GYPB HBG2"
```

The `--decoder k562` matters. Without it the default `tahoe` drug decoder is used, and the check
stops with `decoder tahoe expects drug perturbations`.

## 4. A genome-wide knockdown screen

First time a 20-gene pilot:

```bash
python scripts/make_knockdown_screen.py --decoder k562 --limit 20 --out pilot_k562.csv
slurm/submit_screen.sh --csv pilot_k562.csv --out $RUNS/k562_pilot --shards 1 \
  --decoder k562 --replicates 10 --readout GYPB
# when it finishes: median seconds per perturbation on an L40S
python -c "import pandas as pd; print(pd.read_csv('$RUNS/k562_pilot/merged/summary.csv')['seconds_per_perturbation'].median())"
```

Then size and prepare the full screen (18,238 genes):

```bash
python scripts/make_knockdown_screen.py --decoder k562 --out genome_wide_k562.csv
slurm/submit_screen.sh --csv genome_wide_k562.csv --out $RUNS/k562_genome --shards 16 \
  --decoder k562 --replicates 10 --readout GYPB --no-vectors --time 24:00:00 --dry-run
```

`--dry-run` prepares the folder and shows the `sbatch` commands without submitting. Check that
perturbations per shard x seconds per perturbation fits comfortably in the time limit (18,238 / 16
is about 1,140 per shard), then submit it:

```bash
slurm/submit_screen.sh --resume $RUNS/k562_genome
```

`--no-vectors` keeps the output small (readouts and top genes only). Leave it out if you need
every gene's predicted change for every knockdown.

## 5. Dose response

```bash
slurm/submit_screen.sh --csv examples/screens/dose_response_example.csv --out $RUNS/dose \
  --shards 1 --replicates 5 --readout "MDM2 CA12"
```

Panobinostat from 10 nM to 5 uM. Check whether MDM2 and CA12 move further from baseline as the
concentration rises.

## 6. Your own control cells

```bash
H5AD=/fh/fast/lastname_f/data/a549_screen.h5ad DECODER=tahoe CONTROL_KEY=treatment CONTROL_VALUE=DMSO \
  LAYER=counts OUT=$RUNS/controls/a549_dmso.json sbatch slurm/preprocess_control.sbatch
# after it finishes, check the gene coverage in cellgemma-preprocess-JOBID.out, then:
slurm/submit_screen.sh --csv examples/screens/drug_screen_example.csv --out $RUNS/drugs_own \
  --shards 2 --control-json $RUNS/controls/a549_dmso.json --replicates 10 --readout CD274
```

Details: [your own control cells](own-cells.md).

## 7. When something goes wrong

```bash
cellgemma screen-status $RUNS/k562_genome             # which tasks are unfinished
less $RUNS/k562_genome/logs/screen-ARRAYID_7.out      # why task 7 stopped
slurm/submit_screen.sh --resume $RUNS/k562_genome
```

`--resume` reruns only unfinished tasks, skips perturbations that already finished, and submits a
new merge job. It refuses while jobs of the run are still queued or running.

## 8. Test the pipeline without the model

Add `--backend mock` to any `submit_screen.sh` command to run the whole workflow (check, shard,
array, merge) in a few minutes without loading the model. It still requests the GPU partition.
Its numbers are synthetic and labeled `mock` in every file:

```bash
slurm/submit_screen.sh --csv examples/screens/drug_screen_example.csv --out $RUNS/mocktest \
  --shards 2 --replicates 2 --backend mock
```
