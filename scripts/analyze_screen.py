#!/usr/bin/env python3
"""Summarize a merged CellGemma screen: run quality, then the perturbations that called each readout gene.

    python scripts/analyze_screen.py runs/drugs --readout CD274 --top 10
    python scripts/analyze_screen.py runs/kd --readout GYPB --top 25 --csv top_gypb.csv

For each readout gene it separates perturbations whose samples called the gene (up or down)
from those that never did, which carry only the shared baseline. Called perturbations are
ranked by the screen-wide z-score when most perturbations called the gene, otherwise by their
mean residual (the change beyond the shared baseline): z-scores are standardized across all
rows, so when many rows are baseline-only the called ones are shifted and can even be negative
for a gene called up. Accepts the run folder or its merged folder. Needs pandas.
See docs/results.md for the column definitions.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# Rank by z-score only when at most this share of perturbations never called the gene.
MAX_BASELINE_SHARE_FOR_Z = 0.25


def plural(n, word):
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def readout(df, gene, top):
    """Print one readout gene's results and return the ranked called perturbations."""
    for col in ("mean_residual", "frac_down", "mean_lfc"):  # older exports can lack some columns
        if f"{gene}_{col}" not in df.columns:
            df[f"{gene}_{col}"] = float("nan")
    baseline_only = df[f"{gene}_baseline_only"].astype(str).str.lower() == "true"
    called, base = df[~baseline_only], df[baseline_only]
    zcol, rcol = f"{gene}_z", f"{gene}_mean_residual"
    show = ["id", "label", f"{gene}_frac_up", f"{gene}_frac_down", rcol, f"{gene}_mean_lfc", zcol]
    print(f"\n{gene}: called in {len(called):,} of {plural(len(df), 'perturbation')}", end="")
    if len(base):
        print(f"; never called in {len(base):,}, which carry only the shared baseline "
              f"(mean log-fold change {base[f'{gene}_mean_lfc'].median():.4f})")
    else:
        print()
    if called.empty:
        print(f"  The model never wrote {gene} in its gene lists, so there is nothing to rank. Use longer outputs "
              "(--max-new-tokens 8192 is full length) or a readout gene the model calls (see top_up and top_down).")
        return called[show]
    use_z = called[zcol].notna().all() and len(base) / len(df) <= MAX_BASELINE_SHARE_FOR_Z
    if use_z:
        ranked = called.sort_values(zcol, ascending=False)
        print("  Ranked by z-score: how consistently each perturbation changes the gene, relative to this screen.")
    else:
        ranked = called.sort_values(rcol, ascending=False)
        reason = ("one sample per perturbation gives no z-scores" if called[zcol].isna().all() else
                  f"{len(base):,} of {len(df):,} perturbations never called {gene}, which shifts the z-scores "
                  "of the called ones")
        print(f"  Ranked by mean residual, not z-score: {reason}.")
    ranked = ranked[show]
    if len(ranked) <= 2 * top:
        print(ranked.to_string(index=False))
    else:
        print(f"  Top {top}:")
        print(ranked.head(top).to_string(index=False))
        print(f"  Bottom {top}:")
        print(ranked.tail(top).iloc[::-1].to_string(index=False))
    return ranked


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("merged", type=Path, help="The run folder or its merged folder (any screen folder with summary.csv)")
    ap.add_argument("--readout", nargs="+", default=[], help="Readout genes (default: all in the summary)")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--csv", help="Also write the ranked called perturbations for the first readout gene here")
    args = ap.parse_args()

    summary = next((d / "summary.csv" for d in (args.merged, args.merged / "merged") if (d / "summary.csv").is_file()), None)
    if summary is None:
        run = args.merged.parent if args.merged.name == "merged" else args.merged
        if (run / "shards").is_dir():
            sys.exit(f"No merged results yet in {run / 'merged'}. The merge job writes them after every task "
                     f"finishes. Check progress with:\n  squeue -u $USER\n  cellgemma screen-status {run}")
        sys.exit(f"No summary.csv in {args.merged}. Give a screen's run folder or its merged folder.")
    df = pd.read_csv(summary)
    print(f"{plural(len(df), 'perturbation')}, {int(df['n_replicates'].iloc[0])} sample(s) each, backend "
          f"{', '.join(df['backend'].unique())}")
    print(f"Genes called per sample: median {df['mean_genes_called'].median():.0f}. "
          f"Samples that hit the token limit: {df['frac_truncated'].mean():.0%} "
          "(truncated lists can omit genes of interest).")
    if (df["backend"] == "mock").any():
        print("WARNING: mock backend. These are synthetic numbers, not predictions.")

    readouts = [g.upper() for g in args.readout] or [c[:-8] for c in df.columns if c.endswith("_frac_up")]
    missing = [g for g in readouts if f"{g}_z" not in df.columns]
    if missing:
        sys.exit(f"No scores for {', '.join(missing)}. Readouts must be chosen when the screen is submitted.")
    if not readouts:
        print("No readout genes in this screen. Use the top_up and top_down columns, or load the vectors "
              "with cellgemma_kit.screen.load_vectors.")
        return 0
    print("\nfrac_up, frac_down: share of samples that called the gene up or down, versus the control cell.\n"
          "mean_residual: change beyond the shared baseline that every perturbation starts from; positive means\n"
          "a larger increase (or smaller decrease) than the typical perturbation. Changes of a few hundredths\n"
          "are small. These are model predictions and consistency scores, not tests of significance.")
    for gene in readouts:
        ranked = readout(df, gene, args.top)
        if args.csv and gene == readouts[0]:
            ranked.to_csv(args.csv, index=False)
            print(f"Wrote {len(ranked):,} ranked rows to {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
