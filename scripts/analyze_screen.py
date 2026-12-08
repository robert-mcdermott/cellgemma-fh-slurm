#!/usr/bin/env python3
"""Summarize a merged CellGemma screen: run quality, then the top hits for each readout gene.

    python scripts/analyze_screen.py runs/drugs/merged --readout CD274 --top 10
    python scripts/analyze_screen.py runs/kd/merged --readout GYPB --top 25 --csv top_gypb.csv

Hits are ranked by the readout's screen-wide z-score of the replicate t-statistic. Rows where
the model never called the readout gene (baseline_only) have no z-score and are listed
separately: their value comes only from the dataset baseline. Needs pandas.
See docs/results.md for the column definitions.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("merged", type=Path, help="The run folder or its merged folder (any screen folder with summary.csv)")
    ap.add_argument("--readout", nargs="+", default=[], help="Readout genes (default: all in the summary)")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--csv", help="Also write the ranked hits for the first readout gene here")
    args = ap.parse_args()

    summary = next((d / "summary.csv" for d in (args.merged, args.merged / "merged") if (d / "summary.csv").is_file()), None)
    if summary is None:
        run = args.merged.parent if args.merged.name == "merged" else args.merged
        if (run / "shards").is_dir():
            sys.exit(f"No merged results yet in {run / 'merged'}. The merge job writes them after every task "
                     f"finishes. Check progress with:\n  squeue -u $USER\n  cellgemma screen-status {run}")
        sys.exit(f"No summary.csv in {args.merged}. Give a screen's run folder or its merged folder.")
    df = pd.read_csv(summary)
    print(f"{len(df):,} perturbations, {int(df['n_replicates'].iloc[0])} replicate(s) each, backend "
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
    cols = ["id", "label"]
    for gene in readouts:
        scored = df[df[f"{gene}_z"].notna()].sort_values(f"{gene}_z", ascending=False)
        show = cols + [f"{gene}_z", f"{gene}_mean_lfc", f"{gene}_frac_up", f"{gene}_frac_down"]
        print(f"\n{gene}: {len(scored):,} scored, {int(df[f'{gene}_baseline_only'].sum()):,} baseline-only")
        if args.csv and gene == readouts[0]:
            scored[show].to_csv(args.csv, index=False)
            print(f"Wrote {len(scored):,} ranked rows to {args.csv}")
        if scored.empty:
            print("  No perturbation has a z-score (one replicate per perturbation, or never called).")
            continue
        if len(scored) <= 2 * args.top:
            print(f"All scored perturbations, highest {gene} z-score first:")
            print(scored[show].to_string(index=False))
            continue
        print(f"Highest {gene} z-scores (increase relative to the rest of the screen):")
        print(scored.head(args.top)[show].to_string(index=False))
        print(f"Lowest {gene} z-scores (decrease relative to the rest of the screen):")
        print(scored.tail(args.top).iloc[::-1][show].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
