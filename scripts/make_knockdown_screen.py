#!/usr/bin/env python3
"""Write a CRISPR knockdown (or activation) screen CSV for submit_screen.sh.

    # every gene the K562 decoder and the knowledge graph both know (about 18,000 rows)
    python scripts/make_knockdown_screen.py --decoder k562 --out genome_wide_k562.csv
    # a pilot: the first 40 of those genes
    python scripts/make_knockdown_screen.py --decoder k562 --limit 40 --out pilot_k562.csv
    # your own gene list (one symbol per line, # comments allowed)
    python scripts/make_knockdown_screen.py --decoder k562 --genes-file my_genes.txt --out mine.csv

Needs the model helper files (CELLGEMMA_MODEL_DIR). A gene is kept only if it has a
knowledge-graph sentence (the prompt needs one) and is in the decoder's gene list.
"""

import argparse
import csv
import sys

from cellgemma_kit import AssetStore
from cellgemma_kit.constants import DECODERS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoder", required=True, choices=[d.name for d in DECODERS.values()
                                                          if d.perturbation_field in ("knockdown", "activation")])
    ap.add_argument("--out", required=True)
    ap.add_argument("--genes-file", help="Only these genes (one HGNC symbol per line)")
    ap.add_argument("--limit", type=int, help="Keep the first N genes (alphabetical), for a pilot")
    args = ap.parse_args()

    store = AssetStore.from_env()
    known = set(store.kg_sentences()) & set(store.decoder(args.decoder).genes)
    if args.genes_file:
        with open(args.genes_file) as fh:
            wanted = [line.split("#")[0].strip().upper() for line in fh]
        wanted = list(dict.fromkeys(g for g in wanted if g))
        skipped = [g for g in wanted if g not in known]
        if skipped:
            print(f"Skipping {len(skipped)} gene(s) without a knowledge-graph sentence or decoder entry: "
                  f"{', '.join(skipped[:20])}{' ...' if len(skipped) > 20 else ''}", file=sys.stderr)
        genes = [g for g in wanted if g in known]
    else:
        genes = sorted(known)
    if args.limit:
        genes = genes[:args.limit]
    if not genes:
        sys.exit("No genes to write.")
    kind = DECODERS[args.decoder].perturbation_field
    prefix = "kd" if kind == "knockdown" else "act"
    with open(args.out, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "type", "genes"])
        writer.writerows([f"{prefix}_{g}", kind, g] for g in genes)
    print(f"Wrote {len(genes):,} {kind} rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
