"""``cellgemma`` command-line interface.

Examples::

    # Panobinostat on a bundled A549 cell, with vLLM on this node's GPU
    cellgemma predict --backend vllm --hf-model "$CELLGEMMA_MODEL_DIR" \\
        --drug Panobinostat --smiles 'Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1' \\
        --concentration 0.5 --replicates 3 --max-new-tokens 1024

    # MYC knockdown on a bundled K562 control cell
    cellgemma predict --backend vllm --decoder k562 --knockdown MYC

    # A screen from a CSV, resumable, in a SLURM batch job
    cellgemma screen --backend vllm --perturbations compounds.csv \\
        --replicates 10 --readout GPNMB --out results/screen1

    # Your own control cells from an .h5ad file
    cellgemma preprocess --h5ad screen.h5ad --decoder tahoe --control-key treatment \\
        --control-value DMSO --layer counts --out my_control.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .backends import SamplingConfig, make_backend
from .constants import DECODERS, DEFAULT_MAX_NEW_TOKENS, MODEL_ID
from .controls import ControlProfile, list_bundled_controls
from .hub import AssetStore


def _add_backend_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("backend")
    g.add_argument("--backend", default=os.environ.get("CELLGEMMA_BACKEND", "openai"),
                   choices=["openai", "transformers", "vllm", "mlx", "mock"],
                   help="vllm = in-process engine on this GPU; openai = a vLLM server; default from CELLGEMMA_BACKEND")
    g.add_argument("--base-url", default=os.environ.get("CELLGEMMA_BASE_URL", "http://localhost:8000/v1"))
    g.add_argument("--api-key-env", default="CELLGEMMA_API_KEY",
                   help="Name of the environment variable holding the API key (never pass keys on the command line)")
    g.add_argument("--model", default=os.environ.get("CELLGEMMA_MODEL", "cellgemma-e4b"), help="Served model name (openai backend)")
    g.add_argument("--mode", default="chat", choices=["chat", "completions"], help="OpenAI endpoint style")
    g.add_argument("--max-concurrency", type=int, default=16)
    g.add_argument("--hf-model", default=os.environ.get("CELLGEMMA_HF_MODEL") or os.environ.get("CELLGEMMA_MODEL_DIR") or MODEL_ID,
                   help="Model id or local path for transformers / vllm backends")
    g.add_argument("--load-in-4bit", action="store_true", help="transformers backend: 4-bit (demo only)")
    g.add_argument("--gpu-memory-utilization", type=float, default=0.90, help="vllm backend")
    g.add_argument("--mlx-model", default=os.environ.get("CELLGEMMA_MLX_MODEL"), help="MLX model path (mlx backend)")


def _add_sampling_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("sampling")
    g.add_argument("--replicates", type=int, default=3, help="Independent samples per perturbation (default 3)")
    g.add_argument("--max-new-tokens", type=int, default=1024,
                   help=f"1024 ~ top 512 genes (fast); {DEFAULT_MAX_NEW_TOKENS} = full length as in Google's evaluation")
    g.add_argument("--temperature", type=float, default=0.7)
    g.add_argument("--seed", type=int, default=None)


def _add_control_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("control cell")
    g.add_argument("--decoder", choices=list(DECODERS), help="Defaults to the profile decoder or tahoe for bundled cells")
    g.add_argument("--cell-index", type=int, default=0, help="Bundled control cell index (tahoe, k562)")
    g.add_argument("--control-json", help="Control profile JSON from `cellgemma preprocess`")


def _backend(args: argparse.Namespace):
    if args.backend == "openai":
        import httpx

        key = os.environ.get(args.api_key_env, "")
        url = httpx.URL(args.base_url)
        if key and url.scheme != "https" and not (
                url.scheme == "http" and url.host in {"localhost", "127.0.0.1", "::1"}):
            raise ValueError("Use HTTPS or a loopback SSH tunnel when sending an API key.")
        return make_backend("openai", base_url=args.base_url, api_key=key,
                            model=args.model, mode=args.mode, max_concurrency=args.max_concurrency)
    if args.backend == "transformers":
        return make_backend("transformers", model_id=args.hf_model, load_in_4bit=args.load_in_4bit)
    if args.backend == "vllm":
        return make_backend("vllm", model=args.hf_model, gpu_memory_utilization=args.gpu_memory_utilization)
    if args.backend == "mlx":
        if not args.mlx_model:
            sys.exit("--mlx-model (or CELLGEMMA_MLX_MODEL) is required for the mlx backend")
        return make_backend("mlx", model_path=os.path.expanduser(args.mlx_model))
    if args.backend != "mock":
        raise ValueError(f"Unknown backend {args.backend!r}")
    print("MOCK OUTPUT - synthetic data only", file=sys.stderr)
    return make_backend("mock")


def _control(cg, args: argparse.Namespace) -> ControlProfile:
    if args.control_json:
        return ControlProfile.load(args.control_json, cg.store, decoder=args.decoder)
    return cg.control(args.decoder or "tahoe", args.cell_index)


def _sampling(args: argparse.Namespace) -> SamplingConfig:
    return SamplingConfig(temperature=args.temperature, max_new_tokens=args.max_new_tokens, seed=args.seed)


def _perturbation(cg, args: argparse.Namespace):
    if args.drug:
        if not (args.smiles and args.concentration):
            sys.exit("--drug needs --smiles and --concentration")
        return cg.drug(args.drug, args.smiles, args.concentration, args.unit)
    if args.knockdown:
        return cg.knockdown(*args.knockdown)
    if args.activation:
        return cg.activation(*args.activation)
    if args.cytokine:
        return cg.cytokine(*args.cytokine)
    if args.clinical:
        return cg.clinical(args.clinical)
    if args.raw_text:
        return cg.raw(Path(args.raw_text).read_text() if Path(args.raw_text).exists() else args.raw_text)
    sys.exit("Specify a perturbation: --drug, --knockdown, --activation, --cytokine, --clinical or --raw-text")


def _add_perturbation_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("perturbation (choose one)")
    g.add_argument("--drug", help="Drug name")
    g.add_argument("--smiles", help="Verified SMILES (for example from PubChem)")
    g.add_argument("--concentration", help="Number, in --unit (default uM)")
    g.add_argument("--unit", default="uM")
    g.add_argument("--knockdown", nargs="+", metavar="GENE", help="One gene, or several for a combination")
    g.add_argument("--activation", nargs="+", metavar="GENE", help="CRISPRa (norman decoder)")
    g.add_argument("--cytokine", nargs="+", metavar="GENE", help="Cytokine gene symbol(s), e.g. IFNG")
    g.add_argument("--clinical", help="Clinical treatment name (tisch decoder)")
    g.add_argument("--raw-text", help="Pre-formatted perturbation text, or a file containing it")


# ------------------------------------------------------------------ commands
def cmd_info(args: argparse.Namespace) -> None:
    print(f"cellgemma_kit {__version__}   model: {MODEL_ID}\n")
    print(f"{'decoder':<11} {'modality':<15} {'dataset':<32} {'field':<11} {'depth S':>8}  bundled")
    for d in DECODERS.values():
        depth = str(d.library_depth) if d.library_depth else "-"
        print(f"{d.name:<11} {d.modality:<15} {d.dataset:<32} {d.perturbation_field:<11} {depth:>8}  "
              f"{'yes' if d.bundled_controls else ''}")
    if args.controls:
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "cell_ids"}
                          for k, v in list_bundled_controls(AssetStore.from_env()).items()}, indent=2))


def cmd_kg(args: argparse.Namespace) -> None:
    print(AssetStore.from_env().kg_sentence(args.gene))


def cmd_prompt(args: argparse.Namespace) -> None:
    from .pipeline import CellGemma
    from .prompts import wrap_turn

    cg = CellGemma(make_backend("mock"))
    bundle = cg.prompt(_perturbation(cg, args), _control(cg, args))
    print(wrap_turn(bundle.prompt) if args.wrapped else bundle.prompt)


def cmd_predict(args: argparse.Namespace) -> None:
    from .pipeline import CellGemma

    cg = CellGemma(_backend(args))
    control = _control(cg, args)
    pert = _perturbation(cg, args)
    print(f"Predicting {pert.label} on {control.decoder}:{control.cell_id} "
          f"({args.replicates} replicate(s), max {args.max_new_tokens} tokens)...", file=sys.stderr)
    result = cg.predict(pert, control, args.replicates, _sampling(args))
    if args.out:
        Path(args.out).write_text(json.dumps(result.to_dict(top=args.top, include_vectors=True), indent=2))
        print(f"Wrote {args.out}", file=sys.stderr)
    _print_table(result.gene_table(args.top))
    for g in args.readout or []:
        print(f"\nReadout {g.upper()}: {json.dumps(result.readout(g))}")


def check_screen(args: argparse.Namespace) -> None:
    """Validate a screen definition without a model, so a batch job fails before it queues."""
    from collections import Counter

    from .pipeline import CellGemma
    from .screen import read_perturbation_csv, validate_screen

    try:
        cg = CellGemma(make_backend("mock"))
        control = _control(cg, args)
        perts = []
        for line, row in enumerate(read_perturbation_csv(args.perturbations), start=2):
            try:
                pert = cg.from_spec(row)
                cg.prompt(pert, control)
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{args.perturbations} line {line} (id {row.get('id') or '-'}): {exc}") from exc
            perts.append(pert)
        validate_screen(perts, control, args.readout or [], args.replicates, args.chunk_size)
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f"Screen check failed: {exc}")
    expected = DECODERS[control.decoder].perturbation_field
    kinds = Counter(p.kind for p in perts)
    mismatched = {k: n for k, n in kinds.items() if k not in (expected, "raw")}
    if mismatched and not args.allow_decoder_mismatch:
        matching = [d.name for d in DECODERS.values() if d.perturbation_field in mismatched]
        sys.exit(f"Screen check failed: decoder {control.decoder} expects {expected} perturbations, but the CSV has "
                 f"{', '.join(f'{n} {k}' for k, n in mismatched.items())}. Choose a matching --decoder "
                 f"({', '.join(matching)}) or pass --allow-decoder-mismatch.")
    print(f"Screen check passed: {len(perts)} perturbation{'s' if len(perts) != 1 else ''} "
          f"({', '.join(f'{n} {k}' for k, n in kinds.items())}) "
          f"on {control.decoder}:{control.cell_id}, {args.replicates} replicate(s) of up to {args.max_new_tokens} "
          f"tokens, readouts: {' '.join(g.upper() for g in args.readout or []) or 'none'}. "
          f"At most {len(perts) * args.replicates * args.max_new_tokens:,} output tokens.")


def cmd_screen(args: argparse.Namespace) -> None:
    from .pipeline import CellGemma
    from .screen import read_perturbation_csv, run_screen

    if args.check:
        check_screen(args)
        return
    if not args.out:
        sys.exit("cellgemma screen: --out is required")
    cg = CellGemma(_backend(args))
    control = _control(cg, args)
    perts = [cg.from_spec(row) for row in read_perturbation_csv(args.perturbations)]

    def progress(done: int, total: int) -> None:
        print(f"[screen] {done}/{total} perturbations complete", file=sys.stderr, flush=True)

    summary = run_screen(cg, perts, control, args.out, replicates=args.replicates, sampling=_sampling(args),
                         readout_genes=args.readout or [], chunk_size=args.chunk_size,
                         save_vectors=not args.no_vectors, progress=progress,
                         extra_provenance={"command": " ".join(sys.argv)})
    print(f"Summary: {summary}")


def cmd_preprocess(args: argparse.Namespace) -> None:
    from .preprocess import profiles_from_anndata

    profiles = profiles_from_anndata(
        args.h5ad, args.decoder, control_key=args.control_key, control_values=args.control_value,
        layer=args.layer, use_raw=args.use_raw, gene_symbol_column=args.gene_symbol_column,
        mode=args.mode, k=args.k, max_profiles=args.max_profiles, library_depth=args.library_depth,
        seed=args.seed, id_prefix=args.id_prefix,
    )
    out = Path(args.out)
    if len(profiles) == 1:
        profiles[0].save(out)
        written = [out]
    else:
        out.mkdir(parents=True, exist_ok=True)
        written = [p.save(out / f"{p.cell_id}.json") for p in profiles]
    meta = profiles[0].metadata
    print(f"Wrote {len(written)} control profile(s) to {out}")
    print(f"Decoder gene coverage: {meta['decoder_gene_coverage']:.1%} "
          f"({meta['decoder_genes_matched']}/{meta['decoder_genes']}); "
          f"counts kept in decoder genes: {meta['fraction_counts_in_decoder_genes']:.1%}")
    if meta["decoder_gene_coverage"] < 0.7:
        print("WARNING: under 70% of decoder genes matched. Check that var names are HGNC symbols.", file=sys.stderr)


def cmd_smiles(args: argparse.Namespace) -> None:
    from .chem import canonical_smiles, pubchem_smiles

    for name in args.names:
        if args.from_smiles:
            print(f"{name}\t{canonical_smiles(name)}")
            continue
        info = pubchem_smiles(name, canonicalize=not args.no_canonical)
        print(f"{info['name']}\tCID {info['cid']}\t{info['smiles']}")


def cmd_shard(args: argparse.Namespace) -> None:
    from .screen import shard_csv

    paths = shard_csv(args.csv, args.shards, args.out)
    print(f"Wrote {len(paths)} shards to {args.out}. Submit with: sbatch --array=0-{len(paths) - 1} ...")


def cmd_merge(args: argparse.Namespace) -> None:
    from .screen import merge_screens

    print(f"Summary: {merge_screens(args.shard_dirs, args.out, args.readout or [])}")


def _queued_jobs(run_dir: str | Path) -> list[dict[str, str]] | None:
    """The run's jobs still in the SLURM queue, from its jobs.log and ``squeue``.

    Returns None when that cannot be known (no jobs.log, no squeue, or squeue failed). The job
    calling this (for example the merge job) is left out.
    """
    log = Path(run_dir) / "jobs.log"
    if not log.is_file() or not shutil.which("squeue"):
        return None
    ids = set(re.findall(r"(?:array|merge)=(\d+)", log.read_text()))
    try:
        out = subprocess.run(["squeue", "--me", "--noheader", "--format=%F|%i|%T|%R"],
                             capture_output=True, text=True, timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    me = os.environ.get("SLURM_JOB_ID")
    jobs = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split("|")]
        if len(parts) == 4 and parts[0] in ids and me not in (parts[0], parts[1]):
            jobs.append({"job": parts[1], "state": parts[2], "where": parts[3]})
    return jobs


def cmd_status(args: argparse.Namespace) -> None:
    from .screen import screen_status

    try:
        status = screen_status(args.run_dir)
    except (ValueError, OSError) as exc:
        sys.exit(f"screen-status: {exc}")
    if args.incomplete:
        print(",".join(str(t) for t in status["incomplete"]))
    elif args.json:
        print(json.dumps(status, indent=2))
    else:
        print(f"{'task':<6}{'done':>8}{'of':>8}  state")
        for t in status["tasks"]:
            print(f"{t['task']:<6}{t['done']:>8}{t['expected']:>8}  {t['state']}")
        print(f"\n{status['done']:,} of {status['expected']:,} perturbations done in {len(status['tasks'])} task(s).")
        queued = None if status["merged"] else _queued_jobs(args.run_dir)
        if queued:
            print("\nJobs of this run in the queue:")
            for j in queued:
                print(f"  {j['job']:<16}{j['state']:<12}{j['where']}")
        if status["merged"]:
            print(f"Merged results: {Path(args.run_dir) / 'merged' / 'summary.csv'}")
        elif status["complete"]:
            print("All tasks are done. The merge job writes merged/summary.csv when it runs.")
        elif queued:
            print("Tasks are still queued or running. Check again later; the merge job writes "
                  "merged/summary.csv when they finish.")
        elif queued == []:
            print(f"Unfinished tasks: {','.join(map(str, status['incomplete']))}, and no job of this run is in "
                  "the queue. Read their logs, then resubmit them with: slurm/submit_screen.sh --resume " + str(args.run_dir))
        else:
            print(f"Unfinished tasks: {','.join(map(str, status['incomplete']))}. If no job for this run is still "
                  "queued or running, resubmit them with: slurm/submit_screen.sh --resume " + str(args.run_dir))
    if args.require_complete and not status["complete"]:
        sys.exit(1)


def _print_table(rows: list[dict[str, Any]]) -> None:
    print(f"\n{'dir':<5}{'gene':<12}{'freq':>6}{'rank':>7}{'mean LFC':>11}{'sd':>9}")
    for r in rows:
        sd = "not estimated" if r["sd_lfc"] is None else f"{r['sd_lfc']:.4f}"
        print(f"{r['direction']:<5}{r['gene']:<12}{r['frequency']:>6.2f}{r['mean_rank']:>7.1f}"
              f"{r['mean_lfc']:>11.4f} {sd:>8}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cellgemma", description="CellGemma toolkit (research use only)")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("info", help="List decoders (and bundled control cells with --controls)")
    p.add_argument("--controls", action="store_true")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("kg", help="Print a gene's knowledge-graph sentence")
    p.add_argument("gene")
    p.set_defaults(func=cmd_kg)

    p = sub.add_parser("prompt", help="Print the exact prompt that would be sent (no model needed)")
    _add_control_args(p)
    _add_perturbation_args(p)
    p.add_argument("--wrapped", action="store_true", help="Include the Gemma 4 turn wrapper")
    p.set_defaults(func=cmd_prompt)

    p = sub.add_parser("predict", help="Predict one perturbation")
    _add_backend_args(p)
    _add_control_args(p)
    _add_perturbation_args(p)
    _add_sampling_args(p)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--readout", nargs="*", metavar="GENE", help="Report LFC for these genes")
    p.add_argument("--out", help="Write full JSON result (with LFC vectors) here")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("screen", help="Run a resumable screen from a CSV of perturbations")
    _add_backend_args(p)
    _add_control_args(p)
    _add_sampling_args(p)
    p.add_argument("--perturbations", required=True, help="CSV: id,type,name,smiles,concentration,unit,genes,text")
    p.add_argument("--readout", nargs="*", metavar="GENE", help="Genes to score across the screen (e.g. GPNMB)")
    p.add_argument("--out", help="Output directory (re-run the same command to resume); required unless --check")
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--no-vectors", action="store_true", help="Skip saving full LFC vectors")
    p.add_argument("--check", action="store_true",
                   help="Only validate the CSV, control, decoder and readouts (no model); --out is ignored")
    p.add_argument("--allow-decoder-mismatch", action="store_true",
                   help="--check: accept rows whose type differs from the decoder's perturbation type")
    p.set_defaults(func=cmd_screen)

    p = sub.add_parser("smiles", help="Look up verified SMILES in PubChem (RDKit-canonicalized)")
    p.add_argument("names", nargs="+", help="Drug names (sent to PubChem), or SMILES with --from-smiles")
    p.add_argument("--no-canonical", action="store_true", help="Return PubChem's SMILES unchanged")
    p.add_argument("--from-smiles", action="store_true", help="Only canonicalize the given SMILES locally")
    p.set_defaults(func=cmd_smiles)

    p = sub.add_parser("shard", help="Split a screen CSV into N shards for a SLURM array job")
    p.add_argument("csv")
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_shard)

    p = sub.add_parser("merge-screens", help="Merge shard outputs and recompute screen-wide z-scores")
    p.add_argument("shard_dirs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--readout", nargs="*", metavar="GENE")
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("screen-status", help="Show progress of a sharded SLURM screen folder")
    p.add_argument("run_dir")
    p.add_argument("--json", action="store_true", help="Machine-readable output")
    p.add_argument("--incomplete", action="store_true", help="Print only unfinished task numbers, comma-separated")
    p.add_argument("--require-complete", action="store_true", help="Exit with status 1 unless every task is done")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("preprocess", help="Build control profile(s) from an .h5ad of raw counts")
    p.add_argument("--h5ad", required=True)
    p.add_argument("--decoder", required=True, choices=list(DECODERS))
    p.add_argument("--control-key", help="obs column that marks controls (e.g. treatment)")
    p.add_argument("--control-value", nargs="+", help="Value(s) in that column for control cells (e.g. DMSO)")
    p.add_argument("--layer", help="Layer with raw counts (default: X)")
    p.add_argument("--use-raw", action="store_true", help="Use adata.raw")
    p.add_argument("--gene-symbol-column", help="var column with HGNC symbols if var_names are Ensembl IDs")
    p.add_argument("--mode", choices=["pool", "micro"], default="pool")
    p.add_argument("--k", type=int, help="Cells per micro-pseudobulk")
    p.add_argument("--max-profiles", type=int)
    p.add_argument("--library-depth", type=float, help="Override target library size")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--id-prefix", default="control")
    p.add_argument("--out", required=True, help="JSON file (pool) or directory (micro)")
    p.set_defaults(func=cmd_preprocess)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
