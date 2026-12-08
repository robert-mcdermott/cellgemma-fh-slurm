#!/usr/bin/env python3
"""Measure CellGemma throughput on a vLLM server, for capacity planning.

    export CELLGEMMA_API_KEY=...
    python scripts/benchmark_vllm.py --base-url http://127.0.0.1:18000/v1 \\
        --concurrency 1 8 32 64 --max-tokens 1024 --out bench_l40s.json

For each concurrency level it sends that many simultaneous, realistic CellGemma requests
(different bundled control cells and drugs, ~4,100-4,500 prompt tokens each) and reports
aggregate output tokens/s and per-request latency. Use the result to replace the planning
estimates in the analysis (for example "1,500 tokens/s on one L40S") with measured numbers.
``--ignore-eos`` (default on) makes every request generate exactly --max-tokens tokens so
runs are comparable.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import statistics
import time

import httpx

from cellgemma_kit import CellGemma, make_backend
from cellgemma_kit.constants import EOT_TOKEN_ID

DRUGS = [  # RDKit canonical SMILES of the PubChem structures
    ("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"),
    ("Vorinostat", "O=C(CCCCCCC(=O)Nc1ccccc1)NO"),
    ("Bortezomib", "CC(C)C[C@H](NC(=O)[C@H](Cc1ccccc1)NC(=O)c1cnccn1)B(O)O"),
    ("Imatinib", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"),
]


async def one(client: httpx.AsyncClient, base: str, model: str, prompt: str, max_tokens: int, ignore_eos: bool, seed: int):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0.7, "top_p": 0.95, "top_k": 64, "seed": seed,
            "stop_token_ids": [EOT_TOKEN_ID], "skip_special_tokens": True}
    if ignore_eos:
        body["ignore_eos"] = True
    t0 = time.perf_counter()
    r = await client.post(f"{base}/chat/completions", json=body)
    r.raise_for_status()
    usage = r.json().get("usage") or {}
    if not usage.get("prompt_tokens") or not usage.get("completion_tokens"):
        raise RuntimeError("Cannot benchmark an endpoint without positive prompt and completion token counts.")
    return time.perf_counter() - t0, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)


async def level(base, model, headers, prompts, conc, max_tokens, ignore_eos):
    async with httpx.AsyncClient(timeout=3600, headers=headers, limits=httpx.Limits(max_connections=conc + 4)) as client:
        t0 = time.perf_counter()
        results = await asyncio.gather(*[
            one(client, base, model, prompts[i % len(prompts)], max_tokens, ignore_eos, 1000 + i) for i in range(conc)])
        wall = time.perf_counter() - t0
    lat = sorted(r[0] for r in results)
    out_tokens = sum(r[2] for r in results)
    return {
        "concurrency": conc, "wall_s": round(wall, 1), "output_tokens": out_tokens,
        "aggregate_tok_per_s": round(out_tokens / wall, 1),
        "per_request_tok_per_s": round(statistics.mean(r[2] / r[0] for r in results), 1),
        "latency_p50_s": round(lat[len(lat) // 2], 1), "latency_max_s": round(lat[-1], 1),
        "mean_prompt_tokens": round(statistics.mean(r[1] for r in results)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("CELLGEMMA_BASE_URL", "http://localhost:8000/v1"))
    ap.add_argument("--api-key-env", default="CELLGEMMA_API_KEY")
    ap.add_argument("--model", default="cellgemma-e4b")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32, 64])
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--no-ignore-eos", action="store_true")
    ap.add_argument("--label", default=platform.node())
    ap.add_argument("--out")
    args = ap.parse_args()

    key = os.environ.get(args.api_key_env, "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    cg = CellGemma(make_backend("mock"))
    prompts = []
    for i in range(16):
        name, smiles = DRUGS[i % len(DRUGS)]
        prompts.append(cg.prompt(cg.drug(name, smiles, 0.5), cg.control("tahoe", i)).prompt)

    rows = []
    print(f"{'conc':>5} {'wall s':>8} {'agg tok/s':>10} {'per-req tok/s':>14} {'p50 s':>7} {'max s':>7}")
    for c in args.concurrency:
        row = asyncio.run(level(args.base_url.rstrip("/"), args.model, headers, prompts, c, args.max_tokens,
                                not args.no_ignore_eos))
        rows.append(row)
        print(f"{c:>5} {row['wall_s']:>8} {row['aggregate_tok_per_s']:>10} {row['per_request_tok_per_s']:>14} "
              f"{row['latency_p50_s']:>7} {row['latency_max_s']:>7}", flush=True)
    best = max(rows, key=lambda r: r["aggregate_tok_per_s"])
    tps = best["aggregate_tok_per_s"]
    print(f"\nBest aggregate throughput: {tps} output tokens/s at concurrency {best['concurrency']}.")
    for label, n, tokens in [("100 compounds x 3 replicates x 1,024 tokens", 300, 1024),
                             ("15,000 compounds x 1 replicate x 1,024 tokens", 15000, 1024),
                             ("15,000 compounds x 10 replicates x 1,024 tokens", 150000, 1024),
                             ("20,000 knockdowns x 1 replicate x 8,192 tokens", 20000, 8192)]:
        print(f"  {label:<50} ~{n * tokens / tps / 3600:6.1f} GPU-hours")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"label": args.label, "max_tokens": args.max_tokens, "results": rows}, fh, indent=2)


if __name__ == "__main__":
    main()
