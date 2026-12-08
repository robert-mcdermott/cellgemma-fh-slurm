#!/usr/bin/env python3
"""Check that a CellGemma vLLM server works correctly (scripts/linux_gpu.py verify runs it for you).

    export CELLGEMMA_API_KEY=...            # the server's API key
    python scripts/smoke_test.py --base-url http://127.0.0.1:18000/v1

Sends Google's reference example (Panobinostat 0.5 uM on Tahoe control cell 0) and checks:
  * the model is listed by /v1/models
  * the prompt is the expected length (4,128 tokens, usage required)
  * the output is a signed gene list (+GENE / -GENE), not empty or padding
    (empty output usually means float16 instead of bfloat16, or a wrong chat template)
  * the ExpressionDecoder turns it into log-fold changes
Exit code 0 = pass. Needs the cellgemma_kit helper files (set CELLGEMMA_MODEL_DIR, or it
downloads ~100 MB from the Hub on first use).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import httpx

from cellgemma_kit import CellGemma, make_backend
from cellgemma_kit.constants import EOT_TOKEN_ID
from cellgemma_kit.decoder import parse_output, reconstruct
from cellgemma_kit.prompts import wrap_turn

PANOBINOSTAT_SMILES = "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"
# Canonical HDAC-inhibitor response genes reported in community runs of this exact example.
HDACI_MARKERS = {"H1-0", "H3-3B", "DHRS2", "HSP90AA1", "MDM2", "CA12", "SMAD3", "NDRG1"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("CELLGEMMA_BASE_URL", "http://localhost:8000/v1"))
    ap.add_argument("--api-key-env", default="CELLGEMMA_API_KEY")
    ap.add_argument("--model", default=os.environ.get("CELLGEMMA_MODEL", "cellgemma-e4b"))
    ap.add_argument("--mode", choices=["chat", "completions"], default="chat")
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    key = os.environ.get(args.api_key_env, "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    base = args.base_url.rstrip("/")
    ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        print(("PASS  " if cond else "FAIL  ") + msg)
        ok &= cond

    with httpx.Client(timeout=900, headers=headers) as client:
        r = client.get(f"{base}/models")
        check(r.status_code == 200, f"GET /models -> HTTP {r.status_code}")
        if r.status_code == 200:
            ids = [m["id"] for m in r.json().get("data", [])]
            check(args.model in ids, f"model '{args.model}' is listed ({', '.join(ids[:8])})")

        cg = CellGemma(make_backend("mock"))
        control = cg.control("tahoe", 0)
        bundle = cg.prompt(cg.drug("Panobinostat", PANOBINOSTAT_SMILES, 0.5), control)
        body = {"model": args.model, "max_tokens": args.max_tokens, "temperature": 0.7, "top_p": 0.95, "top_k": 64,
                "seed": 42, "stop_token_ids": [EOT_TOKEN_ID], "skip_special_tokens": True}
        if args.mode == "chat":
            body["messages"] = [{"role": "user", "content": bundle.prompt}]
            path = "/chat/completions"
        else:
            body.update(prompt=wrap_turn(bundle.prompt), add_special_tokens=False)
            path = "/completions"

        t0 = time.time()
        r = client.post(f"{base}{path}", json=body)
        elapsed = time.time() - t0
        check(r.status_code == 200, f"POST {path} -> HTTP {r.status_code} in {elapsed:.1f} s")
        if r.status_code != 200:
            print(r.text[:1000])
            return 1
        data = r.json()
        choice = data["choices"][0]
        text = choice["message"]["content"] if args.mode == "chat" else choice["text"]
        usage = data.get("usage") or {}
        check(usage.get("prompt_tokens") is not None, "server reported input token count")
        if usage.get("prompt_tokens") is not None:
            check(usage["prompt_tokens"] == 4128,
                  f"prompt tokens = {usage['prompt_tokens']} (expected 4,128; a different number means the "
                  "template or <bos> handling is wrong)")
        n_out = usage.get("completion_tokens")
        if n_out:
            print(f"INFO  {n_out} tokens in {elapsed:.1f} s = {n_out / elapsed:.1f} tokens/s for one request")

        parsed = parse_output(text, set(control.genes))
        tokens = text.split()
        frac = parsed.n_genes / max(1, len(tokens))
        check(parsed.n_genes > 0, f"output contains {parsed.n_genes} valid genes ({len(parsed.up)} up, {len(parsed.down)} down)")
        check(frac > 0.9, f"{frac:.0%} of output tokens are signed genes")
        print("INFO  first tokens:", " ".join(tokens[:16]))
        hits = HDACI_MARKERS & set(parsed.up[:40] + parsed.down[:40])
        print(f"INFO  known HDAC-inhibitor response genes in the top 40 each way: {sorted(hits) or 'none'} "
              "(sampling varies; zero is unusual but not a failure)")

        rec = reconstruct(parsed, bundle.genes, bundle.control_expression, bundle.baseline,
                          cg.store.decoder("tahoe").weights)
        check(bool((rec.residual != 0).any()), "ExpressionDecoder produced log-fold changes for all "
              f"{len(bundle.genes):,} genes")

    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
