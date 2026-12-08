"""In-process backends: Hugging Face Transformers (NVIDIA GPU), vLLM offline (batch
jobs), MLX (Apple Silicon), and a mock backend for testing without a model.

Heavy libraries are imported lazily so ``cellgemma_kit`` installs everywhere.
"""

from __future__ import annotations

import os
import random
import re
from typing import Any

from ..constants import EOT_TOKEN, EOT_TOKEN_ID, MAX_MODEL_LEN, MODEL_ID
from ..prompts import wrap_turn
from .base import Generation, SamplingConfig


# --------------------------------------------------------------------------- HF
class TransformersBackend:
    """Reference implementation using ``transformers.generate`` (one GPU, BF16).

    Simple and faithful, but slow (~10 tokens/s on an L4): use it to check results and
    for small experiments. Use vLLM for screens.
    """

    name = "transformers"

    def __init__(
        self,
        model_id: str = MODEL_ID,
        dtype: str = "bfloat16",
        device_map: str | dict = "auto",
        load_in_4bit: bool = False,
        allow_float16: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if dtype == "float16" and not allow_float16:
            raise ValueError(
                "float16 makes Gemma 4 activations overflow and CellGemma silently returns "
                "only padding tokens (empty output). Use bfloat16. Pass allow_float16=True "
                "only to reproduce the failure."
            )
        torch_dtype = getattr(torch, dtype)
        kwargs: dict[str, Any] = {"device_map": device_map, "dtype": torch_dtype}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            # Compute dtype must be bfloat16 too (same overflow trap as above).
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
            )
        self._torch = torch
        self.model_id = model_id
        self.dtype = dtype
        self.load_in_4bit = load_in_4bit
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
        self.eot_id = self.tokenizer.convert_tokens_to_ids(EOT_TOKEN)

    def generate(self, prompts: list[str], n: int, sampling: SamplingConfig) -> list[list[Generation]]:
        torch = self._torch
        results = []
        for i, prompt in enumerate(prompts):
            if sampling.seed is not None:
                torch.manual_seed(sampling.seed + i)
            inputs = self.tokenizer(wrap_turn(prompt), return_tensors="pt", add_special_tokens=False).to(self.model.device)
            greedy = sampling.temperature == 0
            gen_kwargs: dict[str, Any] = dict(
                max_new_tokens=sampling.max_new_tokens,
                do_sample=not greedy,
                num_return_sequences=1 if greedy else n,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=[self.tokenizer.eos_token_id, self.eot_id],
            )
            if not greedy:
                gen_kwargs.update(temperature=sampling.temperature, top_p=sampling.top_p, top_k=sampling.top_k)
            with torch.no_grad():
                out = self.model.generate(**inputs, **gen_kwargs)
            new = out[:, inputs["input_ids"].shape[1]:]
            gens = []
            for row in new:
                ids = row.tolist()
                stop = next((j for j, t in enumerate(ids) if t in (self.tokenizer.eos_token_id, self.eot_id)), None)
                n_tok = stop + 1 if stop is not None else len(ids)
                text = self.tokenizer.decode(row, skip_special_tokens=True).strip()
                gens.append(Generation(text, n_tok, "stop" if stop is not None else "length"))
            if greedy and n > 1:
                gens = gens * n  # greedy output is deterministic
            results.append(gens)
        return results

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "model": self.model_id, "dtype": self.dtype,
                "load_in_4bit": self.load_in_4bit, "device": str(self.model.device)}


# ------------------------------------------------------------------ vLLM offline
class VLLMOfflineBackend:
    """vLLM's in-process engine, for batch jobs (SLURM) with no server.

    All prompts handed to :meth:`generate` are scheduled together with continuous
    batching, which is where vLLM's throughput comes from. Prompts are pre-tokenized
    with ``add_special_tokens=False`` so ``<bos>`` is not doubled.
    """

    name = "vllm-offline"

    def __init__(
        self,
        model: str = MODEL_ID,
        max_model_len: int = MAX_MODEL_LEN,
        gpu_memory_utilization: float = 0.90,
        max_num_seqs: int = 128,
        **llm_kwargs: Any,
    ) -> None:
        # vLLM's default FlashInfer sampler compiles CUDA code with nvcc the first time it runs.
        # That needs a CUDA toolkit matching the installed headers, which cluster nodes and pip
        # environments often lack ("CUDA compiler and CUDA toolkit headers are incompatible").
        # vLLM's built-in top-k/top-p sampler needs no compiler. Set the variable to 1 to override.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM

        self.model_name = model
        self.llm = LLM(
            model=model,
            dtype="bfloat16",
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=max_num_seqs,
            enable_prefix_caching=True,
            **llm_kwargs,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def generate(self, prompts: list[str], n: int, sampling: SamplingConfig) -> list[list[Generation]]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        inputs = [
            TokensPrompt(prompt_token_ids=self.tokenizer.encode(wrap_turn(p), add_special_tokens=False))
            for p in prompts
        ]
        params = [
            SamplingParams(
                n=n,
                temperature=sampling.temperature,
                top_p=sampling.top_p,
                top_k=sampling.top_k,
                max_tokens=sampling.max_new_tokens,
                stop_token_ids=[EOT_TOKEN_ID],
                skip_special_tokens=True,
                seed=None if sampling.seed is None else sampling.seed + i,
            )
            for i in range(len(prompts))
        ]
        outputs = self.llm.generate(inputs, params, use_tqdm=len(prompts) > 1)
        return [
            [Generation(o.text, len(o.token_ids), o.finish_reason) for o in req.outputs]
            for req in outputs
        ]

    def describe(self) -> dict[str, Any]:
        import vllm

        return {"backend": self.name, "model": self.model_name, "vllm_version": vllm.__version__}


# ----------------------------------------------------------------------- MLX
class MLXBackend:
    """Apple Silicon backend using ``mlx-lm`` (>= 0.31.3 for Gemma 4 E4B support).

    ``model_path`` is a local MLX conversion or a Hub id. Not used on the cluster.
    Generation is sequential (one replicate at a time).
    """

    name = "mlx"

    def __init__(self, model_path: str) -> None:
        import mlx_lm

        self._mlx_lm = mlx_lm
        self.model_path = model_path
        self.model, self.tokenizer = mlx_lm.load(model_path)
        # Stop on <turn|> as well as <eos>, exactly like the Transformers reference.
        if hasattr(self.tokenizer, "add_eos_token"):
            self.tokenizer.add_eos_token(EOT_TOKEN)

    def generate(self, prompts: list[str], n: int, sampling: SamplingConfig) -> list[list[Generation]]:
        import mlx.core as mx
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(
            temp=sampling.temperature,
            top_p=sampling.top_p if sampling.temperature > 0 else 0.0,
            top_k=sampling.top_k if sampling.temperature > 0 else 0,
        )
        results = []
        for i, prompt in enumerate(prompts):
            ids = self.tokenizer.encode(wrap_turn(prompt), add_special_tokens=False)
            gens = []
            for r in range(n):
                # Same layout as the mlx-http service backend and run_screen: 1,000 per input.
                seed = None if sampling.seed is None else sampling.seed + i * 1000 + r
                if seed is not None:
                    mx.random.seed(seed)
                chunks, last = [], None
                for resp in self._mlx_lm.stream_generate(
                    self.model, self.tokenizer, prompt=ids, max_tokens=sampling.max_new_tokens, sampler=sampler
                ):
                    chunks.append(resp.text)
                    last = resp
                gens.append(Generation(
                    text="".join(chunks).replace(EOT_TOKEN, "").strip(),
                    completion_tokens=getattr(last, "generation_tokens", None),
                    finish_reason=getattr(last, "finish_reason", None),
                    seed=seed,
                ))
            results.append(gens)
        return results

    def describe(self) -> dict[str, Any]:
        import mlx.core as mx

        return {"backend": self.name, "model": self.model_path,
                "mlx_version": getattr(mx, "__version__", "unknown"),
                "mlx_lm_version": getattr(self._mlx_lm, "__version__", "unknown")}


# ---------------------------------------------------------------------- mock
class MockBackend:
    """Produces fake, CellGemma-shaped output from genes in the prompt.

    For tests, CI and UI development on machines without the model. Results are
    labelled ``backend: mock`` everywhere; they are NOT predictions.
    """

    name = "mock"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def generate(self, prompts: list[str], n: int, sampling: SamplingConfig) -> list[list[Generation]]:
        results = []
        for i, prompt in enumerate(prompts):
            match = re.search(r"Source: (.*)\n", prompt)
            genes = match.group(1).split() if match else ["GAPDH", "ACTB"]
            gens = []
            for r in range(n):
                rng = random.Random(f"{self.seed}-{sampling.seed}-{prompt[-64:]}-{i}-{r}")
                k = min(len(genes), max(1, sampling.max_new_tokens // 2))
                picked = rng.sample(genes, k=min(k, len(genes)))
                tokens = [("+" if j % 2 == 0 else "-") + g for j, g in enumerate(picked)]
                gens.append(Generation(" ".join(tokens), 2 * len(tokens), "stop"))
            results.append(gens)
        return results

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "warning": "mock output - not real predictions"}
