"""Call CellGemma through any OpenAI-compatible server, such as a vLLM server job.

Two request styles are supported:

* ``mode="chat"`` (default): ``POST /v1/chat/completions`` with a single user message.
  The vLLM server must be started with ``vllm/cellgemma_chat_template.jinja``,
  which renders exactly ``<bos><|turn>user\\n{prompt}<turn|>\\n<|turn>model\\n``.
  This is also the mode to use through API gateways that proxy only chat completions.
* ``mode="completions"``: ``POST /v1/completions`` with the pre-wrapped prompt and
  ``add_special_tokens=false``. Works against vLLM directly with no chat template.

vLLM-specific fields (``top_k``, ``stop_token_ids``, ``skip_special_tokens``) are sent in
the JSON body; vLLM accepts them, and gateways usually forward unknown fields unchanged.
"""

from __future__ import annotations

import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

from ..constants import EOT_TOKEN_ID, SERVED_MODEL_NAME
from ..prompts import wrap_turn
from .base import Generation, SamplingConfig


class OpenAICompatBackend:
    name = "openai-compatible"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        mode: str = "chat",
        timeout: float = 1800.0,
        max_concurrency: int = 16,
        max_retries: int = 0,
        extra_body: dict[str, Any] | None = None,
        verify: bool | str = True,
    ) -> None:
        self.base_url = (base_url or os.environ.get("CELLGEMMA_BASE_URL") or "http://localhost:8000/v1").rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("CELLGEMMA_API_KEY", "")
        self.model = model or os.environ.get("CELLGEMMA_MODEL", SERVED_MODEL_NAME)
        if mode not in {"chat", "completions"}:
            raise ValueError("mode must be 'chat' or 'completions'")
        self.mode = mode
        self.max_concurrency = max(1, max_concurrency)
        self.max_retries = max_retries
        self.extra_body = extra_body or {}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout, connect=30.0),
            verify=verify,
            limits=httpx.Limits(max_connections=self.max_concurrency * 2),
        )

    # ------------------------------------------------------------------ public
    def generate(self, prompts: list[str], n: int, sampling: SamplingConfig) -> list[list[Generation]]:
        if len(prompts) == 1 or self.max_concurrency == 1:
            return [self._one(p, n, sampling, i) for i, p in enumerate(prompts)]
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            futures = [pool.submit(self._one, p, n, sampling, i) for i, p in enumerate(prompts)]
            return [f.result() for f in futures]

    def list_models(self) -> list[str]:
        resp = self._client.get("/models")
        resp.raise_for_status()
        return [m["id"] for m in resp.json().get("data", [])]

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "base_url": self.base_url, "model": self.model, "mode": self.mode}

    def close(self) -> None:
        self._client.close()

    # ---------------------------------------------------------------- internals
    def _payload(self, prompt: str, n: int, s: SamplingConfig, index: int) -> tuple[str, dict[str, Any]]:
        body: dict[str, Any] = {
            "model": self.model,
            "n": n,
            "temperature": s.temperature,
            "top_p": s.top_p,
            "top_k": s.top_k,
            "max_tokens": s.max_new_tokens,
            "stop_token_ids": [EOT_TOKEN_ID],
            "skip_special_tokens": True,
        }
        if s.seed is not None:
            # Different prompts in a batch get different (but reproducible) seeds.
            body["seed"] = int(s.seed) + index
        if self.mode == "chat":
            body["messages"] = [{"role": "user", "content": prompt}]
            path = "/chat/completions"
        else:
            body["prompt"] = wrap_turn(prompt)
            body["add_special_tokens"] = False
            path = "/completions"
        body.update(self.extra_body)
        return path, body

    def _one(self, prompt: str, n: int, sampling: SamplingConfig, index: int) -> list[Generation]:
        path, body = self._payload(prompt, n, sampling, index)
        data = self._post(path, body)
        out = []
        choices = sorted(data.get("choices", []), key=lambda c: c.get("index", 0))
        usage = data.get("usage") or {}
        per_choice_tokens = None
        if usage.get("completion_tokens") is not None and choices:
            per_choice_tokens = None if len(choices) > 1 else usage["completion_tokens"]
        for ch in choices:
            text = ch["message"]["content"] if self.mode == "chat" else ch.get("text", "")
            out.append(Generation(text=text or "", completion_tokens=per_choice_tokens, finish_reason=ch.get("finish_reason")))
        if len(out) != n:
            raise RuntimeError(f"Expected {n} choices from the server, got {len(out)}.")
        return out

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(path, json=body)
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if attempt >= self.max_retries:
                    raise RuntimeError(f"Request to {self.base_url}{path} failed: {exc}") from exc
            except httpx.TransportError as exc:
                # The upstream may already be running or charging for this request.
                raise RuntimeError(f"Upstream {path} failed after a possible submission. "
                                   "Check gateway activity before retrying.") from exc
            else:
                if resp.status_code < 400:
                    return resp.json()
                raise RuntimeError(f"Upstream {path} returned HTTP {resp.status_code}")
            time.sleep(delay + random.uniform(0, 1))
            delay = min(delay * 2, 60.0)
        raise RuntimeError("unreachable")
