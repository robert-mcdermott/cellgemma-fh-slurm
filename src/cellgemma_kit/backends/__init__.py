"""Generation backends. Heavy dependencies load only when a backend is created."""

from __future__ import annotations

from typing import Any

from .base import Backend, Generation, SamplingConfig
from .local import MLXBackend, MockBackend, TransformersBackend, VLLMOfflineBackend
from .openai_compat import OpenAICompatBackend

BACKENDS = {
    "openai": OpenAICompatBackend,
    "transformers": TransformersBackend,
    "hf": TransformersBackend,
    "vllm": VLLMOfflineBackend,
    "mlx": MLXBackend,
    "mock": MockBackend,
}


def make_backend(kind: str, **kwargs: Any) -> Backend:
    """Create a backend by name: openai | transformers (hf) | vllm | mlx | mock."""
    try:
        cls = BACKENDS[kind]
    except KeyError as exc:
        raise ValueError(f"Unknown backend {kind!r}. Choose from: {', '.join(BACKENDS)}") from exc
    return cls(**kwargs)


__all__ = [
    "Backend",
    "Generation",
    "SamplingConfig",
    "OpenAICompatBackend",
    "TransformersBackend",
    "VLLMOfflineBackend",
    "MLXBackend",
    "MockBackend",
    "make_backend",
]
