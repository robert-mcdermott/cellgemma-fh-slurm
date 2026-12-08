"""Shared fixtures. Most tests use a small synthetic asset store, so they run offline
in a second. Tests marked ``assets`` use the real model helper files and only run when
CELLGEMMA_MODEL_DIR points at a local copy (see README.md)."""

from __future__ import annotations

import os

import numpy as np
import pytest

from cellgemma_kit.hub import AssetStore, DecoderAssets


def random_decoder_weights(seed: int = 0, hidden: int = 32) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w: dict[str, np.ndarray] = {}
    for prefix in ("bn0", "mlp.0"):
        w[f"{prefix}.weight"] = rng.uniform(0.5, 1.5, 13).astype(np.float32)
        w[f"{prefix}.bias"] = rng.normal(0, 0.1, 13).astype(np.float32)
        w[f"{prefix}.running_mean"] = rng.normal(0, 1, 13).astype(np.float32)
        w[f"{prefix}.running_var"] = rng.uniform(0.5, 2.0, 13).astype(np.float32)
    dims = [13, hidden, hidden, hidden, 1]
    for layer, (i, o) in zip((1, 3, 5, 7), zip(dims[:-1], dims[1:])):
        w[f"mlp.{layer}.weight"] = rng.normal(0, 0.3, (o, i)).astype(np.float32)
        w[f"mlp.{layer}.bias"] = rng.normal(0, 0.05, o).astype(np.float32)
    return w


class FakeStore(AssetStore):
    """200 genes, one decoder ('tahoe') with 3 control cells, KG sentences for every gene."""

    def __init__(self) -> None:
        super().__init__(model_id="test/fake", local_dir=None)
        rng = np.random.default_rng(42)
        self.genes = [f"GENE{i:03d}" for i in range(200)]
        mean = {g: float(rng.normal(0, 0.05)) for g in self.genes}
        self._decoder = DecoderAssets("tahoe", {"input_dim": 12, "hidden_dims": [32, 32, 32]},
                                      random_decoder_weights(), mean)
        cells = []
        for c in range(3):
            counts = rng.poisson(rng.gamma(0.5, 2.0, len(self.genes)))
            expr = np.log1p(counts / counts.sum() * 1543).astype(np.float32)
            cells.append({"cell_id": f"cell{c}", "expression": expr.tolist()})
        self._controls = {"tahoe": {"cell_line": "FAKE", "cell_line_id": "CVCL_FAKE", "genes": self.genes, "cells": cells}}
        self._kg = {g: f"{g}\n{g} functional {self.genes[(i + 1) % 200]}" for i, g in enumerate(self.genes)}

    def decoder(self, name: str) -> DecoderAssets:
        if name != "tahoe":
            raise ValueError("FakeStore only has the tahoe decoder")
        return self._decoder

    def controls(self):
        return self._controls

    def kg_sentences(self):
        return self._kg


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def real_store() -> AssetStore:
    model_dir = os.environ.get("CELLGEMMA_MODEL_DIR")
    if not model_dir:
        pytest.skip("set CELLGEMMA_MODEL_DIR to a local copy of google/cellgemma-e4b helper files")
    return AssetStore(local_dir=model_dir)
