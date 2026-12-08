"""Checks for a downloaded or converted CellGemma model folder (standard library only).

Shared by the Mac demo launcher and the Linux GPU setup script.
"""

import json
from pathlib import Path


def has_files(directory, names):
    return all((directory / name).is_file() and (directory / name).stat().st_size for name in names)


def has_helpers(directory):
    """Decoders, control cells and knowledge-graph sentences used to build prompts and decode output."""
    return has_files(directory, ["controls_sample.json", "kg_sentences.json"]) and all(
        has_files(directory / "decoders" / name, ["config.json", "mean_delta_global.json", "model.safetensors"])
        for name in ("tahoe", "k562")
    )


def has_weights(directory):
    """Tokenizer, config and every weight shard the index lists, at their full size."""
    if not has_files(directory, ["config.json", "tokenizer.json", "tokenizer_config.json"]):
        return False
    index = directory / "model.safetensors.index.json"
    if not index.exists():
        return has_files(directory, ["model.safetensors"])
    try:
        data = json.loads(index.read_text())
        shards = set(data["weight_map"].values())
        return (bool(shards) and all(Path(s).name == s for s in shards)
                and has_files(directory, shards)
                and sum((directory / s).stat().st_size for s in shards) >= data["metadata"]["total_size"])
    except (ValueError, KeyError, TypeError, AttributeError):
        return False
