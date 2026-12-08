"""Checks against the real google/cellgemma-e4b helper files (no GPU, no weights).

Run with CELLGEMMA_MODEL_DIR set to a directory holding controls_sample.json,
kg_sentences.json, tokenizer.json and decoders/{tahoe,k562}/ (see README.md).
"""

import numpy as np
import pytest

from cellgemma_kit import CellGemma, make_backend
from cellgemma_kit.prompts import wrap_turn

PANOBINOSTAT = "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"


def test_bundled_controls_are_normalized_as_documented(real_store):
    cg = CellGemma(make_backend("mock"), store=real_store)
    for decoder, depth in (("tahoe", 1543), ("k562", 12142)):
        c = cg.control(decoder, 0)
        assert np.expm1(c.expression.astype(np.float64)).sum() == pytest.approx(depth, rel=1e-3)
        assert len(c.source_sentence.split()) == 1000


def test_reference_prompts_have_published_token_counts(real_store):
    tokenizers = pytest.importorskip("tokenizers")
    path = real_store.path("tokenizer.json")
    tok = tokenizers.Tokenizer.from_file(str(path))
    cg = CellGemma(make_backend("mock"), store=real_store)

    drug = cg.prompt(cg.drug("Panobinostat", PANOBINOSTAT, 0.5), cg.control("tahoe", 0))
    ids = tok.encode(wrap_turn(drug.prompt), add_special_tokens=False).ids
    assert ids[0] == 2 and ids.count(2) == 1  # exactly one <bos>
    assert len(ids) == 4128  # matches the community L4 reference run

    kd = cg.prompt(cg.knockdown("MYC"), cg.control("k562", 0))
    assert len(tok.encode(wrap_turn(kd.prompt), add_special_tokens=False).ids) == 4484
    assert tok.token_to_id("<turn|>") == 106


def test_chat_template_matches_local_wrapper(real_store):
    from pathlib import Path
    from jinja2 import Environment
    from tokenizers import Tokenizer

    template = Environment().from_string(
        (Path(__file__).resolve().parents[1] / "vllm/cellgemma_chat_template.jinja").read_text()
    )
    tokenizer = Tokenizer.from_file(str(real_store.path("tokenizer.json")))
    cg = CellGemma(make_backend("mock"), store=real_store)
    for pert, decoder in [(cg.drug("Panobinostat", PANOBINOSTAT, 0.5), "tahoe"),
                          (cg.knockdown("MYC"), "k562")]:
        prompt = cg.prompt(pert, cg.control(decoder, 0)).prompt
        for content in (prompt, [{"type": "text", "text": prompt}]):
            rendered = template.render(messages=[{"role": "user", "content": content}], bos_token="<bos>")
            assert rendered == wrap_turn(prompt)
            assert tokenizer.encode(rendered, add_special_tokens=False).ids == tokenizer.encode(
                wrap_turn(prompt), add_special_tokens=False
            ).ids


def test_published_decoder_receipt(real_store):
    """Replay the community L4 sample, without running or downloading model weights."""
    import csv
    import hashlib
    import json
    import os
    from pathlib import Path
    from cellgemma_kit.decoder import parse_output, reconstruct

    root = os.environ.get("CELLGEMMA_REFERENCE_DIR")
    if not root:
        pytest.skip("set CELLGEMMA_REFERENCE_DIR to the published L4 outputs (docs/about.md, Run the tests)")
    sample = Path(root) / "rung1_l4_bf16.json"
    table = Path(root) / "rung2_panobinostat_top_degs.csv"
    assert hashlib.sha256(sample.read_bytes()).hexdigest() == "69501b7555c542459c273d0977ea4df4e5009d2e40453c6aa540e0df1599c2bf"
    assert hashlib.sha256(table.read_bytes()).hexdigest() == "d53be3b95e4f42736120dd985b23067c3b55b73ff22b124916d63b99e402cf41"
    cg = CellGemma(make_backend("mock"), store=real_store)
    b = cg.prompt(cg.drug("Panobinostat", PANOBINOSTAT, 0.5), cg.control("tahoe", 0))
    data = json.loads(sample.read_text())["sample_T0.7_seed42"]
    text = " ".join(["+" + g for g in data["up"]] + ["-" + g for g in data["down"]])
    rec = reconstruct(parse_output(text, b.genes), b.genes, b.control_expression, b.baseline,
                      real_store.decoder("tahoe").weights)
    with table.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 100
    indices = [b.genes.index(row["gene"]) for row in rows]
    for field, values in [("predicted_lfc", rec.predicted_lfc), ("residual_delta", rec.residual),
                          ("predicted_expr", rec.predicted_expression)]:
        np.testing.assert_allclose(values[indices], [float(row[field]) for row in rows], rtol=0, atol=4e-7)
