import numpy as np
import pytest

from cellgemma_kit.constants import PREAMBLE
from cellgemma_kit.prompts import (
    build_prompt,
    combine,
    drug_text,
    knockdown_text,
    mean_shift_baseline,
    rank_genes,
    wrap_turn,
)


def test_drug_text_matches_model_card():
    assert drug_text("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", 0.5) == (
        "Drug name: Panobinostat\n"
        "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
        "Concentration: 0.5 uM"
    )
    assert drug_text("X", "C", "10 nM").endswith("Concentration: 10 nM")
    assert drug_text("X", "C", "10", unit="nM").endswith("Concentration: 10 nM")
    with pytest.raises(ValueError):
        drug_text("X", "", 1)


def test_build_prompt_matches_model_card_layout():
    prompt = build_prompt("Drug name: X", "A B C", "B A C")
    expected = f"{PREAMBLE}\n\nDrug name: X\n\nSource: A B C\n\nMean Global prediction: B A C\nTarget: "
    assert prompt == expected
    assert wrap_turn(prompt) == f"<bos><|turn>user\n{expected}<turn|>\n<|turn>model\n"


def test_preamble_is_verbatim():
    assert PREAMBLE.startswith("Examine how the single-cell sample, captured in 'Source:'")
    assert PREAMBLE.endswith("to the true final expression.")


def test_rank_genes_excludes_zero_and_is_stable():
    genes = ["A", "B", "C", "D", "E"]
    vals = np.array([0.5, 0.0, 2.0, 0.5, -1.0])
    assert rank_genes(vals, genes) == ["C", "A", "D"]
    assert rank_genes(vals, genes, k=1) == ["C"]


def test_mean_shift_baseline_clips_and_counts_missing():
    base, missing = mean_shift_baseline(np.array([1.0, 0.1, 0.0]), ["A", "B", "C"], {"A": 0.5, "B": -1.0})
    assert base.tolist() == pytest.approx([1.5, 0.0, 0.0])
    assert missing == 1


def test_knockdown_and_combination():
    kg = {"MYC": "MYC\nMYC functional MAX\n", "MAX": "MAX\nMAX functional MYC"}
    assert knockdown_text("myc", kg) == "Gene knockdown: MYC\nMYC functional MAX"
    combo = combine(knockdown_text("MYC", kg), knockdown_text("MAX", kg))
    assert combo.count("Gene knockdown:") == 2
    with pytest.raises(KeyError):
        knockdown_text("NOTAGENE", kg)
