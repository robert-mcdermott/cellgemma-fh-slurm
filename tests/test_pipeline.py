import csv
import json

import numpy as np
import pytest

from cellgemma_kit import CellGemma, ControlProfile, SamplingConfig, make_backend
from cellgemma_kit.preprocess import check_raw_counts, profiles_from_counts
from cellgemma_kit.screen import load_vectors, run_screen


@pytest.fixture
def cg(store):
    return CellGemma(make_backend("mock"), store=store)


def test_predict_end_to_end(cg):
    control = cg.control("tahoe", 0)
    pert = cg.drug("TestDrug", "CC(=O)[N+](C)C", 1.0)
    result = cg.predict(pert, control, replicates=3, max_new_tokens=100, seed=1)
    assert result.n == 3
    assert result.mean_lfc.shape == (200,)
    table = result.gene_table(5)
    assert {r["direction"] for r in table} <= {"up", "down"}
    ro = result.readout("GENE001")
    assert set(ro) >= {"mean_lfc", "sd_lfc", "t"}
    d = result.to_dict(include_vectors=True)
    json.dumps(d)  # serializable
    assert d["provenance"]["research_use_only"] is True
    assert d["provenance"]["backend"]["backend"] == "mock"


def test_prompt_uses_control_and_mean_shift(cg, store):
    control = cg.control("tahoe", 1)
    bundle = cg.prompt(cg.knockdown("GENE005"), control)
    assert "Gene knockdown: GENE005\nGENE005 functional GENE006" in bundle.prompt
    assert bundle.prompt.endswith("\nTarget: ")
    assert len(bundle.source_sentence.split()) <= 1000


def test_from_spec_drug_smiles_with_plus_and_combos(cg):
    p = cg.from_spec({"type": "drug", "name": "A", "smiles": "C[N+](C)(C)C", "concentration": "2", "unit": "nM"})
    assert "Drug SMILES: C[N+](C)(C)C" in p.text and "Concentration: 2 nM" in p.text
    combo = cg.from_spec({"type": "knockdown", "genes": "GENE001+GENE002", "id": "kd12"})
    assert combo.id == "kd12" and combo.text.count("Gene knockdown:") == 2
    drugs = cg.from_spec({"type": "drug", "name": "A;B", "smiles": "C;CC", "concentration": "1;2"})
    assert drugs.text.count("Drug name:") == 2
    with pytest.raises(ValueError):
        cg.from_spec({"type": "unknown"})


def test_screen_and_resume(cg, tmp_path):
    control = cg.control("tahoe", 0)
    perts = [cg.knockdown(f"GENE{i:03d}") for i in range(10)]
    out = tmp_path / "screen"
    summary = run_screen(cg, perts[:6], control, out, replicates=2, readout_genes=["GENE010"],
                         chunk_size=4, sampling=SamplingConfig(max_new_tokens=60, seed=0))
    rows = list(csv.DictReader(open(summary)))
    assert len(rows) == 6 and "GENE010_z" in rows[0]
    # resume with the full list: only 4 new perturbations run
    summary = run_screen(cg, perts, control, out, replicates=2, readout_genes=["GENE010"], chunk_size=4,
                         sampling=SamplingConfig(max_new_tokens=60, seed=0))
    rows = list(csv.DictReader(open(summary)))
    assert len(rows) == 10
    ids, genes, mat = load_vectors(out)
    assert mat.shape == (10, 200) and len(set(ids)) == 10
    assert (out / "provenance.json").exists()


def test_preprocess_counts_to_profile(store):
    rng = np.random.default_rng(0)
    counts = rng.poisson(2.0, size=(60, 250))
    symbols = [g.lower() for g in store.genes] + [f"OTHER{i}" for i in range(50)]
    profiles = profiles_from_counts(counts, symbols, "tahoe", store=store)
    assert len(profiles) == 1
    p = profiles[0]
    assert p.genes == store.genes
    np.testing.assert_allclose(np.expm1(p.expression.astype(np.float64)).sum(), 1543, rtol=1e-4)
    assert p.metadata["decoder_gene_coverage"] == 1.0
    micro = profiles_from_counts(counts, symbols, "tahoe", store=store, mode="micro", k=20, seed=1)
    assert len(micro) == 3 and micro[0].metadata["n_cells"] == 20


def test_preprocess_rejects_normalized_data():
    with pytest.raises(ValueError, match="raw counts"):
        check_raw_counts(np.log1p(np.array([[1.0, 2.0, 3.0]])))


def test_single_sample_screen_leaves_scores_missing(cg, tmp_path):
    run_screen(cg, [cg.knockdown("GENE001")], cg.control("tahoe", 0), tmp_path,
               replicates=1, readout_genes=["GENE010"])
    with (tmp_path / "summary.csv").open() as f:
        row = next(csv.DictReader(f))
    assert row["GENE010_mean_lfc"]
    assert row["GENE010_sd_lfc"] == row["GENE010_t"] == row["GENE010_z"] == ""
    assert row["GENE010_reference_z"] == ""
    with np.load(tmp_path / "vectors/chunk_00000.npz") as vectors:
        assert np.isnan(vectors["sd_lfc"]).all()


def test_baseline_only_readouts_are_unranked_per_gene(cg, tmp_path, monkeypatch):
    from cellgemma_kit.backends import Generation

    control = cg.control("tahoe", 0)
    perts = [cg.raw(name, id=name) for name in ("uncalled", "called")]
    i = int(np.argmax(cg.prompt(perts[0], control).baseline - control.expression))
    gene, other = control.genes[i], control.genes[i - 1]
    x, y = Generation("+" + gene), Generation("-" + other)
    monkeypatch.setattr(cg.backend, "generate", lambda *args: [[y, y, y], [x, x, y]])
    path = run_screen(cg, perts, control, tmp_path, replicates=3, readout_genes=[gene, other])
    called, uncalled = csv.DictReader(path.open())
    assert (called["id"], uncalled["id"]) == ("called", "uncalled")
    assert uncalled[f"{gene}_baseline_only"] == "True"
    assert uncalled[f"{gene}_z"] == "" and float(uncalled[f"{gene}_mean_residual"]) == 0
    assert called[f"{gene}_baseline_only"] == "False"
    assert called[f"{gene}_z"] == called[f"{gene}_reference_z"]
    assert float(uncalled[f"{gene}_reference_z"]) > float(called[f"{gene}_z"])
    assert uncalled[f"{other}_z"] != ""  # eligibility is per readout


def test_control_profile_roundtrip(store, tmp_path):
    c = CellGemma(make_backend("mock"), store=store).control("tahoe", 2)
    path = c.save(tmp_path / "c.json")
    back = ControlProfile.load(path, store)
    with pytest.raises(ValueError, match="does not match"):
        ControlProfile.load(path, store, decoder="k562")
    np.testing.assert_allclose(back.expression, c.expression, atol=1e-6)
    with pytest.raises(ValueError):
        ControlProfile("tahoe", ["A"], np.array([-1.0]))


def test_cli_key_needs_https_or_loopback(monkeypatch):
    from argparse import Namespace
    from cellgemma_kit.cli import _backend

    monkeypatch.setenv("TEST_KEY", "example")
    args = Namespace(backend="openai", api_key_env="TEST_KEY", model="test", mode="chat", max_concurrency=1)
    for args.base_url in ("http://gpu.example.org/v1", "http://localhost.example.org/v1"):
        with pytest.raises(ValueError, match="HTTPS"):
            _backend(args)
    for args.base_url in ("https://gateway.example.org/v1", "http://127.0.0.1:18080/v1"):
        _backend(args).close()


@pytest.mark.parametrize("response", [[], [[]], ["garbage"], ["+UNKNOWN"]])
def test_bad_backend_output_is_never_a_prediction(cg, monkeypatch, response):
    from cellgemma_kit.backends.base import Generation

    if response and isinstance(response[0], str):
        response = [[Generation(response[0])]]
    monkeypatch.setattr(cg.backend, "generate", lambda *args: response)
    with pytest.raises(RuntimeError, match="Backend returned"):
        cg.predict(cg.knockdown("GENE001"), cg.control("tahoe", 0), replicates=1)


def test_resume_rejects_changed_inputs_and_partial_files(cg, tmp_path):
    from dataclasses import replace

    control = cg.control("tahoe", 0)
    pert = cg.knockdown("GENE001")
    run_screen(cg, [pert], control, tmp_path)
    before = (tmp_path / "provenance.json").read_bytes()
    for p, c, options in [
        (replace(pert, text="different"), control, {}),
        (pert, replace(control, expression=control.expression + 0.001), {}),
        (pert, control, {"replicates": 1}),
    ]:
        with pytest.raises(ValueError, match="Incompatible"):
            run_screen(cg, [p], c, tmp_path, **options)
    with (tmp_path / "replicates.jsonl").open("a") as f:
        f.write('{"id":"partial","replicate":0}\n')
    with pytest.raises(ValueError, match="Inconsistent"):
        run_screen(cg, [pert], control, tmp_path)
    assert (tmp_path / "provenance.json").read_bytes() == before


def test_merge_requires_complete_compatible_shards_and_empty_destination(cg, tmp_path):
    from cellgemma_kit.screen import merge_screens

    a, b, out = [tmp_path / name for name in ("a", "b", "out")]
    for i, dest in enumerate((a, b)):
        run_screen(cg, [cg.knockdown(f"GENE00{i}")], cg.control("tahoe", 0), dest,
                   extra_provenance={"command": f"screen {dest}"}, sampling=SamplingConfig(seed=i), should_stop=lambda: dest == b)
    with pytest.raises(ValueError, match="Incomplete"):
        merge_screens([a, b], out)
    assert not out.exists()
    run_screen(cg, [cg.knockdown("GENE001")], cg.control("tahoe", 0), b, sampling=SamplingConfig(seed=1))
    summary = merge_screens([a, b], out)
    assert len(list(csv.DictReader(summary.open()))) == 2
    with pytest.raises(ValueError, match="empty"):
        merge_screens([a, b], a)


def test_mlx_backend_records_each_sample_seed(monkeypatch):
    import sys
    import types

    from cellgemma_kit.backends.local import MLXBackend

    seeded = []

    class Tokenizer:
        def add_eos_token(self, token):
            pass

        def encode(self, text, add_special_tokens):
            return [1, 2, 3]

    step = types.SimpleNamespace(text="+GENE001 -GENE002<turn|>", generation_tokens=3, finish_reason="stop")
    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.load = lambda path: (object(), Tokenizer())
    mlx_lm.stream_generate = lambda *args, **kwargs: iter([step])
    mlx_lm.sample_utils = types.ModuleType("mlx_lm.sample_utils")
    mlx_lm.sample_utils.make_sampler = lambda **kwargs: None
    mlx = types.ModuleType("mlx")
    mlx.core = types.ModuleType("mlx.core")
    mlx.core.random = types.SimpleNamespace(seed=seeded.append)
    for module in (mlx, mlx.core, mlx_lm, mlx_lm.sample_utils):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    backend = MLXBackend("fake-model")
    out = backend.generate(["a", "b"], 2, SamplingConfig(seed=7))
    # Same layout as the mlx-http service backend and run_screen: 1,000 per input.
    assert [g.seed for gens in out for g in gens] == [7, 8, 1007, 1008] == seeded
    assert out[0][0].text == "+GENE001 -GENE002"
    assert [g.seed for g in backend.generate(["a"], 2, SamplingConfig())[0]] == [None, None]


def test_vllm_backend_uses_vllms_builtin_sampler(monkeypatch):
    """FlashInfer's sampler compiles CUDA code with nvcc at startup, which failed on the cluster."""
    import os
    import sys
    import types

    from cellgemma_kit.backends.local import VLLMOfflineBackend

    seen = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            seen.update(env=os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"), kwargs=kwargs)

        def get_tokenizer(self):
            return None

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLM))
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "placeholder")  # restored after the test
    monkeypatch.delenv("VLLM_USE_FLASHINFER_SAMPLER")
    VLLMOfflineBackend(model="/models/cellgemma-e4b")
    assert seen["env"] == "0" and seen["kwargs"]["dtype"] == "bfloat16"
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "1")  # an explicit choice wins
    VLLMOfflineBackend(model="/models/cellgemma-e4b")
    assert seen["env"] == "1"
