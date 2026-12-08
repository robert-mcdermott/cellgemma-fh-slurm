import numpy as np
import pytest

from cellgemma_kit.decoder import decoder_forward, parse_output, reconstruct

from .conftest import random_decoder_weights


def test_parse_output_keeps_order_and_drops_unknown():
    parsed = parse_output("+A -B +c -ZZZ junk +B - +", {"A", "B", "C"})
    assert parsed.up == ["A", "C", "B"]
    assert parsed.down == ["B"]
    assert parsed.n_unknown == 1
    assert parsed.n_genes == 4


def _torch_reference(weights, features, ctrl_vals):
    """The ExpressionDecoder from the Hugging Face model card, verbatim."""
    torch = pytest.importorskip("torch")
    from torch import nn

    class ExpressionDecoder(nn.Module):
        def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
            super().__init__()
            self.input_dim = input_dim
            self.max_exp_arg = max_exp_arg
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers, d = [self.bn0], input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, features, control_expression):
            eps, ctrl = 1e-6, control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    dec = ExpressionDecoder(12, [32, 32, 32])
    state = {k: torch.from_numpy(np.array(v)) for k, v in weights.items()}
    state["bn0.num_batches_tracked"] = torch.tensor(0)
    state["mlp.0.num_batches_tracked"] = torch.tensor(0)
    dec.load_state_dict(state)
    dec.eval()
    with torch.no_grad():
        return dec(torch.tensor(features), torch.tensor(ctrl_vals)).numpy().ravel()


def test_numpy_decoder_matches_pytorch_reference():
    w = random_decoder_weights(seed=7)
    # make bn0 and mlp.0 identical, as in the real checkpoints (same module, two names)
    for k in ("weight", "bias", "running_mean", "running_var"):
        w[f"mlp.0.{k}"] = w[f"bn0.{k}"]
    rng = np.random.default_rng(1)
    n = 500
    feats = np.zeros((n, 12), dtype=np.float32)
    feats[:, 0] = rng.integers(0, 2, n)
    feats[:, 1] = rng.integers(0, 2000, n)
    feats[:, 2] = 1000
    feats[:, 3] = 1000
    feats[:, 11] = 1.0
    ctrl = rng.uniform(0, 3, n).astype(np.float32)
    ours = decoder_forward(w, feats, ctrl)
    ref = _torch_reference(w, feats, ctrl)
    np.testing.assert_allclose(ours, ref, rtol=1e-5, atol=1e-6)


def test_reconstruct_never_negative():
    w = random_decoder_weights(seed=3)
    genes = [f"G{i}" for i in range(50)]
    ctrl = np.random.default_rng(0).uniform(0, 2, 50).astype(np.float32)
    baseline = np.maximum(0, ctrl - 0.1).astype(np.float32)
    parsed = parse_output(" ".join(f"{'+-'[i % 2]}G{i}" for i in range(40)), set(genes))
    rec = reconstruct(parsed, genes, ctrl, baseline, w)
    assert rec.predicted_expression.shape == (50,)
    assert np.all(rec.predicted_expression >= 0)
    untouched = [i for i in range(40, 50)]
    np.testing.assert_allclose(rec.residual[untouched], 0)
    np.testing.assert_allclose(rec.predicted_lfc, rec.predicted_expression - ctrl, atol=1e-6)
