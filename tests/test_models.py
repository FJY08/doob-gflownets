import torch
import pytest
import numpy as np
from doob_gfn import ConvexDoob, FlexibleDoob, doob_log_probs
from doob_gfn.finite import models, evaluation, training
from doob_gfn.finite.dictionary import dictionary
from doob_gfn.finite.ablations import coefficients
from examples.tiny_hypergrid import grid
from experiments.backend import build_model, pb_check
from analysis.slopes import ExactDP, diagnose


@pytest.mark.parametrize("cls", [ConvexDoob, FlexibleDoob])
def test_anchor_mask_and_shift(cls):
    torch.manual_seed(7)
    model = cls(4).double()
    beta = torch.tensor([0.0, 0.5, 1.0, 30.0], dtype=torch.float64)
    field = model(torch.randn(2, 3, 4, dtype=torch.float64), beta)
    torch.testing.assert_close(field[0], torch.zeros_like(field[0]))
    legal = torch.tensor([[1, 0, 1], [1, 1, 0]], dtype=torch.bool)
    base = torch.randn(2, 3, dtype=torch.float64)
    logp = doob_log_probs(base, field, legal)
    torch.testing.assert_close(logp, doob_log_probs(base, field + torch.randn(4, 2, 1), legal))
    torch.testing.assert_close(logp[0].exp(), base.masked_fill(~legal, -torch.inf).softmax(-1))
    assert (logp.exp()[:, ~legal] == 0).all()
    with pytest.raises(ValueError):
        doob_log_probs(base, field, legal & False)


def test_convex_slopes():
    beta = torch.linspace(0, 100, 401, dtype=torch.float64)
    z = ConvexDoob(3).double()(torch.randn(16, 3, dtype=torch.double), beta)
    slopes = z.diff(dim=0) / 0.25
    assert slopes.min() >= -1e-8 and slopes.max() <= 1 + 1e-8
    assert slopes.diff(dim=0).min() > -1e-8
    assert dictionary("k1")[0].item() == 7
    for k in range(2, 25):
        centers, _ = dictionary(f"k{k}")
        assert len(centers) == k and centers[0] == 0.5 and centers[-1] == 40
    eta = torch.randn(5, 14, dtype=torch.float64)
    assert torch.all(coefficients(eta, "CM") >= 0)
    q = coefficients(eta, "SF").cumsum(-1)[:, :-1]
    assert (q >= 0).all() and (q <= 1).all()


@pytest.mark.parametrize("method", ["c0", "p0", "layer", "logit", "hybrid"])
def test_one_update_and_mass(method):
    g = grid()
    m = models.make_model(g, method, 7)
    beta, u = training.Streams(7, 2, g.max_length, "narrow_uniform").draw()
    paths = training.Sampler(m.policy)(beta, u)
    training.update(m, training.make_optimizer(m), paths, beta, g.utility[paths.terminals])
    laws, _ = evaluation.full_laws(m, [0.0, 8.0, 96.0])
    np.testing.assert_allclose(laws.sum(1), 1.0, atol=1.0e-10)
    assert np.isfinite(laws).all()


def test_pb_and_diagnostics():
    g = grid()
    for pb in ("fixed", "state_only", "temperature_conditioned"):
        m = build_model({"models": models}, g, "layer", 71, pb)
        assert pb_check(m, pb)["temperature_independent"] == (pb != "temperature_conditioned")
    with pytest.raises(ValueError):
        build_model({"models": models}, g, "c0", 71, "temperature_conditioned")
    assert ExactDP(g).evaluate(96)["exact_target_tv"] < 1e-10
    result = diagnose(models.make_model(g, "c0", 7), "C0", 24)
    for v in result["variants"].values():
        assert v["terminal_kl"] <= v["path_kl"] + 1e-8
