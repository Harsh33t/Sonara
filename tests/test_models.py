"""AASIST head tests: shapes, capacity, and that nothing is silently dead."""

from __future__ import annotations

import pytest
import torch

from kavach.models.aasist import AASIST, AasistConfig
from kavach.models.graph_layers import GraphAttentionLayer, GraphPool, HtrgGraphAttentionLayer


@pytest.fixture(scope="module")
def model() -> AASIST:
    torch.manual_seed(0)
    return AASIST()


def test_forward_shape(model):
    logits = model(torch.randn(4, 199, 1024))
    assert logits.shape == (4, 2)


@pytest.mark.parametrize("n_frames", [66, 99, 199, 299])
def test_variable_length_input(model, n_frames):
    """Streaming chunks will not always be exactly 4 s, so length must not be baked in."""
    assert model(torch.randn(2, n_frames, 1024)).shape == (2, 2)


def test_backbone_parameter_count_matches_the_paper(model):
    """AASIST is a ~300k-parameter backbone. The SSL projection is separate and large,
    so check the backbone alone or the number looks wrong."""
    proj = sum(p.numel() for p in model.ssl_proj.parameters())
    backbone = model.num_parameters() - proj
    assert 250_000 < backbone < 350_000, f"backbone has {backbone:,} params, expected ~300k"


def test_every_parameter_receives_gradient(model):
    model.train()
    logits = model(torch.randn(4, 199, 1024))
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 0, 1]))
    model.zero_grad()
    loss.backward()
    dead = [n for n, p in model.named_parameters() if p.grad is None]
    assert not dead, f"parameters with no gradient: {dead}"


def test_score_is_a_scalar_per_utterance(model):
    model.eval()
    scores = model.score(torch.randn(8, 199, 1024))
    assert scores.shape == (8,)
    assert torch.isfinite(scores).all()


def test_score_polarity_follows_the_bonafide_logit(model):
    """score() must be higher for bonafide. If this inverts, every EER inverts."""
    model.eval()
    with torch.no_grad():
        features = torch.randn(6, 199, 1024)
        logits = model(features)
        scores = model.score(features)
    margin = logits[:, 1] - logits[:, 0]
    assert torch.equal(torch.argsort(scores), torch.argsort(margin))


def test_embedding_dim_is_five_times_gat_dim(model):
    _, embedding = model(torch.randn(2, 199, 1024), return_embedding=True)
    assert embedding.shape == (2, 5 * model.config.gat_dims[1])


def test_rejects_wrong_input_rank(model):
    with pytest.raises(ValueError):
        model(torch.randn(4, 1024))


def test_base_model_dimension_variant():
    """wav2vec2-base is the documented VRAM escape hatch; it must actually work."""
    small = AASIST(AasistConfig(ssl_dim=768))
    assert small(torch.randn(2, 199, 768)).shape == (2, 2)


def test_eval_mode_is_deterministic(model):
    model.eval()
    features = torch.randn(3, 199, 1024)
    with torch.no_grad():
        assert torch.allclose(model(features), model(features))


def test_train_mode_dropout_actually_perturbs(model):
    model.train()
    torch.manual_seed(1)
    features = torch.randn(3, 199, 1024)
    with torch.no_grad():
        assert not torch.allclose(model(features), model(features))


# -- graph primitives -------------------------------------------------------------


def test_graph_attention_preserves_node_count():
    layer = GraphAttentionLayer(64, 32)
    assert layer(torch.randn(4, 23, 64)).shape == (4, 23, 32)


def test_graph_pool_halves_nodes():
    pool = GraphPool(0.5, 32, dropout=0.0)
    assert pool(torch.randn(4, 20, 32)).shape == (4, 10, 32)


def test_graph_pool_always_keeps_at_least_one_node():
    pool = GraphPool(0.1, 32, dropout=0.0)
    assert pool(torch.randn(2, 3, 32)).shape[1] == 1


def test_graph_pool_rejects_invalid_ratio():
    with pytest.raises(ValueError):
        GraphPool(0.0, 32)
    with pytest.raises(ValueError):
        GraphPool(1.5, 32)


def test_heterogeneous_layer_splits_node_types_back_out():
    layer = HtrgGraphAttentionLayer(64, 32)
    x1, x2 = torch.randn(4, 11, 64), torch.randn(4, 7, 64)
    out1, out2, master = layer(x1, x2)
    assert out1.shape == (4, 11, 32)
    assert out2.shape == (4, 7, 32)
    assert master.shape == (4, 1, 32)


def test_heterogeneous_layer_accepts_an_explicit_master():
    layer = HtrgGraphAttentionLayer(64, 32)
    master = torch.randn(4, 1, 64)
    _, _, out_master = layer(torch.randn(4, 11, 64), torch.randn(4, 7, 64), master=master)
    assert out_master.shape == (4, 1, 32)
