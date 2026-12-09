"""Tests for models: the shared interface, the baseline GNN and the registry."""
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from bnp import data, models


@pytest.fixture(name="batch")
def fixture_batch(data_dir: Path) -> Batch:
    """7 loaded graphs, including the one without edges (graph 0)."""
    train, _ = data.load_dataset(data_dir)
    return Batch.from_data_list(train[:7])


@pytest.mark.parametrize("use_node_id", [False, True])
def test_baseline_interface(batch: Batch, use_node_id: bool) -> None:
    """One finite logit per graph (also without edges) and gradients reach every parameter."""
    torch.manual_seed(0)
    model = models.BaselineEdgeGNN(hidden_dim=8, num_layers=2, use_node_id=use_node_id)
    logits = model(batch)
    assert logits.shape == (7,) and torch.isfinite(logits).all()
    logits.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_node_identity_changes_output(batch: Batch) -> None:
    """With node identity on, relabelling the nodes changes the prediction."""
    torch.manual_seed(0)
    model = models.BaselineEdgeGNN(hidden_dim=8, use_node_id=True).eval()
    shuffled = batch.clone()
    shuffled.node_id = torch.randperm(data.N_NODES).repeat(7)
    assert not torch.allclose(model(batch), model(shuffled))


def test_build_model() -> None:
    """Models are built by name with their parameters; unknown names list the options."""
    model = models.build_model({"name": "baseline_edge_gnn", "hidden_dim": 4})
    assert isinstance(model, models.BaselineEdgeGNN)
    with pytest.raises(KeyError, match="baseline_edge_gnn"):
        models.build_model({"name": "does_not_exist"})
