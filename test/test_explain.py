"""Tests for explain: single-edge edits and switching off parts of the Boolean update."""
import numpy as np
import torch
from torch_geometric.data import Data

from bnp import explain, models, training

CPU = torch.device("cpu")


def small_graph() -> Data:
    """0 -> 2 necessary, 1 -> 2 sufficient, 2 -> 3 neither (53 nodes, as in the data)."""
    return Data(edge_index=torch.tensor([[0, 1, 2], [2, 2, 3]]),
                edge_attr=torch.tensor([[1., 1., 0.], [1., 0., 1.], [-1., 0., 0.]]),
                num_nodes=53, node_id=torch.arange(53))


def test_edit_edge() -> None:
    """An edit changes one edge only and leaves the original graph untouched."""
    graph = small_graph()
    removed = explain.edit_edge(graph, 1, "remove")
    assert removed.edge_index.tolist() == [[0, 2], [2, 3]]
    assert removed.edge_attr.tolist() == [[1., 1., 0.], [-1., 0., 0.]]
    flipped = explain.edit_edge(graph, 0, "necessary")
    assert flipped.edge_attr.tolist() == [[1., 0., 0.], [1., 0., 1.], [-1., 0., 0.]]
    flipped = explain.edit_edge(graph, 2, "sufficient")
    assert flipped.edge_attr[2].tolist() == [-1., 0., 1.]
    assert graph.edge_attr.tolist() == small_graph().edge_attr.tolist()


def test_edge_effects() -> None:
    """One row per edge and edit; change = prediction after the edit minus before."""
    torch.manual_seed(0)
    fold_models = [models.BooleanGNN(hidden_dim=8, steps=2) for _ in range(2)]
    graph = small_graph()
    effects = explain.edge_effects(fold_models, graph, CPU)
    assert len(effects) == 3 * len(explain.EDITS)
    assert list(effects.columns) == ["edge", "source", "target", "kind", "change"]
    row = effects[(effects.edge == 0) & (effects.kind == "remove")].iloc[0]
    expected = (explain.ensemble_predict(fold_models, [explain.edit_edge(graph, 0, "remove")], CPU)
                - explain.ensemble_predict(fold_models, [graph], CPU))[0]
    assert (row.source, row.target) == (0, 2) and np.isclose(row.change, expected, atol=1e-6)


def test_without_part() -> None:
    """Switching off the AND part changes predictions only while active, then restores it."""
    torch.manual_seed(0)
    model = models.BooleanGNN(hidden_dim=8, steps=2)
    graph = small_graph()
    before = training.predict(model, [graph], CPU)
    with explain.without_part(model, "and"):
        assert not model.conv.parts[0].weight.any()
        during = training.predict(model, [graph], CPU)
    assert not np.allclose(before, during)
    assert np.allclose(training.predict(model, [graph], CPU), before)


def test_mask_features() -> None:
    """Masked columns are set to 0 (the mean after standardising); originals are untouched."""
    graph = small_graph()
    graph.x = torch.ones(53, 4)
    masked = explain.mask_features([graph], [1, 3])
    assert masked[0].x[:, [1, 3]].abs().sum() == 0 and masked[0].x[:, [0, 2]].eq(1).all()
    assert graph.x.eq(1).all()
