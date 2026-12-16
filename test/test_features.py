"""Tests for features: per-graph structural properties."""
import numpy as np
import torch
from torch_geometric.data import Data

from bnp import features

N_NODES = 53


def graph(edges: list[tuple[int, int, int, int, int]]) -> Data:
    """Graph from rows (source, target, sign, necessary, sufficient)."""
    rows = torch.tensor(edges, dtype=torch.float).reshape(-1, 5)
    return Data(edge_index=rows[:, :2].long().T, edge_attr=rows[:, 2:], num_nodes=N_NODES)


def test_counts_and_degrees() -> None:
    """Edge-type counts add up to the edge count; self-loops and degrees are counted."""
    table = features.graph_properties([
        graph([(0, 1, 1, 1, 0), (2, 1, -1, 0, 0), (3, 3, -1, 0, 1), (4, 4, 1, 0, 0)]),
        graph([]),
    ])
    assert len(table) == 2
    first = table.iloc[0]
    type_columns = [c for c in table.columns if c.startswith("edges_")]
    assert len(type_columns) == 8
    assert first[type_columns].sum() == first.n_edges == 4
    assert first["edges_pos_nec1_suf0"] == 1 and first["edges_neg_nec0_suf1"] == 1
    assert (first.self_loops_pos, first.self_loops_neg) == (1, 1)
    assert (first.max_in_degree, first.max_out_degree) == (2, 1)
    assert (table.iloc[1] == 0).all()


def test_signed_loops() -> None:
    """Two- and three-node cycles are counted once each, signed by their inhibiting edges."""
    table = features.graph_properties([
        graph([(0, 1, 1, 0, 0), (1, 0, 1, 0, 0)]),
        graph([(0, 1, 1, 0, 0), (1, 2, -1, 0, 0), (2, 0, 1, 0, 0), (5, 5, -1, 0, 0)]),
    ])
    two, three = table.iloc[0], table.iloc[1]
    assert (two.loops2_pos, two.loops2_neg, two.loops3_pos, two.loops3_neg) == (1, 0, 0, 0)
    assert (three.loops2_pos, three.loops2_neg, three.loops3_pos, three.loops3_neg) == (0, 0, 0, 1)


PAIRS = N_NODES * N_NODES


def test_typed_edges() -> None:
    """Sign, necessary and sufficient blocks, one entry per ordered node pair."""
    vectors = features.typed_edges([graph([(2, 5, -1, 0, 1)]), graph([])])
    assert vectors.shape == (2, 3 * PAIRS)
    slot = 2 * N_NODES + 5
    assert vectors[0, slot] == -1 and vectors[0, 2 * PAIRS + slot] == 1
    assert vectors[0].sum() == 0 and abs(vectors[0]).sum() == 2
    assert not vectors[1].any()


def test_signed_influence() -> None:
    """Two inhibitions in a row make an activation two steps away."""
    influence = features.signed_influence([graph([(0, 1, -1, 0, 0), (1, 2, -1, 0, 0)])], steps=2)
    assert influence.shape == (1, PAIRS)
    assert influence[0, 0 * N_NODES + 2] == 1 and abs(influence[0]).sum() == 1


def test_type_degrees() -> None:
    """Incoming and outgoing counts per node and edge type each add up to the edge count."""
    degrees = features.type_degrees([graph([(0, 1, 1, 1, 0), (2, 1, -1, 0, 0), (3, 3, -1, 0, 1)])])
    assert degrees.shape == (1, 2 * 8 * N_NODES)
    incoming, outgoing = degrees[0, :8 * N_NODES], degrees[0, 8 * N_NODES:]
    assert incoming.sum() == outgoing.sum() == 3


def test_rule_counts() -> None:
    """Each gene's rule: incoming edges counted by type, regulator names dropped."""
    counts = features.rule_counts([graph([(0, 5, 1, 1, 0), (2, 5, 1, 1, 0), (5, 0, -1, 0, 1)])])
    assert counts.shape == (1, 8 * N_NODES)
    per_type = counts.reshape(8, N_NODES)  # type * 53 + gene
    assert per_type[:, 5].sum() == 2 and per_type[:, 5].max() == 2  # two inputs of one type
    assert per_type[:, 0].sum() == 1 and counts.sum() == 3



def test_node_features() -> None:
    """Per-gene features from one network: rule shape, role, circuits, position, dynamics."""
    # 0 is an input (self-loop only), 1 <-> 2 is a negative 2-cycle, 2 feeds gene 13
    net = graph([(0, 0, 1, 1, 1), (0, 1, 1, 1, 0), (1, 2, 1, 0, 1), (2, 1, -1, 0, 0),
                 (2, 13, 1, 1, 0)])
    table = features.node_features([net, net])
    assert table.shape == (2, N_NODES, len(features.NODE_FEATURES))
    col = {name: table[0, :, i] for i, name in enumerate(features.NODE_FEATURES)}
    assert col["in_type2"][1] == 1 and col["in_type4"][1] == 1  # 0->1 nec, 2->1 inhibiting
    assert col["out_type1"][1] == 1  # 1->2 sufficient
    assert col["input"][[0, 1, 13]].tolist() == [1, 0, 0]
    assert col["output"][[0, 2, 13]].tolist() == [0, 0, 1]
    assert col["self_loop"][0] == 1 and col["self_loop"][1] == 0
    assert np.allclose(col["loops2_neg"][[1, 2, 0]], [np.log(2), np.log(2), 0])
    assert col["loops2_pos"].sum() == 0 and col["loops3_pos"].sum() == 0
    assert np.isclose(col["loops4_pos"][1], np.log(2))  # 1->2->1->2->1: two inhibitions
    assert col["feedback_size"][[0, 1, 2]].tolist() == [0, 2, 2]
    assert np.allclose(col["near_input"][[0, 1, 2, 13, 5]], [1, 0.5, 1 / 3, 0.25, 0])
    assert np.allclose(col["near_gene13"][[13, 2, 1, 0, 5]], [1, 0.5, 1 / 3, 0.25, 0])
    assert (col["attractors"] == col["attractors"][0]).all() and col["attractors"][0] > 0
    assert col["on"][0] == 0.5  # the free input is ON in half of the attractors
    empty = features.node_features([graph([])])
    assert empty.shape == (1, N_NODES, len(features.NODE_FEATURES))


def test_feature_groups_cover_all() -> None:
    """Every node feature belongs to exactly one group."""
    names = [name for group in features.FEATURE_GROUPS.values() for name in group]
    assert sorted(names) == sorted(features.NODE_FEATURES)


def test_attach_node_features(tmp_path) -> None:
    """Features are computed once, cached, and attached standardised as `x`."""
    graphs = [graph([(0, 0, 1, 1, 1), (0, 1, 1, 1, 0)]), graph([(2, 3, -1, 0, 1)])]
    path = tmp_path / "node_features.pt"
    features.attach_node_features(graphs, path)
    assert path.exists()
    x = torch.cat([g.x for g in graphs])
    assert x.shape == (2 * N_NODES, len(features.NODE_FEATURES))
    assert torch.allclose(x.mean(0), torch.zeros(x.shape[1]), atol=1e-5)
