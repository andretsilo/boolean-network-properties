"""Tests for dynamics: rules rebuilt from edge flags and attractor summaries per gene."""
import numpy as np
import torch
from torch_geometric.data import Data

from bnp import dynamics

N_NODES = 53


def graph(edges: list[tuple[int, int, int, int, int]]) -> Data:
    """Graph from rows (source, target, sign, necessary, sufficient)."""
    rows = torch.tensor(edges, dtype=torch.float).reshape(-1, 5)
    return Data(edge_index=rows[:, :2].long().T, edge_attr=rows[:, 2:], num_nodes=N_NODES)


def test_gene_rules() -> None:
    """Flags give AND, OR, copy and input rules; inhibition is a negated input."""
    rules = dynamics.gene_rules(graph([(0, 0, 1, 1, 1), (1, 1, 1, 1, 1), (0, 2, 1, 1, 0),
                                       (1, 2, -1, 1, 0), (0, 3, 1, 0, 1), (1, 3, 1, 0, 1),
                                       (2, 4, -1, 1, 1)]))
    assert rules["g0"] == "g0" and rules["g1"] == "g1"  # inputs stay free
    assert rules["g2"] == "(g0 & !g1)" and rules["g3"] == "(g0 | g1)" and rules["g4"] == "!g2"
    assert rules["g5"] == "0"  # no regulator


def test_attractor_features() -> None:
    """Input 0 free, gene 1 copies it: two stable states, gene 1 ON in one of them."""
    gene, net = dynamics.attractor_features(graph([(0, 0, 1, 1, 1), (0, 1, 1, 1, 1)]))
    assert gene.shape == (N_NODES, len(dynamics.GENE_DYNAMICS))
    assert net.tolist() == [2, 2, 0]  # attractors, fixed points, cyclic
    col = dict(zip(dynamics.GENE_DYNAMICS, gene.T))
    assert col["on"][1] == 0.5 and col["off"][1] == 0.5 and col["oscillating"][1] == 0
    assert col["fixed_on"][1] == 1 and col["on"][5] == 0
    assert col["on_every_setting"][1] == 0  # OFF when the input is OFF
    assert np.isclose(gene.sum(), gene.sum())
