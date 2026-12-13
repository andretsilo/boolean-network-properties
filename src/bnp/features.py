"""
Describe each graph by simple structural properties, computed from the graph alone.

Used to find what models miss (error analysis), to explain predictions and as optional model
inputs. Edge types follow the edge features: sign (pos/neg), necessary (0/1), sufficient (0/1).
A feedback loop is positive when it has an even number of inhibiting (negative) edges.

Fixed-length representations (`typed_edges`, `signed_influence`, `type_degrees`) index ordered
node pairs as `source * 53 + target` and are used by the linear probe (`baselines`).
"""
from itertools import product

import networkx as nx
import numpy as np
import pandas as pd
from torch_geometric.data import Data

from bnp.data import N_NODES, edge_types

EDGE_TYPES = [f"edges_{sign}_nec{nec}_suf{suf}"
              for sign, nec, suf in product(("pos", "neg"), (0, 1), (0, 1))]


def signed_loops(edges: np.ndarray) -> dict[str, int]:
    """
    Count positive and negative directed cycles of length 2 and 3 (self-loops excluded).

    ### Inputs:
    - `edges`: int array `[n_edges, 3]` of rows (source, target, sign)

    ### Outputs:
    - counts `loops2_pos`, `loops2_neg`, `loops3_pos`, `loops3_neg`
    """
    digraph = nx.DiGraph()
    digraph.add_weighted_edges_from(edges, weight="sign")
    counts = dict.fromkeys(["loops2_pos", "loops2_neg", "loops3_pos", "loops3_neg"], 0)
    for cycle in nx.simple_cycles(digraph, length_bound=3):
        if len(cycle) == 1:
            continue
        steps = zip(cycle, cycle[1:] + cycle[:1])
        n_negative = sum(digraph[a][b]["sign"] < 0 for a, b in steps)
        counts[f"loops{len(cycle)}_{'neg' if n_negative % 2 else 'pos'}"] += 1
    return counts


def graph_properties(graphs: list[Data]) -> pd.DataFrame:
    """
    One row of structural properties per graph, in input order.

    ### Inputs:
    - `graphs`: graphs with `edge_index` `[2, n_edges]` and `edge_attr` `[n_edges, 3]`

    ### Outputs:
    - table with columns: `n_edges`, the 8 `EDGE_TYPES` counts, `self_loops_pos`,
      `self_loops_neg`, `max_in_degree`, `max_out_degree`, `loops2_pos`, `loops2_neg`,
      `loops3_pos`, `loops3_neg`
    """
    rows = []
    for graph in graphs:
        source, target = graph.edge_index.numpy()
        sign, nec, suf = graph.edge_attr.numpy().astype(int).T
        positive, self_loop = sign > 0, source == target
        row = {"n_edges": len(source)}
        for name, (is_pos, n, s) in zip(EDGE_TYPES, product((True, False), (0, 1), (0, 1))):
            row[name] = int(np.sum((positive == is_pos) & (nec == n) & (suf == s)))
        row["self_loops_pos"] = int(np.sum(self_loop & positive))
        row["self_loops_neg"] = int(np.sum(self_loop & ~positive))
        row["max_in_degree"] = int(np.bincount(target).max()) if len(target) else 0
        row["max_out_degree"] = int(np.bincount(source).max()) if len(source) else 0
        row.update(signed_loops(np.column_stack([source, target, sign])))
        rows.append(row)
    return pd.DataFrame(rows)


def typed_edges(graphs: list[Data]) -> np.ndarray:
    """
    Edge features per ordered node pair, 0 where there is no edge.

    ### Outputs:
    - `float32 [n_graphs, 3 * 53 * 53]`: blocks sign, necessary, sufficient, each indexed by pair
    """
    vectors = np.zeros((len(graphs), 3, N_NODES * N_NODES), dtype=np.float32)
    for row, graph in enumerate(graphs):
        source, target = graph.edge_index.numpy()
        vectors[row][:, source * N_NODES + target] = graph.edge_attr.numpy().T
    return vectors.reshape(len(graphs), -1)


def signed_influence(graphs: list[Data], steps: int) -> np.ndarray:
    """
    Signed walk counts between node pairs in exactly `steps` steps.

    Entry `(i, j)` of the signed adjacency matrix to the power `steps`: positive when the walks
    from i to j mostly activate j (an even number of inhibitions), negative otherwise.

    ### Outputs:
    - `float32 [n_graphs, 53 * 53]`, indexed by pair
    """
    influence = np.zeros((len(graphs), N_NODES * N_NODES), dtype=np.float32)
    for row, graph in enumerate(graphs):
        source, target = graph.edge_index.numpy()
        signed = np.zeros((N_NODES, N_NODES))
        signed[source, target] = graph.edge_attr[:, 0].numpy()
        influence[row] = np.linalg.matrix_power(signed, steps).reshape(-1)
    return influence


def type_degrees(graphs: list[Data]) -> np.ndarray:
    """
    Number of incoming and outgoing edges of each edge type, per node.

    ### Outputs:
    - `float32 [n_graphs, 2 * 8 * 53]`: incoming block then outgoing block, each `type * 53 + node`
    """
    degrees = np.zeros((len(graphs), 2, 8, N_NODES), dtype=np.float32)
    for row, graph in enumerate(graphs):
        source, target = graph.edge_index.numpy()
        types = edge_types(graph.edge_attr).numpy()
        np.add.at(degrees[row, 0], (types, target), 1)
        np.add.at(degrees[row, 1], (types, source), 1)
    return degrees.reshape(len(graphs), -1)


def rule_counts(graphs: list[Data]) -> np.ndarray:
    """
    Each gene's rule without its regulators' names: incoming edges counted by edge type.

    ### Outputs:
    - `float32 [n_graphs, 8 * 53]`, indexed `type * 53 + gene`
    """
    return type_degrees(graphs)[:, :8 * N_NODES]
