"""
Describe each graph by simple structural properties, computed from the graph alone.

Used to find what models miss (error analysis), to explain predictions and as optional model
inputs. Edge types follow the edge features: sign (pos/neg), necessary (0/1), sufficient (0/1).
A feedback loop is positive when it has an even number of inhibiting (negative) edges.

Fixed-length representations (`typed_edges`, `signed_influence`, `type_degrees`) index ordered
node pairs as `source * 53 + target` and are used by the linear probe (`baselines`).
"""
from itertools import product
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from bnp import dynamics, fileio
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



GATE_GENE = 13  # edits of edges into this gene switch psi most often (notebook 05)
LOOP_LENGTHS = range(2, 7)
NODE_FEATURES = (
    [f"in_type{t}" for t in range(8)] + [f"out_type{t}" for t in range(8)]
    + ["input", "output", "self_loop", "self_loop_sign"]
    + [f"loops{k}_{s}" for k in LOOP_LENGTHS for s in ("pos", "neg")] + ["feedback_size"]
    + ["near_input", "near_gene13"]
    + dynamics.GENE_DYNAMICS + dynamics.GRAPH_DYNAMICS)


FEATURE_GROUPS = {
    "rule shape": NODE_FEATURES[:16],
    "role": NODE_FEATURES[16:20],
    "circuits": NODE_FEATURES[20:31],
    "position": NODE_FEATURES[31:33],
    "gene dynamics": dynamics.GENE_DYNAMICS,
    "network dynamics": dynamics.GRAPH_DYNAMICS,
}


def node_features(graphs: list[Data]) -> np.ndarray:
    """
    Per-gene features of each network, computed from its own wiring (names in `NODE_FEATURES`).

    - rule shape: incoming / outgoing edges per edge type (`in_type*`, `out_type*`)
    - role: input (self-loop, no other regulator), output (regulates no other gene), self-loop
    - circuits: log(1 + number) of positive and negative closed walks of length 2-6 through the
      gene (cycles for lengths 2-3), and the size of its feedback component (0 outside cycles)
    - position: 1 / (1 + steps) from the nearest input and to `GATE_GENE` (0 when unreachable)
    - dynamics: the gene's attractor summary and the network's attractor counts (log scale),
      from `dynamics.attractor_features`

    ### Outputs:
    - `float32 [n_graphs, 53, len(NODE_FEATURES)]`
    """
    table = np.zeros((len(graphs), N_NODES, len(NODE_FEATURES)), dtype=np.float32)
    degrees = np.reshape(type_degrees(graphs), (len(graphs), 16, N_NODES))
    table[:, :, :16] = degrees.transpose(0, 2, 1)
    for row, graph in enumerate(graphs):
        gene, net = dynamics.attractor_features(graph)
        table[row, :, 16:] = np.hstack([wiring_properties(graph), gene,
                                        np.tile(np.log1p(net), (N_NODES, 1))])
    return table


def wiring_properties(graph: Data) -> np.ndarray:
    """Role, circuit and position columns of `NODE_FEATURES`, `[53, 17]`."""
    source, target = graph.edge_index.numpy()
    sign = graph.edge_attr[:, 0].numpy()
    loop = source == target
    signed = np.zeros((N_NODES, N_NODES))
    signed[source[~loop], target[~loop]] = sign[~loop]
    linked = (signed != 0).astype(float)
    self_loop, loop_sign = np.zeros(N_NODES), np.zeros(N_NODES)
    self_loop[source[loop]], loop_sign[source[loop]] = 1, sign[loop]
    is_input = (self_loop > 0) & (linked.sum(0) == 0)
    columns = [is_input, linked.sum(1) == 0, self_loop, loop_sign]

    # a closed walk is positive when it has an even number of inhibitions: count both signs
    walks, signed_walks = np.eye(N_NODES), np.eye(N_NODES)
    for length in range(1, max(LOOP_LENGTHS) + 1):
        walks, signed_walks = walks @ linked, signed_walks @ signed
        if length in LOOP_LENGTHS:
            total, net = np.diagonal(walks), np.diagonal(signed_walks)
            columns += [np.log1p((total + net) / 2), np.log1p((total - net) / 2)]

    digraph = nx.DiGraph()
    digraph.add_nodes_from(range(N_NODES))
    digraph.add_edges_from(zip(source[~loop].tolist(), target[~loop].tolist()))
    feedback = np.zeros(N_NODES)
    for component in nx.strongly_connected_components(digraph):
        if len(component) > 1:
            feedback[list(component)] = len(component)
    from_input = nx.multi_source_dijkstra_path_length(digraph, set(np.flatnonzero(is_input))) \
        if is_input.any() else {}
    to_gate = nx.single_source_shortest_path_length(digraph.reverse(), GATE_GENE)

    def nearness(steps: dict) -> np.ndarray:
        return np.array([1 / (1 + steps[v]) if v in steps else 0.0 for v in range(N_NODES)])

    columns += [feedback, nearness(from_input), nearness(to_gate)]
    return np.array(columns, dtype=np.float64).T


def attach_node_features(graphs: list[Data], path: str | Path) -> None:
    """
    Set `graph.x` to the per-gene features, standardised over all given graphs.

    Features are computed once and cached at `path` (the cache must belong to these graphs, in
    this order). Pass train and test graphs together: no labels are used.
    """
    path = Path(path)
    if path.exists():
        table = fileio.read(path)
    else:
        print(f"computing node features for {len(graphs)} graphs (cached in {path})")
        table = torch.from_numpy(node_features(graphs))
        fileio.write(table, path)
    table = (table - table.mean((0, 1))) / (table.std((0, 1)) + 1e-6)
    for graph, x in zip(graphs, table):
        graph.x = x
