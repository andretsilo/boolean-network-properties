"""
Rebuild each gene's Boolean rule from the edge flags and summarise the network's attractors.

Locally monotone networks (as built by BoNesis) let the flags pin down most rules: all inputs
necessary -> AND, all sufficient -> OR, one necessary and sufficient input -> copy. With extra
"neither" inputs `h`, the rule is AND(necessary) & OR(h) or OR(sufficient) | AND(h), so that no
input of `h` is itself necessary or sufficient. Genes with only "neither" inputs are guessed:
at least 2 of them ON (OR when there are fewer than 3). Inhibition negates the input. A gene with
only a self-loop is a free input; a gene without regulators is OFF.

Attractors are computed with mpbn (most permissive semantics, same group as BoNesis); each one
gives every gene a value 0, 1 or "*" (keeps changing).
"""
from itertools import combinations

import mpbn
import numpy as np
from torch_geometric.data import Data

from bnp.data import N_NODES

GENE_DYNAMICS = ["on", "off", "oscillating", "fixed_on", "on_every_setting"]
GRAPH_DYNAMICS = ["attractors", "fixed_points", "cyclic"]
VALUE = {0: 0, 1: 1, "*": 2}


def conj(terms: list[str]) -> str:
    """AND of formulas."""
    return terms[0] if len(terms) == 1 else "(" + " & ".join(terms) + ")"


def disj(terms: list[str]) -> str:
    """OR of formulas."""
    return terms[0] if len(terms) == 1 else "(" + " | ".join(terms) + ")"


def gene_rules(graph: Data) -> dict[str, str]:
    """mpbn rules `{"g<gene>": formula}` rebuilt from the edge flags (see module docstring)."""
    source, target = graph.edge_index.numpy()
    sign, necessary, sufficient = graph.edge_attr.numpy().T
    rules = {}
    for gene in range(N_NODES):
        into = target == gene
        lits = np.array([f"g{u}" if s > 0 else f"!g{u}" for u, s in zip(source[into], sign[into])])
        nec, suf = necessary[into] > 0, sufficient[into] > 0
        other = ~nec & ~suf
        if not into.any():
            rule = "0"
        elif into.sum() == 1 and source[into][0] == gene:
            rule = f"g{gene}"  # free input
        elif not other.any():
            rule = disj(list(lits)) if suf.all() and not nec.all() else conj(list(lits[nec]))
        elif nec.any():
            rule = conj(list(lits[nec]) + [disj(list(lits[other]))])
        elif suf.any():
            rule = disj(list(lits[suf]) + [conj(list(lits[other]))])
        elif other.sum() >= 3:
            rule = disj([conj(list(pair)) for pair in combinations(lits, 2)])
        else:
            rule = disj(list(lits))
        rules[f"g{gene}"] = rule
    return rules


def attractor_features(graph: Data) -> tuple[np.ndarray, np.ndarray]:
    """
    Long-run behaviour of each gene and of the network.

    ### Outputs:
    - `gene`: `[53, len(GENE_DYNAMICS)]`: share of attractors where the gene is ON, OFF or keeps
      changing; ON in some stable state; ON in some attractor under every setting of the inputs
    - `net`: `[len(GRAPH_DYNAMICS)]`: number of attractors, stable states and cyclic attractors
    """
    rules = gene_rules(graph)
    attractors = mpbn.MPBooleanNetwork(rules).attractors()
    table = np.array([[VALUE[a[f"g{v}"]] for v in range(N_NODES)] for a in attractors])
    fixed = (table != 2).all(1)
    inputs = np.array([rules[f"g{v}"] == f"g{v}" for v in range(N_NODES)])
    _, setting = np.unique(table[:, inputs], axis=0, return_inverse=True)
    on_in_setting = np.zeros((setting.max() + 1, N_NODES), dtype=bool)
    np.logical_or.at(on_in_setting, setting.ravel(), table == 1)
    gene = np.stack([(table == 1).mean(0), (table == 0).mean(0), (table == 2).mean(0),
                     ((table == 1) & fixed[:, None]).any(0), on_in_setting.all(0)], axis=1)
    net = np.array([len(table), fixed.sum(), (~fixed).sum()])
    return gene.astype(np.float32), net.astype(np.float32)
