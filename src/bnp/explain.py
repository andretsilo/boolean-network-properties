"""
Explain trained models by editing their inputs or switching off parts of them.

`mask_features` sets chosen node-feature columns to 0 (their mean, as features are standardised),
to measure what a feature group adds. `edit_edge` changes one edge of a graph (removes it, or
flips its necessary or sufficient flag) and `edge_effects` measures how much each such edit moves
the predicted probability of psi, averaged over fold models. `without_part` switches off one
part of the Boolean update (AND, OR or sum) of a `BooleanGNN`, to see what the model relies on.
"""
from contextlib import contextmanager
from typing import Iterator

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.data import Data

from bnp import training

EDITS = ("remove", "necessary", "sufficient")
PARTS = ("and", "or", "sum")  # order of `LogicConv.parts`


def edit_edge(graph: Data, edge: int, kind: str) -> Data:
    """Copy of `graph` with edge `edge` removed (`kind="remove"`) or one flag flipped."""
    edited = graph.clone()
    if kind == "remove":
        keep = torch.arange(graph.edge_index.size(1)) != edge
        edited.edge_index, edited.edge_attr = graph.edge_index[:, keep], graph.edge_attr[keep]
    else:
        column = 1 if kind == "necessary" else 2  # columns: sign, necessary, sufficient
        edited.edge_attr[edge, column] = 1 - graph.edge_attr[edge, column]
    return edited


def ensemble_predict(fold_models: list[nn.Module], graphs: list[Data],
                     device: torch.device) -> np.ndarray:
    """Probability of psi `[n_graphs]`, averaged over the fold models."""
    return np.mean([training.predict(model, graphs, device) for model in fold_models], axis=0)


def edge_effects(fold_models: list[nn.Module], graph: Data, device: torch.device) -> pd.DataFrame:
    """
    Change of the predicted probability of psi after each single-edge edit of `graph`.

    ### Outputs:
    - one row per edge and edit kind: `edge` (position in `edge_index`), `source`, `target`,
      `kind` (see `EDITS`), `change` (after minus before)
    """
    edits = [(edge, kind) for edge in range(graph.edge_index.size(1)) for kind in EDITS]
    before = ensemble_predict(fold_models, [graph], device)[0]
    after = ensemble_predict(fold_models, [edit_edge(graph, e, k) for e, k in edits], device)
    source, target = graph.edge_index.numpy()
    edge = np.array([e for e, _ in edits], dtype=int)
    return pd.DataFrame({"edge": edge, "source": source[edge], "target": target[edge],
                         "kind": [k for _, k in edits], "change": after - before})


@contextmanager
def without_part(model: nn.Module, part: str) -> Iterator[nn.Module]:
    """Inside the block, the `part` ("and", "or" or "sum") of every update step is off."""
    weight = model.conv.parts[PARTS.index(part)].weight
    saved = weight.detach().clone()
    with torch.no_grad():
        weight.zero_()
    try:
        yield model
    finally:
        with torch.no_grad():
            weight.copy_(saved)


def mask_features(graphs: list[Data], columns: list[int]) -> list[Data]:
    """Copies of `graphs` with node-feature columns `columns` of `x` set to 0."""
    masked = []
    for graph in graphs:
        copy = graph.clone()
        copy.x[:, columns] = 0
        masked.append(copy)
    return masked
