"""
Load the competition graphs and build the validation splits.

Validation is shaped by the EDA (`notebooks/01_eda.ipynb`): many train graphs are exact duplicates
(they must share a fold), and part of the test set looks unlike the train set (so we keep a
"test-like" holdout of the most test-like train graphs).

Graph conventions: 53 nodes, `edge_index` `[2, n_edges]` with row 0 = source and row 1 = target,
`edge_attr` `[n_edges, 3]` = (sign, necessary, sufficient).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from torch_geometric.data import Data

from bnp import fileio

N_NODES = 53


def load_dataset(data_dir: str | Path) -> tuple[list[Data], list[Data]]:
    """
    Load train graphs (with labels) and test graphs, in file order.

    ### Inputs:
    - `data_dir`: folder with `train_graphs.pt`, `train_labels.csv` and `test_graphs.pt`

    ### Outputs:
    - `train`: graphs with `y` (float, shape `[1]`), float `edge_attr` and `node_id` (`[53]`)
    - `test`: same without `y`; position `i` is Kaggle `id = i`

    ### Notes:
    `node_id` is a per-graph attribute, so PyG batching concatenates it and every node keeps its
    identity (0 to 52) inside a batch.
    """
    data_dir = Path(data_dir)
    train = fileio.read(data_dir / "train_graphs.pt")
    test = fileio.read(data_dir / "test_graphs.pt")
    labels = fileio.read(data_dir / "train_labels.csv")["Label"].to_numpy(np.float32)
    for graph, label in zip(train, labels):
        graph.y = torch.tensor([label])
    for graph in train + test:
        graph.edge_attr = graph.edge_attr.float()
        graph.node_id = torch.arange(graph.num_nodes)
    return train, test


def duplicate_groups(graphs: list[Data]) -> np.ndarray:
    """
    Give each graph a group id; graphs share a group when they have the same typed edges.

    ### Inputs:
    - `graphs`: graphs to compare

    ### Outputs:
    - `groups`: int array `[n_graphs]`, numbered in order of first appearance
    """
    keys = []
    for graph in graphs:
        # rows (source, target, sign, necessary, sufficient), sorted so edge order does not matter
        edges = np.column_stack([graph.edge_index.T.numpy(), graph.edge_attr.numpy()])
        edges = edges.astype(np.int64)
        keys.append(edges[np.lexsort(edges.T[::-1])].tobytes())
    return pd.factorize(pd.Series(keys))[0]


def assign_folds(labels: np.ndarray, groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """
    Split graphs into stratified folds where each duplicate group stays in one fold.

    ### Inputs:
    - `labels`: `[n_graphs]` 0/1 labels, used to balance classes across folds
    - `groups`: `[n_graphs]` group ids (see `duplicate_groups`)
    - `n_folds`: number of folds
    - `seed`: shuffling seed

    ### Outputs:
    - `folds`: int array `[n_graphs]` with values in `0 .. n_folds - 1`
    """
    folds = np.empty(len(labels), dtype=int)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, fold_idx) in enumerate(splitter.split(np.zeros(len(labels)), labels, groups)):
        folds[fold_idx] = fold
    return folds


def edge_presence(graphs: list[Data]) -> np.ndarray:
    """
    Edge presence matrix: entry `[g, s * 53 + t]` is 1 when graph `g` has edge `s -> t`.

    ### Inputs:
    - `graphs`: graphs over the same 53 nodes

    ### Outputs:
    - `presence`: uint8 array `[n_graphs, 53 * 53]`
    """
    presence = np.zeros((len(graphs), N_NODES * N_NODES), dtype=np.uint8)
    for row, graph in enumerate(graphs):
        source, target = graph.edge_index.numpy()
        presence[row, source * N_NODES + target] = 1
    return presence


def test_likeness(train: list[Data], test: list[Data], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Score how much each graph looks like a test graph (adversarial validation).

    A logistic regression learns to tell train from test graphs by their edges; each graph's
    score is its out-of-fold probability of being a test graph. This is a validation tool only,
    never part of a submitted model.

    ### Inputs:
    - `train`, `test`: train and test graphs
    - `seed`: seed of the 5-fold split

    ### Outputs:
    - `train_scores`: `[n_train]` scores in [0, 1]
    - `test_scores`: `[n_test]` scores in [0, 1]
    """
    presence = edge_presence(train + test).astype(np.float32)
    is_test = np.r_[np.zeros(len(train)), np.ones(len(test))]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = cross_val_predict(LogisticRegression(C=0.1, max_iter=2000), presence, is_test,
                               cv=folds, method="predict_proba")[:, 1]
    return scores[: len(train)], scores[len(train):]


def select_holdout(scores: np.ndarray, groups: np.ndarray, fraction: float) -> np.ndarray:
    """
    Mark the most test-like graphs as holdout, taking whole duplicate groups.

    Groups are ranked by mean score and taken from the top until at least `fraction` of the
    graphs are selected.

    ### Inputs:
    - `scores`: `[n_graphs]` test-likeness scores
    - `groups`: `[n_graphs]` group ids
    - `fraction`: share of graphs to hold out, e.g. 0.1

    ### Outputs:
    - `holdout`: bool array `[n_graphs]`
    """
    group_score = pd.Series(scores).groupby(groups).mean().sort_values(ascending=False,
                                                                       kind="stable")
    group_size = pd.Series(groups).value_counts()[group_score.index]
    # a group is taken if the graphs taken before it are still below the target
    taken_before = group_size.cumsum() - group_size
    chosen = group_size.index[taken_before < fraction * len(groups)]
    return np.isin(groups, chosen)


def make_splits(train: list[Data], test: list[Data], n_folds: int, holdout_fraction: float,
                seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build all validation splits once: duplicate groups, test-like holdout and grouped folds.

    ### Inputs:
    - `train`: train graphs with labels (from `load_dataset`)
    - `test`: test graphs
    - `n_folds`: number of cross-validation folds over the non-holdout graphs
    - `holdout_fraction`: share of train graphs held out as test-like, e.g. 0.1
    - `seed`: seed for test-likeness and folds

    ### Outputs:
    - `splits`: one row per train graph (schema below)
    - `test_scores`: one row per test graph: `id`, `test_likeness`

    ### Schemas:
    #### splits
    - `id`: train graph position
    - `label`: 0/1
    - `group`: duplicate group id
    - `fold`: 0 .. n_folds - 1, or -1 for holdout graphs
    - `test_likeness`: adversarial score in [0, 1]
    - `holdout`: True for the test-like holdout
    """
    labels = np.array([graph.y.item() for graph in train]).astype(int)
    groups = duplicate_groups(train)
    train_scores, test_scores = test_likeness(train, test, seed)
    holdout = select_holdout(train_scores, groups, holdout_fraction)
    folds = np.full(len(train), -1)
    folds[~holdout] = assign_folds(labels[~holdout], groups[~holdout], n_folds, seed)
    splits = pd.DataFrame({"id": np.arange(len(train)), "label": labels, "group": groups,
                           "fold": folds, "test_likeness": train_scores, "holdout": holdout})
    return splits, pd.DataFrame({"id": np.arange(len(test)), "test_likeness": test_scores})
