"""Tests for data: loading, duplicate groups, folds, test-likeness and holdout."""
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from bnp import data


def test_load_dataset(data_dir: Path, dataset: tuple) -> None:
    """Labels follow file order, edge features become floats, node identity survives batching."""
    train, test = data.load_dataset(data_dir)
    raw_train, labels, raw_test = dataset
    assert [g.y.item() for g in train] == labels
    assert train[5].edge_attr.dtype == torch.float32
    assert torch.equal(train[5].edge_attr, raw_train[5].edge_attr.float())
    assert torch.equal(test[3].edge_index, raw_test[3].edge_index)  # test order = Kaggle id
    batch = Batch.from_data_list(train[:3])
    assert torch.equal(batch.node_id, torch.arange(data.N_NODES).repeat(3))
    assert batch.y.shape == (3,)


def test_duplicate_groups(data_dir: Path) -> None:
    """Identical graphs share a group; flipping one sign makes a new group."""
    train, _ = data.load_dataset(data_dir)
    flipped = train[1].clone()
    flipped.edge_attr = flipped.edge_attr.clone()
    flipped.edge_attr[0, 0] *= -1
    groups = data.duplicate_groups(train + [flipped])
    assert groups[1] == groups[2]
    assert groups[-1] != groups[1]
    assert len(np.unique(groups)) == len(train)  # the synthetic set has exactly one duplicate pair


def test_assign_folds(dataset: tuple) -> None:
    """Groups never straddle folds, classes stay balanced, and the seed fixes the result."""
    labels = np.array(dataset[1])
    groups = np.arange(len(labels)) // 3  # groups of three graphs
    folds = data.assign_folds(labels, groups, n_folds=4, seed=0)
    assert all(len(np.unique(folds[groups == g])) == 1 for g in np.unique(groups))
    assert sorted(np.unique(folds)) == [0, 1, 2, 3]
    assert all(abs(labels[folds == k].mean() - 0.5) < 0.2 for k in range(4))
    assert np.array_equal(folds, data.assign_folds(labels, groups, n_folds=4, seed=0))


def test_test_likeness(data_dir: Path) -> None:
    """Every train and test graph gets one score in [0, 1]."""
    train, test = data.load_dataset(data_dir)
    train_scores, test_scores = data.test_likeness(train, test, seed=0)
    assert train_scores.shape == (len(train),) and test_scores.shape == (len(test),)
    assert np.all((train_scores >= 0) & (train_scores <= 1))
    assert np.all((test_scores >= 0) & (test_scores <= 1))


def test_select_holdout() -> None:
    """The most test-like groups are taken whole until the fraction is reached."""
    scores = np.array([0.9, 0.9, 0.1, 0.8, 0.2, 0.3, 0.1, 0.2, 0.1, 0.4])
    groups = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8])
    holdout = data.select_holdout(scores, groups, fraction=0.3)
    assert holdout.tolist() == [True, True, False, True] + [False] * 6


def test_make_splits(data_dir: Path) -> None:
    """Holdout graphs get fold -1, the rest are folded; groups stay whole everywhere."""
    train, test = data.load_dataset(data_dir)
    splits, test_scores = data.make_splits(train, test, n_folds=3, holdout_fraction=0.2, seed=0)
    assert list(splits.columns) == ["id", "label", "group", "fold", "test_likeness", "holdout"]
    assert len(test_scores) == len(test)
    assert (splits.fold[splits.holdout] == -1).all()
    assert sorted(splits.fold[~splits.holdout].unique()) == [0, 1, 2]
    assert 0.2 <= splits.holdout.mean() < 0.3
    assert (splits.groupby("group").fold.nunique() == 1).all()
