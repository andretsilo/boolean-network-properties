"""Tests for baselines: the linear probe of graph representations."""
import numpy as np
import pandas as pd

from bnp import baselines


def make_splits(n: int = 200) -> pd.DataFrame:
    """Balanced labels, 5 folds, 10% test-like and 10% edge-shift holdout."""
    rng = np.random.default_rng(0)
    holdout = np.zeros(n, bool)
    holdout[:20] = True
    shift = np.zeros(n, bool)
    shift[20:40] = True
    fold = np.where(holdout | shift, -1, np.arange(n) % 5)
    return pd.DataFrame({"id": np.arange(n), "label": rng.permutation(np.arange(n) % 2),
                         "fold": fold, "holdout": holdout, "shift_holdout": shift})


def test_linear_probe_scores() -> None:
    """A representation carrying the label scores high on all three parts."""
    splits = make_splits()
    rng = np.random.default_rng(1)
    features = np.column_stack([splits.label + rng.normal(0, 0.1, len(splits)),
                                rng.normal(size=(len(splits), 5))])
    scores = baselines.linear_probe(features, splits)
    assert list(scores) == ["cv", "test_like", "edge_shift"]
    assert all(0.9 < value <= 1 for value in scores.values())


def test_linear_probe_ignores_holdouts_and_constant_columns() -> None:
    """Columns that only vary in the holdouts cannot be learned from, so they carry no signal."""
    splits = make_splits()
    rng = np.random.default_rng(2)
    leak = np.where(splits.fold < 0, splits.label, 0.0)  # label leaked only in holdout rows
    features = np.column_stack([leak, rng.normal(size=(len(splits), 3))])
    scores = baselines.linear_probe(features, splits)
    assert scores["test_like"] < 0.9 and scores["edge_shift"] < 0.9


def test_rule_model_cv() -> None:
    """Every train graph is scored by a model that never saw its fold; test uses all graphs."""
    rng = np.random.default_rng(3)
    labels = np.arange(200) % 2
    folds = np.arange(200) % 4
    train_x = np.column_stack([labels + rng.normal(0, 0.1, 200), rng.normal(size=(200, 3))])
    test_x = np.column_stack([[0.0, 1.0], np.zeros((2, 3))])
    results = baselines.rule_model_cv(train_x, test_x, labels, folds)
    assert results["metrics"]["oof_auroc"] > 0.9 and len(results["metrics"]["fold_auroc"]) == 4
    assert results["oof"].fold.tolist() == folds.tolist()
    assert results["test"].id.tolist() == [0, 1]
    assert results["test"].prediction[1] > results["test"].prediction[0]
