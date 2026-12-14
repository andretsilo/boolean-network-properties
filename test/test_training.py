"""Tests for training: single-model fit, cross-validation runs and device choice."""
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from bnp import data, models, training

TRAIN_CONFIG = {"batch_size": 16, "lr": 0.01, "weight_decay": 0.0, "max_epochs": 15,
                "patience": 15, "val_fraction": 0.25}
CPU = torch.device("cpu")


@pytest.fixture(name="graphs")
def fixture_graphs(data_dir: Path) -> tuple[list, list]:
    """Loaded synthetic train and test graphs."""
    return data.load_dataset(data_dir)


def test_fit_one(graphs: tuple) -> None:
    """Loss goes down on a learnable task and the best epoch's weights are kept."""
    train, _ = graphs
    training.seed_everything(0)
    model = models.BaselineEdgeGNN(hidden_dim=16, use_node_id=True)
    history = training.fit_one(model, train[:45], train[45:], TRAIN_CONFIG, CPU, seed=0)
    assert history.train_loss.iloc[-1] < history.train_loss.iloc[0]
    labels = [g.y.item() for g in train[45:]]
    final_auc = roc_auc_score(labels, training.predict(model, train[45:], CPU))
    assert np.isclose(final_auc, history.val_auroc.max())


def test_seed_everything_repeats(graphs: tuple) -> None:
    """Same seed, same model and same training result on CPU."""
    train, _ = graphs
    predictions = []
    for _ in range(2):
        training.seed_everything(3)
        model = models.BaselineEdgeGNN(hidden_dim=8)
        training.fit_one(model, train[:40], train[40:], {**TRAIN_CONFIG, "max_epochs": 2}, CPU, 3)
        predictions.append(training.predict(model, train, CPU))
    assert np.allclose(predictions[0], predictions[1])


def test_resolve_device() -> None:
    """CPU is used when asked, or when the GPU is asked for but missing."""
    assert training.resolve_device("cpu").type == "cpu"
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert training.resolve_device("cuda").type == expected


def make_config(use_holdout: bool) -> dict:
    """Small CPU run config."""
    return {"name": "test_run", "seed": 0, "device": "cpu", "use_holdout": use_holdout,
            "model": {"name": "baseline_edge_gnn", "hidden_dim": 8, "use_node_id": True},
            "train": {**TRAIN_CONFIG, "max_epochs": 3}}


@pytest.mark.parametrize("use_holdout", [True, False])
def test_run_cv(graphs: tuple, monkeypatch: pytest.MonkeyPatch, use_holdout: bool) -> None:
    """Each scored graph gets one out-of-fold prediction from a model that never saw it."""
    train, test = graphs
    splits, _ = data.make_splits(train, test, n_folds=2, holdout_fraction=0.2, seed=0,
                                 n_shift_edges=5, family_distance=5)
    seen = []  # graphs each fold model trained or early-stopped on
    original_fit = training.fit_one

    def recording_fit(model, fit, val, *args):
        seen.append({id(g) for g in fit + val})
        return original_fit(model, fit, val, *args)

    monkeypatch.setattr(training, "fit_one", recording_fit)
    results = training.run_cv(train, test, splits, make_config(use_holdout), CPU)

    both = (splits.holdout | splits.shift_holdout).to_numpy()
    holdout = both if use_holdout else np.zeros(len(train), bool)
    oof = results["oof"]
    assert sorted(oof.id) == list(np.flatnonzero(~holdout))
    for fold, ids in oof.groupby("fold").id:
        assert not seen[fold] & {id(train[i]) for i in ids}
    assert all(not s & {id(train[i]) for i in np.flatnonzero(holdout)} for s in seen)
    assert len(results["test"]) == len(test) and results["test"].prediction.between(0, 1).all()
    stored = results["holdout"]
    assert sorted(stored.id) == list(np.flatnonzero(holdout))
    assert list(stored.columns) == ["id", "holdout", "shift_holdout", "prediction"]
    assert np.array_equal(stored.shift_holdout, splits.shift_holdout[stored.id])
    metrics = results["metrics"]
    assert len(metrics["fold_auroc"]) == 2 and 0 <= metrics["oof_auroc"] <= 1
    assert (metrics["holdout_auroc"] is None) != use_holdout
    assert (metrics["shift_auroc"] is None) != use_holdout
    states = results["models"]  # fold models, saved for explanations
    assert len(states) == 2 and all(isinstance(state, dict) for state in states)
    model = models.build_model(make_config(use_holdout)["model"])
    model.load_state_dict(states[0])
    assert next(iter(states[0].values())).device.type == "cpu"
    assert metrics["validation"] == "random"


def test_run_cv_family(graphs: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """Family mode scores every graph with a model that never saw any graph of its family."""
    train, test = graphs
    splits, _ = data.make_splits(train, test, n_folds=2, holdout_fraction=0.2, seed=0,
                                 n_shift_edges=5, family_distance=5)
    splits["family"] = np.arange(len(train)) // 4  # coarser families than the synthetic ones
    splits["family_fold"] = splits.family % 3
    seen = []
    original_fit = training.fit_one

    def recording_fit(model, fit, val, *args):
        seen.append({id(g) for g in fit + val})
        return original_fit(model, fit, val, *args)

    monkeypatch.setattr(training, "fit_one", recording_fit)
    config = {**make_config(use_holdout=True), "validation": "family"}
    results = training.run_cv(train, test, splits, config, CPU)

    assert sorted(results["oof"].id) == list(range(len(train)))  # holdouts ignored
    for fold, ids in results["oof"].groupby("fold").id:
        families = splits.family[ids].unique()
        family_graphs = {id(train[i]) for i in np.flatnonzero(splits.family.isin(families))}
        assert not seen[fold] & family_graphs
    metrics = results["metrics"]
    assert metrics["validation"] == "family" and len(metrics["fold_auroc"]) == 3
    assert metrics["holdout_auroc"] is None and metrics["shift_auroc"] is None


def test_start_from_keeps_fresh_readout() -> None:
    """Pretrained weights are copied into every part except the classifier head."""
    torch.manual_seed(0)
    pretrained = models.BooleanGNN(hidden_dim=8, mask_slot=True)
    torch.manual_seed(1)
    model = models.BooleanGNN(hidden_dim=8, mask_slot=True)
    fresh_readout = model.readout[0].weight.clone()
    training.start_from(model, pretrained.state_dict())
    assert torch.equal(model.conv.relation.weight, pretrained.conv.relation.weight)
    assert torch.equal(model.node_emb.weight, pretrained.node_emb.weight)
    assert torch.equal(model.readout[0].weight, fresh_readout)
