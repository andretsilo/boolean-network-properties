"""Tests for pretraining: masked edge-type loss and the pretraining loop."""
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from bnp import data, models, pretraining

CONFIG = {"batch_size": 16, "lr": 0.01, "weight_decay": 0.0, "epochs": 8, "mask_rate": 0.3,
          "val_fraction": 0.2}
CPU = torch.device("cpu")


@pytest.fixture(name="graphs")
def fixture_graphs(data_dir: Path) -> list:
    """Loaded synthetic train (labelled) and test (unlabelled) graphs, mixed."""
    train, test = data.load_dataset(data_dir)
    return train + test


def test_masked_edge_loss(graphs: list) -> None:
    """Finite loss over hidden edges, accuracy in [0, 1], gradients reach model and head."""
    torch.manual_seed(0)
    model = models.BooleanGNN(hidden_dim=8, steps=2, mask_slot=True)
    head = pretraining.EdgeTypeHead(hidden_dim=8)
    batch = Batch.from_data_list(graphs[61:69])  # test graphs only: no labels needed
    loss, accuracy = pretraining.masked_edge_loss(model, head, batch, mask_rate=0.3)
    assert loss.ndim == 0 and torch.isfinite(loss) and 0 <= accuracy <= 1
    loss.backward()
    assert model.conv.relation.weight.grad is not None and head.mlp[0].weight.grad is not None
    assert getattr(batch, "edge_mask", None) is None  # the batch is left as it was


def test_pretrain_lowers_loss(graphs: list) -> None:
    """The pretraining loss goes down and the history has one row per epoch."""
    torch.manual_seed(0)
    model = models.BooleanGNN(hidden_dim=8, steps=2, mask_slot=True)
    history = pretraining.pretrain(model, graphs, CONFIG, CPU, seed=0)
    assert list(history.columns) == ["epoch", "train_loss", "val_accuracy"]
    assert len(history) == CONFIG["epochs"]
    assert history.train_loss.iloc[-1] < history.train_loss.iloc[0]
