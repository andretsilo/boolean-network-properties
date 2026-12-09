"""Tests for fileio: round-trips for every supported file type."""
from pathlib import Path

import pandas as pd
import pytest
import torch

from bnp import fileio


@pytest.mark.parametrize("name, obj", [
    ("table.csv", pd.DataFrame({"id": [0, 1], "Label": [0.25, 0.75]})),
    ("config.yaml", {"name": "run", "model": {"hidden_dim": 32}}),
    ("metrics.json", {"auroc": 0.9, "folds": [0.8, 1.0]}),
])
def test_round_trip(tmp_path: Path, name: str, obj: object) -> None:
    """What is written is read back unchanged, and missing folders are created."""
    path = fileio.write(obj, tmp_path / "new" / "folder" / name)
    back = fileio.read(path)
    if isinstance(obj, pd.DataFrame):
        pd.testing.assert_frame_equal(back, obj)
    else:
        assert back == obj


def test_round_trip_graphs(tmp_path: Path, dataset: tuple) -> None:
    """Lists of PyG graphs survive a .pt round-trip."""
    graphs = dataset[0][:3]
    back = fileio.read(fileio.write(graphs, tmp_path / "graphs.pt"))
    assert all(torch.equal(a.edge_attr, b.edge_attr) for a, b in zip(graphs, back))
