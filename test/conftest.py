"""Tiny synthetic graphs shaped like the competition data (53 nodes, typed directed edges)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from bnp import fileio

N_NODES = 53
MARKER_SLOT = 1  # edge 0 -> 1; graphs with it are labelled 1, so the task is learnable


def make_graph(gen: torch.Generator, n_edges: int, marker: bool) -> Data:
    """Random graph, unique edges, raw integer edge features (sign, necessary, sufficient)."""
    slots = torch.randperm(N_NODES * N_NODES, generator=gen)
    slots = slots[slots != MARKER_SLOT][:n_edges]
    if marker:
        slots = torch.cat([torch.tensor([MARKER_SLOT]), slots[: n_edges - 1]])
    sign = torch.randint(0, 2, (n_edges,), generator=gen) * 2 - 1
    flags = torch.randint(0, 2, (n_edges, 2), generator=gen)
    edge_attr = torch.cat([sign[:, None], flags], dim=1)
    return Data(edge_index=torch.stack([slots // N_NODES, slots % N_NODES]),
                edge_attr=edge_attr, num_nodes=N_NODES)


def make_dataset(n_train: int, n_test: int, seed: int = 0) -> tuple[list, list[int], list]:
    """Train graphs, their labels and test graphs. Graph 0 has no edges, graph 2 copies graph 1."""
    gen = torch.Generator().manual_seed(seed)
    labels = [i % 2 for i in range(n_train)]
    train = [make_graph(gen, 12, bool(label)) for label in labels]
    train[0] = Data(edge_index=torch.zeros(2, 0, dtype=torch.long),
                    edge_attr=torch.zeros(0, 3, dtype=torch.long), num_nodes=N_NODES)
    train[2], labels[2] = train[1].clone(), labels[1]
    test = [make_graph(gen, 12, i % 2 == 1) for i in range(n_test)]
    return train, labels, test


@pytest.fixture(name="dataset")
def fixture_dataset() -> tuple[list, list[int], list]:
    """60 train graphs (balanced labels) and 20 test graphs."""
    return make_dataset(60, 20)


@pytest.fixture
def data_dir(tmp_path: Path, dataset: tuple) -> Path:
    """The synthetic dataset written with the competition file names."""
    train, labels, test = dataset
    fileio.write(train, tmp_path / "train_graphs.pt")
    fileio.write(test, tmp_path / "test_graphs.pt")
    fileio.write(pd.DataFrame({"id": range(len(labels)), "Label": np.array(labels, float)}),
                 tmp_path / "train_labels.csv")
    fileio.write(pd.DataFrame({"id": range(len(test)), "Label": 0}),
                 tmp_path / "sample_submission.csv")
    return tmp_path
