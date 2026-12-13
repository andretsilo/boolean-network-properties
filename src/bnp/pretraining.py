"""
Self-supervised pretraining: predict hidden edge types from the rest of the network.

No labels are used, so test graphs can be learned from too: the model sees the wiring of every
network family, including families that only occur in the test set, before it is trained on psi.
An edge's type (sign x necessary x sufficient, see `data.edge_types`) is tied to the Boolean rule
of its target, so predicting it needs the network's logic.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

from bnp.data import edge_types
from bnp.models import N_EDGE_TYPES


class EdgeTypeHead(nn.Module):
    """Edge type logits `[n_edges, 8]` from the states of an edge's source and target."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, N_EDGE_TYPES))

    def forward(self, states: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Logits for the edges in `edge_index` `[2, n_edges]`."""
        return self.mlp(torch.cat([states[edge_index[0]], states[edge_index[1]]], dim=-1))


def masked_edge_loss(model: nn.Module, head: EdgeTypeHead, batch: Batch,
                     mask_rate: float) -> tuple[torch.Tensor, float]:
    """
    Hide a random share of edges, predict their types and score the prediction.

    ### Inputs:
    - `model`: model with `node_states(batch)` that reads `batch.edge_mask` (e.g. `BooleanGNN`
      with `mask_slot`)
    - `head`: edge type classifier
    - `batch`: graphs (labels not needed); left unchanged
    - `mask_rate`: share of edges to hide

    ### Outputs:
    - `loss`: cross-entropy over hidden edges (scalar tensor)
    - `accuracy`: share of hidden edges whose type is predicted correctly
    """
    hidden = torch.rand(batch.edge_index.size(1), device=batch.edge_index.device) < mask_rate
    batch.edge_mask = hidden
    states = model.node_states(batch)
    del batch.edge_mask
    logits = head(states, batch.edge_index[:, hidden])
    target = edge_types(batch.edge_attr)[hidden]
    accuracy = (logits.argmax(-1) == target).float().mean().item() if hidden.any() else 0.0
    return F.cross_entropy(logits, target), accuracy


def pretrain(model: nn.Module, graphs: list[Data], config: dict, device: torch.device,
             seed: int) -> pd.DataFrame:
    """
    Pretrain `model` in place on masked edge types for a fixed number of epochs.

    A share `val_fraction` of graphs is kept out to report accuracy; the last epoch's weights are
    kept.

    ### Inputs:
    - `model`: model as in `masked_edge_loss` (moved to `device` in place)
    - `graphs`: graphs to learn from, labels ignored
    - `config`: `batch_size`, `lr`, `weight_decay`, `epochs`, `mask_rate`, `val_fraction`
    - `device`: training device
    - `seed`: seed of the graph split and batch shuffling

    ### Outputs:
    - `history`: one row per epoch: `epoch`, `train_loss`, `val_accuracy`
    """
    # labelled and unlabelled graphs batch together only without `y`
    graphs = [Data(edge_index=g.edge_index, edge_attr=g.edge_attr, node_id=g.node_id,
                   num_nodes=g.num_nodes) for g in graphs]
    order = np.random.default_rng(seed).permutation(len(graphs))
    n_val = round(config["val_fraction"] * len(graphs))
    val, train = [graphs[i] for i in order[:n_val]], [graphs[i] for i in order[n_val:]]
    head = EdgeTypeHead(model.node_emb.embedding_dim).to(device)
    model.to(device)
    optimizer = torch.optim.AdamW([*model.parameters(), *head.parameters()], lr=config["lr"],
                                  weight_decay=config["weight_decay"])
    loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    history = []
    for epoch in range(config["epochs"]):
        total_loss = 0.0
        model.train()
        for batch in loader:
            optimizer.zero_grad()
            loss, _ = masked_edge_loss(model, head, batch.to(device), config["mask_rate"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item() * batch.num_graphs
        model.eval()
        with torch.no_grad():
            accuracy = [masked_edge_loss(model, head, batch.to(device), config["mask_rate"])[1]
                        for batch in DataLoader(val, batch_size=256)]
        history.append({"epoch": epoch, "train_loss": total_loss / len(train),
                        "val_accuracy": float(np.mean(accuracy))})
        print(f"epoch {epoch}: loss {history[-1]['train_loss']:.4f}, "
              f"hidden-edge accuracy {history[-1]['val_accuracy']:.4f}")
    return pd.DataFrame(history)
