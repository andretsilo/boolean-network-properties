"""
GNN models for graph-level prediction of property psi.

Every model takes a PyG batch (`edge_index`, `edge_attr` `[n_edges, 3]`, `node_id`, `batch`) and
returns one logit per graph (`[n_graphs]`); probabilities are `sigmoid(logit)`. A model is added by
writing its class and registering it in `MODELS`, then naming it in a config.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import scatter

EDGE_DIM = 3  # sign, necessary, sufficient
N_NODES = 53


# PyG subclasses override forward/message with their own signatures by design
class EdgeMessagePassing(MessagePassing):  # pylint: disable=abstract-method
    """One round: each node averages messages (source state + edge embedding) from its inputs."""
    # pylint: disable=arguments-differ

    def __init__(self, hidden_dim: int) -> None:
        super().__init__(aggr="mean", flow="source_to_target")
        self.message_mlp = nn.Linear(2 * hidden_dim, hidden_dim)
        self.update_mlp = nn.Linear(2 * hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_emb: torch.Tensor) -> torch.Tensor:
        """New node states `[n_nodes, hidden_dim]` from old states and incoming messages."""
        aggregated = self.propagate(edge_index, x=x, edge_emb=edge_emb)
        return F.relu(self.update_mlp(torch.cat([x, aggregated], dim=-1)))

    def message(self, x_j: torch.Tensor, edge_emb: torch.Tensor) -> torch.Tensor:
        """Message along one edge from the source state `x_j` and the edge embedding."""
        return F.relu(self.message_mlp(torch.cat([x_j, edge_emb], dim=-1)))


class BaselineEdgeGNN(nn.Module):
    """
    Course baseline (`student_baseline_code.py`), returning logits.

    Nodes have no features, so each node starts as the mean embedding of its incoming edges.
    Then `num_layers` rounds of edge-aware message passing, graph pooling and a linear readout.
    With `use_node_id`, a learned vector per node identity (0 to 52) is added to the start state.

    ### Inputs:
    - `hidden_dim`: size of node and edge embeddings
    - `num_layers`: message-passing rounds (the course baseline uses 1)
    - `dropout`: dropout on node states after each round
    - `pooling`: graph pooling, any `scatter` reduce ("mean", "sum", "max")
    - `use_node_id`: add learned node identity embeddings
    """

    def __init__(self, hidden_dim: int = 32, num_layers: int = 1, dropout: float = 0.1,
                 pooling: str = "mean", use_node_id: bool = False) -> None:
        super().__init__()
        self.edge_encoder = nn.Sequential(nn.Linear(EDGE_DIM, hidden_dim), nn.ReLU())
        self.node_emb = nn.Embedding(N_NODES, hidden_dim) if use_node_id else None
        self.convs = nn.ModuleList(EdgeMessagePassing(hidden_dim) for _ in range(num_layers))
        self.readout = nn.Linear(hidden_dim, 1)
        self.dropout = dropout
        self.pooling = pooling

    def forward(self, batch: Batch) -> torch.Tensor:
        """One logit per graph, shape `[n_graphs]`."""
        edge_emb = self.edge_encoder(batch.edge_attr)
        x = scatter(edge_emb, batch.edge_index[1], dim=0, dim_size=batch.num_nodes, reduce="mean")
        if self.node_emb is not None:
            x = x + self.node_emb(batch.node_id)
        for conv in self.convs:
            x = F.dropout(conv(x, batch.edge_index, edge_emb), p=self.dropout,
                          training=self.training)
        graph_x = scatter(x, batch.batch, dim=0, dim_size=batch.num_graphs, reduce=self.pooling)
        return self.readout(graph_x).squeeze(-1)


MODELS = {"baseline_edge_gnn": BaselineEdgeGNN}


def build_model(config: dict) -> nn.Module:
    """
    Build a registered model from its config entry.

    ### Inputs:
    - `config`: `{"name": <registered name>, **model parameters}`

    ### Outputs:
    - the model, untrained
    """
    params = dict(config)
    name = params.pop("name")
    if name not in MODELS:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(MODELS)}")
    return MODELS[name](**params)
