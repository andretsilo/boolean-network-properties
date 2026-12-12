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

from bnp.data import edge_types

EDGE_DIM = 3  # sign, necessary, sufficient
N_NODES = 53
N_EDGE_TYPES = 8  # sign x necessary x sufficient, see `data.edge_types`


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


class TypedConv(nn.Module):
    """
    One relational round: `x_v' = W_root x_v + sum over inputs u of W_type(u->v) x_u`.

    Same update as PyG `RGCNConv(aggr="add")`, computed with one matrix product for all relations
    (every node transformed by every relation, then each edge picks its row), which is about 10x
    faster on GPU for few relations and small graphs.
    """

    def __init__(self, hidden_dim: int, n_relations: int) -> None:
        super().__init__()
        self.relation = nn.Linear(hidden_dim, n_relations * hidden_dim, bias=False)
        self.root = nn.Linear(hidden_dim, hidden_dim)
        self.n_relations = n_relations

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                types: torch.Tensor) -> torch.Tensor:
        """New node states `[n_nodes, hidden_dim]`; `types` `[n_edges]` picks each edge's weight."""
        per_relation = self.relation(x).view(x.size(0), self.n_relations, -1)
        messages = per_relation[edge_index[0], types]
        summed = scatter(messages, edge_index[1], dim=0, dim_size=x.size(0), reduce="sum")
        return self.root(x) + summed


class RelationalGNN(nn.Module):
    """
    GNN built around edge semantics: one message transform per edge type, summed inputs.

    Each of the 8 edge types (sign x necessary x sufficient) has its own weight matrix, so an
    inhibiting necessary input sends a different message than an activating sufficient one, and
    messages are summed so the number of inputs of each type matters (like AND / OR logic). With
    `reverse`, messages also flow against edge direction with 8 more transforms, so a node learns
    about the nodes it regulates. Layers are residual with LayerNorm; node states start from
    learned node identities. Readout: mean and sum of node states, then a small MLP.

    ### Inputs:
    - `hidden_dim`: size of node states
    - `num_layers`: message-passing rounds (information travels this many steps)
    - `dropout`: dropout on layer updates and in the readout
    - `reverse`: also pass messages from targets to sources
    - `use_node_id`: start from a learned vector per node identity (else one shared vector)
    """

    def __init__(self, hidden_dim: int = 64, num_layers: int = 3, dropout: float = 0.1,
                 reverse: bool = True, use_node_id: bool = True) -> None:
        super().__init__()
        n_relations = 2 * N_EDGE_TYPES if reverse else N_EDGE_TYPES
        self.node_emb = nn.Embedding(N_NODES if use_node_id else 1, hidden_dim)
        self.convs = nn.ModuleList(TypedConv(hidden_dim, n_relations) for _ in range(num_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(num_layers))
        self.readout = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        self.dropout, self.reverse, self.use_node_id = dropout, reverse, use_node_id

    def node_states(self, batch: Batch) -> torch.Tensor:
        """Final node states `[n_nodes, hidden_dim]` (also useful for explanations)."""
        ids = batch.node_id if self.use_node_id else torch.zeros_like(batch.node_id)
        x = self.node_emb(ids)
        edge_index, types = batch.edge_index, edge_types(batch.edge_attr)
        if self.reverse:
            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
            types = torch.cat([types, types + N_EDGE_TYPES])
        for conv, norm in zip(self.convs, self.norms):
            update = F.relu(norm(conv(x, edge_index, types)))
            x = x + F.dropout(update, p=self.dropout, training=self.training)
        return x

    def forward(self, batch: Batch) -> torch.Tensor:
        """One logit per graph, shape `[n_graphs]`."""
        x = self.node_states(batch)
        pooled = [scatter(x, batch.batch, dim=0, dim_size=batch.num_graphs, reduce=reduce)
                  for reduce in ("mean", "sum")]
        return self.readout(torch.cat(pooled, dim=-1)).squeeze(-1)


MODELS = {"baseline_edge_gnn": BaselineEdgeGNN, "relational_gnn": RelationalGNN}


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
