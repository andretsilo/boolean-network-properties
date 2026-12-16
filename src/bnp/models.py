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


def reduce_layout(target: torch.Tensor, n_nodes: int) -> tuple:
    """
    Where each edge goes in a padded `[n_nodes, max inputs]` table, computed once per batch.

    ### Outputs:
    - `order`: edges sorted by target node, `rows` / `slots`: their table cell, `n_slots`: width,
      `has_input`: bool `[n_nodes]`
    """
    order = torch.argsort(target, stable=True)
    counts = torch.bincount(target, minlength=n_nodes)
    rows = target[order]
    starts = torch.cumsum(counts, 0) - counts
    slots = torch.arange(len(target), device=target.device) - starts[rows]
    return order, rows, slots, max(int(counts.max()), 1) if len(target) else 1, counts > 0


def dense_reduce(messages: torch.Tensor, layout: tuple, n_nodes: int, reduce: str) -> torch.Tensor:
    """
    Element-wise min or max of the messages arriving at each node, 0 for nodes without any.

    Same result as `scatter(..., reduce=reduce)`, computed on a padded table (`reduce_layout`):
    nodes have at most a few inputs, and this avoids the slow scatter min / max fallback used
    without the optional `torch-scatter` package.
    """
    order, rows, slots, n_slots, has_input = layout
    fill = float("inf") if reduce == "min" else float("-inf")
    table = messages.new_full((n_nodes, n_slots, messages.size(-1)), fill)
    table[rows, slots] = messages[order]
    reduced = table.amin(1) if reduce == "min" else table.amax(1)
    return torch.where(has_input[:, None], reduced, torch.zeros_like(reduced))


class LogicConv(nn.Module):
    """
    One Boolean-style update round with one message transform per edge type.

    Messages are combined like the rules the edge features summarise: necessary inputs by
    element-wise minimum (soft AND: all must be high), sufficient inputs by maximum (soft OR: one
    high input is enough), other inputs by sum. An edge with both flags joins both. The three
    parts and the node's own state get their own linear maps and are added.
    """

    def __init__(self, hidden_dim: int, n_relations: int) -> None:
        super().__init__()
        self.relation = nn.Linear(hidden_dim, n_relations * hidden_dim, bias=False)
        self.root = nn.Linear(hidden_dim, hidden_dim)
        self.parts = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(3))
        self.n_relations = n_relations

    @staticmethod
    def layout(target: torch.Tensor, necessary: torch.Tensor, sufficient: torch.Tensor,
               n_nodes: int) -> dict:
        """Edge selections and padded layouts of the three parts; reused across update steps."""
        groups = {"and": necessary, "or": sufficient, "sum": ~(necessary | sufficient)}
        edges = {name: torch.nonzero(mask).squeeze(-1) for name, mask in groups.items()}
        return {"edges": edges, "target": {k: target[v] for k, v in edges.items()},
                "and": reduce_layout(target[edges["and"]], n_nodes),
                "or": reduce_layout(target[edges["or"]], n_nodes), "n_nodes": n_nodes}

    @staticmethod
    def aggregate(messages: torch.Tensor, layout: dict) -> tuple[torch.Tensor, ...]:
        """AND, OR and sum parts `[n_nodes, dim]`; a node without inputs of a kind gets 0."""
        edges, n_nodes = layout["edges"], layout["n_nodes"]
        return (dense_reduce(messages[edges["and"]], layout["and"], n_nodes, "min"),
                dense_reduce(messages[edges["or"]], layout["or"], n_nodes, "max"),
                scatter(messages[edges["sum"]], layout["target"]["sum"], dim=0, dim_size=n_nodes,
                        reduce="sum"))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, types: torch.Tensor,
                layout: dict) -> torch.Tensor:
        """Update `[n_nodes, hidden_dim]` from node states, typed edges and their `layout`."""
        per_relation = self.relation(x).view(x.size(0), self.n_relations, -1)
        parts = self.aggregate(per_relation[edge_index[0], types], layout)
        return self.root(x) + sum(linear(part) for linear, part in zip(self.parts, parts))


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


def input_genes(edge_index: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """Bool mask `[n_nodes]` of input genes: a self-loop and no other incoming edge."""
    source, target = edge_index
    loop = source == target
    has_loop = torch.zeros(n_nodes, dtype=torch.bool, device=edge_index.device)
    has_loop[target[loop]] = True
    regulated = torch.zeros_like(has_loop)
    regulated[target[~loop]] = True
    return has_loop & ~regulated


class BooleanGNN(nn.Module):
    """
    Recurrent GNN that updates node states like a Boolean network: one shared step, T times.

    Each step applies the same `LogicConv` (typed messages, necessary inputs AND-like, sufficient
    OR-like) and re-injects the node identity, as T synchronous updates of the network:
    `x_{t+1} = LayerNorm(x_t + dropout(relu(conv(x_t) + e)))`, starting from `x_0 = e`, the
    node identity embedding. Sharing the step across iterations and re-injecting the input help
    recurrent networks generalise to unseen structures (Bansal et al. 2022). With `reverse`,
    reversed edges add 8 more transforms and are summed (they carry no AND / OR meaning).
    Readout as `RelationalGNN`.

    With `scenarios`, the network is run once per ON/OFF setting of its input genes (see
    `input_genes`): input `j` of a graph (by node id) is ON in scenario `s` when bit
    `j % input_bits` of `s` is set, and a learned ON or OFF vector is added to its re-injected
    identity at every step, so it is held at that value. Graph summaries are then combined over
    the `2 ** input_bits` scenarios with mean and max.

    ### Inputs:
    - `hidden_dim`: size of node states
    - `steps`: number of update steps T (parameters do not depend on it)
    - `dropout`: dropout on step updates and in the readout
    - `reverse`: also pass messages from targets to sources
    - `use_node_id`: learned vector per node identity (else one shared vector)
    - `scenarios`: run once per input setting
    - `input_bits`: number of input switches set per scenario (4 inputs in every graph)
    - `mask_slot`: one extra relation for hidden edges (`batch.edge_mask`, used in pretraining):
      a hidden edge uses it and joins neither the AND nor the OR part
    - `gene_readout`: one learned weight per gene (softmax over genes); the weighted sum of gene
      states joins the graph summary (see `gene_importance`)
    - `node_features`: number of per-gene features in `batch.x` (see `features.node_features`);
      a linear map of them is added to the identity, so it is re-injected at every step
    """
    # one attribute per option keeps the forward pass readable
    # pylint: disable=too-many-instance-attributes,too-many-arguments,too-many-positional-arguments

    def __init__(self, hidden_dim: int = 64, steps: int = 6, dropout: float = 0.1,
                 reverse: bool = False, use_node_id: bool = True, scenarios: bool = False,
                 input_bits: int = 4, mask_slot: bool = False,
                 gene_readout: bool = False, node_features: int = 0) -> None:
        super().__init__()
        n_relations = (2 * N_EDGE_TYPES if reverse else N_EDGE_TYPES) + int(mask_slot)
        self.hidden_type = n_relations - 1 if mask_slot else None
        self.node_emb = nn.Embedding(N_NODES if use_node_id else 1, hidden_dim)
        self.feature_proj = nn.Linear(node_features, hidden_dim) if node_features else None
        self.conv = LogicConv(hidden_dim, n_relations)
        self.norm = nn.LayerNorm(hidden_dim)
        self.switch = nn.Embedding(2, hidden_dim) if scenarios else None  # OFF, ON
        # zero init: equal weights, so training starts from a plain mean
        self.gene_weight = nn.Embedding(N_NODES, 1, _weight=torch.zeros(N_NODES, 1)) \
            if gene_readout else None
        pools = (3 if gene_readout else 2) * (2 if scenarios else 1)
        self.readout = nn.Sequential(nn.Linear(pools * hidden_dim, hidden_dim), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        self.steps, self.dropout, self.reverse = steps, dropout, reverse
        self.n_scenarios = 2 ** input_bits if scenarios else 1
        self.input_bits = input_bits

    def scenario_identity(self, identity: torch.Tensor, batch: Batch) -> torch.Tensor:
        """Identity per scenario `[n_scenarios, n_nodes, hidden_dim]`, inputs set ON or OFF."""
        inputs = input_genes(batch.edge_index, identity.size(0))
        count = torch.cumsum(inputs.long(), dim=0)
        before = torch.cat([count.new_zeros(1), count])[batch.ptr[:-1]]
        bit = (count - 1 - before[batch.batch]) % self.input_bits  # input rank within its graph
        scenario = torch.arange(self.n_scenarios, device=identity.device)
        on = (scenario[:, None] >> bit[None, :]) & 1
        return identity + inputs[None, :, None] * self.switch(on)

    def node_states(self, batch: Batch) -> torch.Tensor:
        """Node states `[n_nodes, hidden_dim]` after `steps` updates (`[n_scenarios, ...]`)."""
        use_node_id = self.node_emb.num_embeddings == N_NODES
        ids = batch.node_id if use_node_id else torch.zeros_like(batch.node_id)
        identity = self.node_emb(ids)
        if self.feature_proj is not None:
            identity = identity + self.feature_proj(batch.x)
        edge_index, types = batch.edge_index, edge_types(batch.edge_attr)
        necessary, sufficient = batch.edge_attr[:, 1] > 0, batch.edge_attr[:, 2] > 0
        hidden = getattr(batch, "edge_mask", None)
        if hidden is not None:  # pretraining: hidden edges keep only their direction
            necessary, sufficient = necessary & ~hidden, sufficient & ~hidden
        if self.reverse:
            no_flag = torch.zeros_like(necessary)
            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
            types = torch.cat([types, types + N_EDGE_TYPES])
            hidden = None if hidden is None else hidden.repeat(2)
            necessary, sufficient = (torch.cat([necessary, no_flag]),
                                     torch.cat([sufficient, no_flag]))
        if hidden is not None:
            types = types.masked_fill(hidden, self.hidden_type)
        n_nodes = ids.size(0)
        if self.switch is not None:
            # scenarios as copies of the batch graph, node offset s * n_nodes
            identity = self.scenario_identity(identity, batch).reshape(-1, identity.size(1))
            offset = torch.arange(self.n_scenarios, device=ids.device) * n_nodes
            edge_index = (edge_index[:, None, :] + offset[None, :, None]).reshape(2, -1)
            types, necessary, sufficient = (t.repeat(self.n_scenarios)
                                            for t in (types, necessary, sufficient))
        layout = LogicConv.layout(edge_index[1], necessary, sufficient, identity.size(0))
        x = identity
        for _ in range(self.steps):
            update = F.relu(self.conv(x, edge_index, types, layout) + identity)
            x = self.norm(x + F.dropout(update, p=self.dropout, training=self.training))
        return x if self.switch is None else x.reshape(self.n_scenarios, n_nodes, -1)

    def gene_importance(self) -> torch.Tensor:
        """Readout weight of each gene `[53]`, summing to 1 (needs `gene_readout`)."""
        return torch.softmax(self.gene_weight.weight.squeeze(-1), dim=0)

    def weighted_genes(self, x: torch.Tensor, batch: Batch) -> torch.Tensor:
        """Gene-weighted sum of states per graph `[n_graphs, hidden_dim]` (or per scenario)."""
        weights = self.gene_importance()[batch.node_id].unsqueeze(-1)
        dim = x.dim() - 2  # node axis: 0, or 1 with scenarios
        # softmax over the 53 genes, renormalised per graph in case a graph lacks some genes
        total = scatter(weights, batch.batch, dim=0, dim_size=batch.num_graphs, reduce="sum")
        weighted = scatter(x * weights, batch.batch, dim=dim, dim_size=batch.num_graphs,
                           reduce="sum")
        return weighted / total

    def forward(self, batch: Batch) -> torch.Tensor:
        """One logit per graph, shape `[n_graphs]`."""
        x = self.node_states(batch)
        dim = 0 if self.switch is None else 1
        summaries = [scatter(x, batch.batch, dim=dim, dim_size=batch.num_graphs, reduce=reduce)
                     for reduce in ("mean", "sum")]
        if self.gene_weight is not None:
            summaries.append(self.weighted_genes(x, batch))
        pooled = torch.cat(summaries, dim=-1)
        if self.switch is not None:  # combine scenarios: typical and best case
            pooled = torch.cat([pooled.mean(dim=0), pooled.max(dim=0).values], dim=-1)
        return self.readout(pooled).squeeze(-1)


MODELS = {"baseline_edge_gnn": BaselineEdgeGNN, "relational_gnn": RelationalGNN,
          "boolean_gnn": BooleanGNN}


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
