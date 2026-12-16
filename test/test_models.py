"""Tests for models: the shared interface, the baseline GNN and the registry."""
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.nn import RGCNConv
from torch_geometric.utils import scatter

from bnp import data, fileio, models


@pytest.fixture(name="batch")
def fixture_batch(data_dir: Path) -> Batch:
    """7 loaded graphs, including the one without edges (graph 0)."""
    train, _ = data.load_dataset(data_dir)
    return Batch.from_data_list(train[:7])


@pytest.mark.parametrize("use_node_id", [False, True])
def test_baseline_interface(batch: Batch, use_node_id: bool) -> None:
    """One finite logit per graph (also without edges) and gradients reach every parameter."""
    torch.manual_seed(0)
    model = models.BaselineEdgeGNN(hidden_dim=8, num_layers=2, use_node_id=use_node_id)
    logits = model(batch)
    assert logits.shape == (7,) and torch.isfinite(logits).all()
    logits.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_node_identity_changes_output(batch: Batch) -> None:
    """With node identity on, relabelling the nodes changes the prediction."""
    torch.manual_seed(0)
    model = models.BaselineEdgeGNN(hidden_dim=8, use_node_id=True).eval()
    shuffled = batch.clone()
    shuffled.node_id = torch.randperm(data.N_NODES).repeat(7)
    assert not torch.allclose(model(batch), model(shuffled))


def test_build_model() -> None:
    """Models are built by name with their parameters; unknown names list the options."""
    model = models.build_model({"name": "baseline_edge_gnn", "hidden_dim": 4})
    assert isinstance(model, models.BaselineEdgeGNN)
    with pytest.raises(KeyError, match="baseline_edge_gnn"):
        models.build_model({"name": "does_not_exist"})


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("use_node_id", [False, True])
def test_relational_interface(batch: Batch, reverse: bool, use_node_id: bool) -> None:
    """One finite logit per graph (also without edges) and gradients reach every parameter."""
    torch.manual_seed(0)
    model = models.RelationalGNN(hidden_dim=8, num_layers=2, reverse=reverse,
                                 use_node_id=use_node_id)
    logits = model(batch)
    assert logits.shape == (7,) and torch.isfinite(logits).all()
    logits.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def one_graph(edges: list[tuple[int, int, float, float, float]]) -> Batch:
    """Batch of one graph from rows (source, target, sign, necessary, sufficient)."""
    rows = torch.tensor(edges, dtype=torch.float)
    graph = Data(edge_index=rows[:, :2].long().T, edge_attr=rows[:, 2:], num_nodes=data.N_NODES,
                 node_id=torch.arange(data.N_NODES))
    return Batch.from_data_list([graph])


def test_relational_uses_edge_type_and_counts() -> None:
    """One changed necessary flag, or one more input of the same type, changes the output."""
    torch.manual_seed(0)
    model = models.RelationalGNN(hidden_dim=8).eval()
    base = model(one_graph([(0, 2, 1, 0, 0), (3, 4, 1, 0, 0)]))
    flipped = model(one_graph([(0, 2, 1, 1, 0), (3, 4, 1, 0, 0)]))
    extra = model(one_graph([(0, 2, 1, 0, 0), (3, 4, 1, 0, 0), (1, 2, 1, 0, 0)]))
    assert not torch.allclose(base, flipped)
    assert not torch.allclose(base, extra)


@pytest.mark.parametrize("reverse", [False, True])
def test_relational_reverse_messages(reverse: bool) -> None:
    """With reverse messages, the source of the only edge a->b hears from b after one layer."""
    torch.manual_seed(0)
    model = models.RelationalGNN(hidden_dim=8, num_layers=1, reverse=reverse)
    states = model.node_states(one_graph([(0, 1, 1, 0, 0)]))
    states[0].sum().backward()
    heard_from_target = model.node_emb.weight.grad[1].abs().sum() > 0
    assert heard_from_target == reverse


# GNN configs only: `rule_counts` is a logistic regression (tested in test_pipeline.py)
CONFIGS = [path for path in sorted((Path(__file__).parents[1] / "configs").glob("*.yaml"))
           if "model" in fileio.read(path) and fileio.read(path)["model"]["name"] != "rule_counts"]


def test_typed_conv_matches_rgcn() -> None:
    """The fast typed convolution computes the same update as PyG RGCNConv with summed inputs."""
    torch.manual_seed(0)
    x, edge_index = torch.randn(6, 4), torch.tensor([[0, 1, 2, 3, 3], [1, 2, 0, 1, 5]])
    types = torch.tensor([0, 1, 1, 2, 0])
    fast, reference = models.TypedConv(4, 3), RGCNConv(4, 4, 3, aggr="add")
    with torch.no_grad():
        reference.weight.copy_(fast.relation.weight.T.reshape(4, 3, 4).transpose(0, 1))
        reference.root.copy_(fast.root.weight.T)
        reference.bias.copy_(fast.root.bias)
    assert torch.allclose(fast(x, edge_index, types), reference(x, edge_index, types), atol=1e-6)


@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: p.stem)
def test_configs_build(config: Path, batch: Batch) -> None:
    """Every model config in `configs/` builds and runs on a batch."""
    model_config = fileio.read(config)["model"]
    if model_config.get("node_features"):
        batch.x = torch.zeros(batch.num_nodes, model_config["node_features"])
    model = models.build_model(model_config)
    assert model(batch).shape == (7,)


def test_logic_aggregation() -> None:
    """Necessary inputs combine by minimum (AND), sufficient by maximum (OR), others by sum."""
    messages = torch.tensor([[1.0, 5.0], [3.0, 2.0], [4.0, 4.0], [0.5, 0.5], [2.0, 2.0]])
    target = torch.tensor([0, 0, 1, 1, 1])
    necessary = torch.tensor([True, True, False, False, False])
    sufficient = torch.tensor([False, False, True, True, False])
    layout = models.LogicConv.layout(target, necessary, sufficient, n_nodes=3)
    and_part, or_part, sum_part = models.LogicConv.aggregate(messages, layout)
    assert torch.equal(and_part[0], torch.tensor([1.0, 2.0]))   # element-wise min of node 0
    assert torch.equal(or_part[1], torch.tensor([4.0, 4.0]))    # element-wise max of node 1
    assert torch.equal(sum_part[1], torch.tensor([2.0, 2.0]))
    assert not and_part[1:].any() and not or_part[0].any() and not sum_part[2].any()


@pytest.mark.parametrize("reverse", [False, True])
def test_boolean_interface(batch: Batch, reverse: bool) -> None:
    """One finite logit per graph (also without edges) and gradients reach every parameter."""
    torch.manual_seed(0)
    model = models.BooleanGNN(hidden_dim=8, steps=3, reverse=reverse)
    logits = model(batch)
    assert logits.shape == (7,) and torch.isfinite(logits).all()
    logits.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_boolean_shares_weights_across_steps() -> None:
    """More update steps reuse the same parameters."""
    def count(steps: int) -> int:
        return sum(p.numel() for p in models.BooleanGNN(hidden_dim=8, steps=steps).parameters())
    assert count(2) == count(6)


def test_boolean_reinjects_identity() -> None:
    """After many steps on a graph without edges, node states still depend on node identity."""
    torch.manual_seed(0)
    model = models.BooleanGNN(hidden_dim=8, steps=6).eval()
    graph = one_graph([(0, 0, 1, 0, 0)])
    states = model.node_states(graph)
    shuffled = graph.clone()
    shuffled.node_id = torch.roll(graph.node_id, 1)
    assert not torch.allclose(states[5], model.node_states(shuffled)[5])


@pytest.mark.parametrize("reduce", ["min", "max"])
def test_dense_reduce_matches_scatter(reduce: str) -> None:
    """The padded min / max equals PyG scatter, including nodes without inputs."""
    torch.manual_seed(0)
    messages, target = torch.randn(20, 3), torch.randint(0, 6, (20,))
    target[target == 4] = 5  # node 4 receives nothing
    expected = scatter(messages, target, dim=0, dim_size=7, reduce=reduce)
    layout = models.reduce_layout(target, 7)
    assert torch.allclose(models.dense_reduce(messages, layout, 7, reduce), expected)


def test_input_genes() -> None:
    """Inputs have a self-loop and no other regulator."""
    graph = one_graph([(0, 0, 1, 0, 0), (1, 1, 1, 0, 0), (2, 1, 1, 0, 0), (3, 4, 1, 0, 0)])
    inputs = models.input_genes(graph.edge_index, graph.num_nodes)
    assert inputs.dtype == torch.bool and inputs.shape == (data.N_NODES,)
    assert inputs.nonzero().flatten().tolist() == [0]  # node 1 also has regulator 2


def graphs_with_inputs() -> Batch:
    """Two graphs with input genes 0 and 3 (self-loops); 0 regulates 1, node 5 is untouched."""
    rows = [(0, 0, 1, 0, 0), (3, 3, 1, 0, 0), (0, 1, 1, 1, 0), (3, 1, -1, 0, 1), (1, 2, 1, 0, 0)]
    graph = one_graph(rows).to_data_list()[0]
    return Batch.from_data_list([graph, graph.clone()])


def test_boolean_scenarios_interface() -> None:
    """With scenarios: one finite logit per graph and gradients reach every parameter."""
    torch.manual_seed(0)
    model = models.BooleanGNN(hidden_dim=8, steps=3, scenarios=True, input_bits=2)
    logits = model(graphs_with_inputs())
    assert logits.shape == (2,) and torch.isfinite(logits).all()
    logits.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_boolean_scenarios_only_move_inputs() -> None:
    """Scenarios differ at the inputs and downstream, not at nodes the inputs never reach."""
    torch.manual_seed(0)
    model = models.BooleanGNN(hidden_dim=8, steps=3, scenarios=True, input_bits=2).eval()
    states = model.node_states(graphs_with_inputs())
    assert states.shape == (4, 2 * data.N_NODES, 8)
    assert not torch.allclose(states[0, 0], states[1, 0])  # input 0 is OFF in 0, ON in 1
    assert not torch.allclose(states[0, 2], states[1, 2])  # reached through node 1
    assert torch.allclose(states[0, 5], states[3, 5])      # never reached


def test_boolean_default_has_no_scenarios() -> None:
    """Without scenarios the model keeps its original parameters."""
    keys = set(models.BooleanGNN(hidden_dim=8).state_dict())
    assert not any(key.startswith("switch") for key in keys)
    assert models.BooleanGNN(hidden_dim=8).readout[0].in_features == 16


def test_boolean_mask_slot_default_unchanged() -> None:
    """Without the slot the relation transform keeps 8 relations."""
    assert models.BooleanGNN(hidden_dim=8).conv.n_relations == 8
    assert models.BooleanGNN(hidden_dim=8, mask_slot=True).conv.n_relations == 9
    assert models.BooleanGNN(hidden_dim=8, reverse=True, mask_slot=True).conv.n_relations == 17


@pytest.mark.parametrize("reverse", [False, True])
def test_boolean_hidden_edge_loses_type(reverse: bool) -> None:
    """A hidden edge's features do not affect node states; a visible one's do."""
    torch.manual_seed(0)
    model = models.BooleanGNN(hidden_dim=8, steps=3, reverse=reverse, mask_slot=True).eval()

    def states(sign: float, hide: bool) -> torch.Tensor:
        graph = one_graph([(0, 1, sign, 1, 0), (2, 1, 1, 0, 1)])
        graph.edge_mask = torch.tensor([hide, False])
        return model.node_states(graph)
    assert torch.allclose(states(1, hide=True), states(-1, hide=True))
    assert not torch.allclose(states(1, hide=False), states(-1, hide=False))


def test_gene_readout_default_unchanged() -> None:
    """Without the option there are no gene weights and the readout input stays 2 * hidden."""
    model = models.BooleanGNN(hidden_dim=8)
    assert not any(key.startswith("gene_weight") for key in model.state_dict())
    assert models.BooleanGNN(hidden_dim=8, gene_readout=True).readout[0].in_features == 24


def test_gene_importance_is_distribution(batch: Batch) -> None:
    """Gene weights are 53 non-negative numbers summing to 1, and they are learned."""
    torch.manual_seed(0)
    model = models.BooleanGNN(hidden_dim=8, steps=2, gene_readout=True)
    weights = model.gene_importance()
    assert weights.shape == (data.N_NODES,) and (weights >= 0).all()
    assert torch.isclose(weights.sum(), torch.tensor(1.0))
    model(batch).sum().backward()
    assert model.gene_weight.weight.grad is not None


def test_gene_readout_follows_weights() -> None:
    """When one gene's weight dominates, the weighted summary is that gene's state."""
    torch.manual_seed(0)
    model = models.BooleanGNN(hidden_dim=8, steps=2, gene_readout=True).eval()
    with torch.no_grad():
        model.gene_weight.weight[13] = 100.0
    graph = one_graph([(0, 13, 1, 1, 0), (2, 5, 1, 0, 1)])
    states = model.node_states(graph)
    assert torch.allclose(model.weighted_genes(states, graph)[0], states[13], atol=1e-4)


def test_boolean_node_features() -> None:
    """With node features the start state depends on them; without, the model is unchanged."""
    torch.manual_seed(0)
    model = models.BooleanGNN(hidden_dim=8, steps=2, node_features=3).eval()
    batch = one_graph([(0, 2, 1, 1, 0), (1, 2, 1, 0, 1)])
    batch.x = torch.zeros(data.N_NODES, 3)
    base = model(batch)
    batch.x[2, 0] = 1.0
    assert not torch.allclose(base, model(batch))
    assert models.BooleanGNN(hidden_dim=8).feature_proj is None
