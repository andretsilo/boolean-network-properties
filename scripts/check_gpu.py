"""
Check which devices can train a small edge-aware GNN and how fast.

Runs a forward + backward pass of a GINE model on a batch of synthetic graphs shaped like the
competition data (53 nodes, directed edges, 3 edge features) on every available device:
CPU, ROCm/CUDA (`torch.cuda`) and DirectML (`torch_directml`, if installed).

Usage: python scripts/check_gpu.py [--graphs 256] [--edges 120] [--steps 20]
"""
import argparse
import time

import torch
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GINEConv, global_add_pool

NUM_NODES = 53
EDGE_DIM = 3


def make_batch(num_graphs: int, num_edges: int, seed: int = 0) -> Batch:
    """Random graphs with the competition shapes (no node features)."""
    gen = torch.Generator().manual_seed(seed)
    graphs = []
    for _ in range(num_graphs):
        edge_index = torch.randint(0, NUM_NODES, (2, num_edges), generator=gen)
        edge_attr = torch.randint(0, 2, (num_edges, EDGE_DIM), generator=gen).float()
        graphs.append(Data(edge_index=edge_index, edge_attr=edge_attr, num_nodes=NUM_NODES))
    return Batch.from_data_list(graphs)


class TinyGNN(nn.Module):
    """Node id embedding -> 3 GINE layers -> sum pooling -> logit."""

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.node_emb = nn.Embedding(NUM_NODES, hidden)
        self.convs = nn.ModuleList(
            GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU()), edge_dim=EDGE_DIM)
            for _ in range(3)
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, batch: Batch) -> torch.Tensor:
        """Return one logit per graph, shape [num_graphs]."""
        node_ids = torch.arange(batch.num_nodes, device=batch.edge_index.device) % NUM_NODES
        x = self.node_emb(node_ids)
        for conv in self.convs:
            x = conv(x, batch.edge_index, batch.edge_attr)
        return self.head(global_add_pool(x, batch.batch)).squeeze(-1)


def list_devices() -> list[tuple[str, torch.device]]:
    """All devices worth testing, with a readable name."""
    devices = [("cpu", torch.device("cpu"))]
    if torch.cuda.is_available():
        backend = "rocm" if torch.version.hip else "cuda"
        for i in range(torch.cuda.device_count()):
            name = f"{backend}:{i} {torch.cuda.get_device_name(i)}"
            devices.append((name, torch.device("cuda", i)))
    try:
        import torch_directml  # pylint: disable=import-outside-toplevel
        for i in range(torch_directml.device_count()):
            name = torch_directml.device_name(i).strip("\x00")
            devices.append((f"directml:{i} {name}", torch_directml.device(i)))
    except ImportError:
        pass
    return devices


def benchmark(device: torch.device, batch: Batch, steps: int) -> float:
    """Mean seconds per training step (forward + backward + optimizer)."""
    torch.manual_seed(0)
    model = TinyGNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    batch = batch.to(device)
    target = (torch.arange(batch.num_graphs) % 2).float().to(device)
    loss_fn = nn.BCEWithLogitsLoss()

    def step() -> float:
        opt.zero_grad()
        loss = loss_fn(model(batch), target)
        loss.backward()
        opt.step()
        return loss.item()  # .item() forces the device to finish, so timing is honest

    for _ in range(3):  # warm-up: kernel compilation / caching
        step()
    start = time.perf_counter()
    for _ in range(steps):
        step()
    return (time.perf_counter() - start) / steps


def main() -> None:
    """Benchmark every device and print a summary table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--graphs", type=int, default=256, help="graphs per batch")
    parser.add_argument("--edges", type=int, default=120, help="edges per graph")
    parser.add_argument("--steps", type=int, default=20, help="timed training steps")
    args = parser.parse_args()

    print(f"torch {torch.__version__} | hip {torch.version.hip} | cuda {torch.version.cuda}")
    batch = make_batch(args.graphs, args.edges)
    for name, device in list_devices():
        try:
            secs = benchmark(device, batch, args.steps)
            print(f"{name:45s} {secs * 1000:8.1f} ms/step")
        except Exception as err:  # pylint: disable=broad-exception-caught
            # diagnostic script: report the failing device and keep testing the others
            print(f"{name:45s} FAILED: {type(err).__name__}: {err}")


if __name__ == "__main__":
    main()
