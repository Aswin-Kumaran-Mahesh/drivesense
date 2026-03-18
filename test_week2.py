"""
test_week2.py

Sanity check for the GAT model — no dataset needed.
Creates synthetic graphs and runs a forward pass + training step.

Usage:
    python test_week2.py
"""

import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
from torch_geometric.data import Data, Batch
from models.gnn import DriveSenseGAT, count_parameters


def make_fake_graph(n_nodes=4, label=1):
    """Create a random scene graph for testing."""
    x = torch.rand(n_nodes, 12)

    # Fully connected directed edges
    edges = [[i, j] for i in range(n_nodes) for j in range(n_nodes) if i != j]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_attr  = torch.rand(len(edges), 11)

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([label], dtype=torch.long),
        num_nodes=n_nodes
    )


def test_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 55)
    print("DriveSense - Week 2 Model Test")
    print(f"Device: {device}")
    print("=" * 55)

    # ── 1. Build model ─────────────────────────────────────
    print("\n[1/4] Building GAT model...")
    model = DriveSenseGAT(
        node_dim=12,
        edge_dim=11,
        hidden_dim=64,
        num_heads=4,
        num_classes=3,
        dropout=0.3
    ).to(device)
    print(f"  Parameters: {count_parameters(model):,}")

    # ── 2. Forward pass ────────────────────────────────────
    print("\n[2/4] Forward pass with synthetic batch...")
    graphs = [
        make_fake_graph(n_nodes=3, label=0),
        make_fake_graph(n_nodes=5, label=1),
        make_fake_graph(n_nodes=4, label=2),
        make_fake_graph(n_nodes=2, label=0),
    ]
    batch = Batch.from_data_list(graphs).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)

    print(f"  Input graphs: {len(graphs)}")
    print(f"  Logits shape: {logits.shape}   (expected: [4, 3])")
    print(f"  Predictions:  {logits.argmax(dim=1).tolist()}")
    assert logits.shape == (4, 3), "Logits shape mismatch"

    # ── 3. Training step ───────────────────────────────────
    print("\n[3/4] Single training step...")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()

    optimizer.zero_grad()
    logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    loss = criterion(logits, batch.y)
    loss.backward()
    optimizer.step()

    print(f"  Loss: {loss.item():.4f}  (should be ~1.1 for random init)")

    # ── 4. GPU memory ──────────────────────────────────────
    print("\n[4/4] GPU memory check...")
    if device.type == "cuda":
        allocated = torch.cuda.memory_allocated(device) / 1024**2
        reserved  = torch.cuda.memory_reserved(device)  / 1024**2
        print(f"  Allocated: {allocated:.1f} MB")
        print(f"  Reserved:  {reserved:.1f} MB")
        print(f"  Available: {8192 - reserved:.0f} MB free (approx)")
    else:
        print("  Running on CPU")

    print("\n" + "=" * 55)
    print("Week 2 model test passed.")
    print("Next: run build_dataset.py once KITTI is downloaded,")
    print("then: python train.py --data_dir ./data/graphs")
    print("=" * 55)


if __name__ == "__main__":
    test_model()
