"""
models/gnn.py

Graph Attention Network (GAT) for scene-level hazard classification.

Architecture:
    Input: node features [N, 12], edge features [E, 11]
    → GATv2Conv layer 1  (with edge features)
    → GATv2Conv layer 2
    → GATv2Conv layer 3
    → Global attention pooling  (graph-level embedding)
    → MLP classifier
    → 3-class output  (SAFE / CAUTION / DANGER)

Why GAT over GraphSAGE here:
    - Attention heads let the model learn WHICH neighbors matter most
    - A pedestrian node should get higher attention than a distant truck
    - Edge features (spatial relations) are incorporated via GATv2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric.nn.aggr import AttentionalAggregation
from torch_geometric.nn import BatchNorm


class DriveSenseGAT(nn.Module):
    def __init__(
        self,
        node_dim: int = 12,
        edge_dim: int = 11,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_classes: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.dropout = dropout

        # ── Input projection ──────────────────────────────────
        self.input_proj = nn.Linear(node_dim, hidden_dim)

        # ── GAT layers (GATv2 supports edge features natively) ─
        self.conv1 = GATv2Conv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            heads=num_heads,
            edge_dim=edge_dim,
            dropout=dropout,
            concat=True,        # output: hidden_dim * num_heads
        )
        self.bn1 = BatchNorm(hidden_dim * num_heads)

        self.conv2 = GATv2Conv(
            in_channels=hidden_dim * num_heads,
            out_channels=hidden_dim,
            heads=num_heads,
            edge_dim=edge_dim,
            dropout=dropout,
            concat=True,
        )
        self.bn2 = BatchNorm(hidden_dim * num_heads)

        self.conv3 = GATv2Conv(
            in_channels=hidden_dim * num_heads,
            out_channels=hidden_dim,
            heads=num_heads,
            edge_dim=edge_dim,
            dropout=dropout,
            concat=False,       # last layer: average heads → hidden_dim
        )
        self.bn3 = BatchNorm(hidden_dim)

        # ── Global attention pooling ───────────────────────────
        # Learns which nodes are most important for the graph-level decision
        self.gate_nn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        self.pooling = AttentionalAggregation(gate_nn=self.gate_nn)

        # ── MLP classifier ────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x, edge_index, edge_attr, batch):
        """
        Args:
            x:          [N, node_dim]    node features
            edge_index: [2, E]           edge connectivity
            edge_attr:  [E, edge_dim]    edge features
            batch:      [N]              batch assignment vector

        Returns:
            logits: [B, num_classes]
        """
        # Input projection
        x = F.relu(self.input_proj(x))
        x = F.dropout(x, p=self.dropout, training=self.training)

        # GAT layer 1
        x = self.conv1(x, edge_index, edge_attr)
        x = self.bn1(x)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # GAT layer 2
        x = self.conv2(x, edge_index, edge_attr)
        x = self.bn2(x)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # GAT layer 3
        x = self.conv3(x, edge_index, edge_attr)
        x = self.bn3(x)
        x = F.elu(x)

        # Global attention pooling → graph-level embedding [B, hidden_dim]
        x = self.pooling(x, batch)

        # Classify
        logits = self.classifier(x)
        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
