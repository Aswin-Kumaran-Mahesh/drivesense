"""
train.py

Training loop for DriveSenseGAT.

Usage (after build_dataset.py has been run):
    python train.py --data_dir ./data/graphs --epochs 50 --batch_size 32
"""

import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import argparse
import torch
import numpy as np
from pathlib import Path
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from models.gnn import DriveSenseGAT, count_parameters


# ── Dataset loader ─────────────────────────────────────────────

class SceneGraphDataset(torch.utils.data.Dataset):
    def __init__(self, graph_dir: str):
        self.files = sorted(Path(graph_dir).glob("*.pt"))
        if len(self.files) == 0:
            raise FileNotFoundError(f"No .pt graph files found in {graph_dir}")
        print(f"Loaded {len(self.files)} graphs from {graph_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        return torch.load(str(self.files[idx]))


def get_class_weights(dataset):
    """Compute inverse frequency weights to handle class imbalance."""
    counts = torch.zeros(3)
    for data in dataset:
        counts[data.y.item()] += 1
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * 3   # normalize
    return weights


# ── Training & eval functions ──────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        logits = model(
            batch.x,
            batch.edge_index,
            batch.edge_attr,
            batch.batch
        )

        loss = criterion(logits, batch.y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs
        preds = logits.argmax(dim=1)
        correct += (preds == batch.y).sum().item()
        total += batch.num_graphs

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    for batch in loader:
        batch = batch.to(device)
        logits = model(
            batch.x,
            batch.edge_index,
            batch.edge_attr,
            batch.batch
        )
        loss = criterion(logits, batch.y)
        total_loss += loss.item() * batch.num_graphs

        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch.y.cpu().numpy())

    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    return total_loss / len(loader.dataset), acc, all_preds, all_labels


# ── Main ───────────────────────────────────────────────────────

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Data ──────────────────────────────────────────────────
    train_dataset = SceneGraphDataset(os.path.join(args.data_dir, "train"))
    val_dataset   = SceneGraphDataset(os.path.join(args.data_dir, "val"))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size, shuffle=False, num_workers=0)

    # ── Class weights ─────────────────────────────────────────
    class_weights = get_class_weights(train_dataset).to(device)
    print(f"Class weights: {class_weights}")

    # ── Model ─────────────────────────────────────────────────
    model = DriveSenseGAT(
        node_dim=12,
        edge_dim=11,
        hidden_dim=64,
        num_heads=4,
        num_classes=3,
        dropout=0.3
    ).to(device)

    print(f"Model parameters: {count_parameters(model):,}")

    # ── Optimizer & scheduler ─────────────────────────────────
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    # ── Training loop ─────────────────────────────────────────
    best_val_acc = 0
    save_path = "best_model.pt"

    print(f"\nTraining for {args.epochs} epochs...\n")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, preds, labels = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(f"Epoch {epoch:03d} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  ↑ New best model saved (val_acc={val_acc:.4f})")

    # ── Final report ──────────────────────────────────────────
    print(f"\nBest Val Accuracy: {best_val_acc:.4f}")
    print("\nLoading best model for final evaluation...")
    model.load_state_dict(torch.load(save_path))
    _, final_acc, preds, labels = evaluate(model, val_loader, criterion, device)

    print(f"\nFinal Test Accuracy: {final_acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=["SAFE", "CAUTION", "DANGER"]))

    print("Confusion Matrix:")
    cm = confusion_matrix(labels, preds)
    print(f"              Pred SAFE  Pred CAUTION  Pred DANGER")
    for i, name in enumerate(["SAFE    ", "CAUTION ", "DANGER  "]):
        print(f"Actual {name}  {cm[i][0]:6d}        {cm[i][1]:6d}       {cm[i][2]:6d}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   type=str,   default="./data/graphs")
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--lr",         type=float, default=1e-3)
    args = parser.parse_args()
    main(args)
