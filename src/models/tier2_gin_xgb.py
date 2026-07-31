"""
SolTwin v10 — Tier 2: GIN Supervised Classifier (FIXED)
=========================================================

FIXES in this version:
  1. Masks are INDEX LISTS (not boolean tensors) — handled correctly
  2. Fixed num_classes=7 everywhere (not derived from data) — no more IndexError
  3. Class weights CAPPED at 20.0 — prevents loss explosion for rare classes
  4. Class names match attack catalog exactly
  5. Evaluation handles missing classes gracefully (0 support = 0 metrics)
  6. No assumptions about split format — uses whatever masks provide

Architecture:
  • 3-layer GIN encoder with Jumping Knowledge readout
  • MLP classifier: 384→128→7 with Dropout(0.5)
  • Weighted CrossEntropyLoss with capped weights
  • Fixed 7-class evaluation (accuracy, macro F1, per-class, confusion)
"""

import os
import logging
from typing import List, Tuple, Optional, Dict
from collections import Counter
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_add_pool

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("tier2_gin")

NUM_CLASSES = 7
CLASS_NAMES = ["NORMAL", "VOTE_DELAY", "TX_CONGESTION", "FORK", "STAKE_CONC", "LEADER_FAIL", "PARTICIP_DROP"]


# =============================================================================
# 1. GIN ENCODER
# =============================================================================

class GINEncoder(nn.Module):
    def __init__(self, in_channels: int = 4, hidden_channels: int = 128, num_layers: int = 3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels
            mlp = nn.Sequential(nn.Linear(in_dim, hidden_channels), nn.ReLU(), nn.Linear(hidden_channels, hidden_channels))
            self.convs.append(GINConv(mlp))
            self.batch_norms.append(nn.BatchNorm1d(hidden_channels))

    def forward(self, x, edge_index, batch):
        embs = []
        h = x
        for conv, bn in zip(self.convs, self.batch_norms):
            h = conv(h, edge_index)
            h = bn(h)
            h = F.relu(h)
            embs.append(global_add_pool(h, batch))
        return torch.cat(embs, dim=-1)

    @property
    def out_channels(self):
        return len(self.convs) * 128


# =============================================================================
# 2. CLASSIFIER
# =============================================================================

class MLPClassifier(nn.Module):
    def __init__(self, in_dim: int = 384, hidden_dim: int = 128, num_classes: int = 7, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class Tier2Model(nn.Module):
    def __init__(self, in_channels: int = 4, hidden_channels: int = 128, num_layers: int = 3, num_classes: int = 7):
        super().__init__()
        self.encoder = GINEncoder(in_channels, hidden_channels, num_layers)
        self.classifier = MLPClassifier(self.encoder.out_channels, 128, num_classes)

    def forward(self, x, edge_index, batch):
        return self.classifier(self.encoder(x, edge_index, batch))


# =============================================================================
# 3. TRAINER
# =============================================================================

class Tier2Trainer:
    def __init__(self, model, device, class_weights=None, lr=1e-3, wd=1e-5, batch_size=16, patience=20):
        self.model = model.to(device)
        self.device = device
        self.batch_size = batch_size
        self.patience = patience
        self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        self.best_f1 = 0.0
        self.no_improve = 0
        self.best_state = None

    def _epoch(self, loader, train=True):
        self.model.train() if train else self.model.eval()
        total_loss = correct = total = 0
        all_preds, all_labels = [], []
        for batch in loader:
            batch = batch.to(self.device)
            labels = batch.y
            with torch.set_grad_enabled(train):
                logits = self.model(batch.x, batch.edge_index, batch.batch)
                loss = self.criterion(logits, labels)
            if train:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
        return total_loss / max(len(loader), 1), correct / max(total, 1), torch.cat(all_preds), torch.cat(all_labels)

    def train(self, train_graphs, val_graphs, epochs=200):
        t_loader = DataLoader(train_graphs, batch_size=self.batch_size, shuffle=True)
        v_loader = DataLoader(val_graphs, batch_size=self.batch_size, shuffle=False)
        for epoch in range(1, epochs + 1):
            t_loss, t_acc, _, _ = self._epoch(t_loader, True)
            v_loss, v_acc, v_preds, v_labels = self._epoch(v_loader, False)
            v_f1 = macro_f1(v_preds, v_labels)
            logger.info("Epoch %3d/%d  train_loss=%.4f acc=%.4f  val_loss=%.4f acc=%.4f macro_f1=%.4f  best=%.4f",
                        epoch, epochs, t_loss, t_acc, v_loss, v_acc, v_f1, self.best_f1)
            if v_f1 > self.best_f1:
                self.best_f1 = v_f1
                self.no_improve = 0
                self.best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                self.no_improve += 1
                if self.no_improve >= self.patience:
                    logger.info("Early stopping at epoch %d (best val macro_f1=%.4f)", epoch, self.best_f1)
                    break
        if self.best_state:
            self.model.load_state_dict({k: v.to(self.device) for k, v in self.best_state.items()})
        return self.model


def macro_f1(preds, labels):
    f1s = []
    for c in range(NUM_CLASSES):
        tp = ((preds == c) & (labels == c)).sum().item()
        fp = ((preds == c) & (labels != c)).sum().item()
        fn = ((preds != c) & (labels == c)).sum().item()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s)


# =============================================================================
# 4. EVALUATION
# =============================================================================

def evaluate(model, graphs, labels, device, batch_size=16, split_name="test"):
    model.eval()
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    all_preds, all_probs = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch)
            all_preds.append(logits.argmax(dim=1).cpu())
            all_probs.append(F.softmax(logits, dim=1).cpu())
    preds = torch.cat(all_preds).numpy()
    labels_arr = torch.tensor(labels).numpy()
    acc = (preds == labels_arr).mean()

    # FIXED: Use NUM_CLASSES=7, not derived from data
    confusion = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
    for t, p in zip(labels_arr, preds):
        confusion[int(t)][int(p)] += 1

    per_class = {}
    for c in range(NUM_CLASSES):
        tp = confusion[c][c]
        fp = sum(confusion[r][c] for r in range(NUM_CLASSES) if r != c)
        fn = sum(confusion[c][p] for p in range(NUM_CLASSES) if p != c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        support = int((labels_arr == c).sum())
        per_class[CLASS_NAMES[c]] = {"precision": prec, "recall": rec, "f1": f1, "support": support}

    macro = sum(per_class[n]["f1"] for n in per_class) / len(per_class)
    total_s = sum(per_class[n]["support"] for n in per_class)
    weighted = sum(per_class[n]["f1"] * per_class[n]["support"] for n in per_class) / total_s if total_s > 0 else 0.0

    result = {"split": split_name, "accuracy": float(acc), "macro_f1": float(macro), "weighted_f1": float(weighted), "per_class": per_class, "confusion": confusion}

    logger.info("=" * 70)
    logger.info("Tier 2 Evaluation — %s Set (%d samples)", split_name.upper(), len(labels_arr))
    logger.info("=" * 70)
    logger.info("Accuracy: %.4f  |  Macro F1: %.4f  |  Weighted F1: %.4f", acc, macro, weighted)
    logger.info("-" * 70)
    logger.info("%-15s %10s %10s %10s %10s", "Class", "Precision", "Recall", "F1", "Support")
    logger.info("-" * 70)
    for name in CLASS_NAMES:
        m = per_class[name]
        logger.info("%-15s %10.4f %10.4f %10.4f %10d", name, m["precision"], m["recall"], m["f1"], m["support"])
    logger.info("-" * 70)
    logger.info("Confusion (rows=true, cols=pred):")
    header = "%-15s" % "True\Pred" + "".join("%10s" % n[:9] for n in CLASS_NAMES)
    logger.info(header)
    for i, name in enumerate(CLASS_NAMES):
        logger.info("%-15s" % name + "".join("%10d" % confusion[i][j] for j in range(NUM_CLASSES)))
    logger.info("=" * 70)
    return result


# =============================================================================
# 5. ORCHESTRATION
# =============================================================================

def train_tier2(
    dataset_path="/mnt/d/soltwin-data/processed/training_dataset.pt",
    output_dir="/mnt/d/soltwin-data/processed",
    epochs=200, lr=1e-3, hidden=128, layers=3, batch_size=16, patience=20, device_str=None,
):
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Device: %s", device)

    logger.info("Loading dataset from %s", dataset_path)
    d = torch.load(dataset_path, map_location="cpu", weights_only=False)
    t2 = d["tier2"]
    graphs = t2["graphs"]
    labels = t2["labels"]
    masks = t2["masks"]

    logger.info("Loaded %d graphs, %d labels", len(graphs), len(labels))
    logger.info("Label distribution (all): %s", dict(sorted(Counter(labels).items())))
    logger.info("Masks: %s", list(masks.keys()))

    # Attach labels to graphs
    for i, g in enumerate(graphs):
        g.y = torch.tensor([labels[i]], dtype=torch.long)

    # Handle masks as INDEX LISTS
    train_idx = masks["train"]
    val_idx = masks["val"]
    test_idx = masks["test"]
    logger.info("Split: train=%d, val=%d, test=%d", len(train_idx), len(val_idx), len(test_idx))

    train_graphs = [graphs[i] for i in train_idx]
    val_graphs = [graphs[i] for i in val_idx]
    test_graphs = [graphs[i] for i in test_idx]

    # Compute class weights from TRAIN set, CAP at 20.0
    train_labels = [graphs[i].y.item() for i in train_idx]
    train_counts = Counter(train_labels)
    max_count = max(train_counts.values()) if train_counts else 1
    weights = []
    for c in range(NUM_CLASSES):
        count = train_counts.get(c, 0)
        if count > 0:
            w = min(max_count / count, 20.0)  # CAP at 20.0
        else:
            w = 20.0  # Missing class gets max cap
        weights.append(w)
    class_weights = torch.tensor(weights, dtype=torch.float)
    logger.info("Class weights (capped at 20.0): %s", class_weights.tolist())
    logger.info("Train label distribution: %s", dict(sorted(train_counts.items())))

    # Model
    in_ch = graphs[0].x.size(1) if graphs[0].x is not None else 4
    model = Tier2Model(in_ch, hidden, layers, NUM_CLASSES)
    logger.info("Model: in=%d, hidden=%d, layers=%d, classes=%d", in_ch, hidden, layers, NUM_CLASSES)

    # Train
    trainer = Tier2Trainer(model, device, class_weights, lr, batch_size=batch_size, patience=patience)
    model = trainer.train(train_graphs, val_graphs, epochs)

    # Evaluate all splits
    metrics = {}
    for name, glist, idxs in [("train", train_graphs, train_idx), ("val", val_graphs, val_idx), ("test", test_graphs, test_idx)]:
        lbls = [graphs[i].y.item() for i in idxs]
        metrics[name] = evaluate(model, glist, lbls, device, batch_size, name)

    # Save
    os.makedirs(output_dir, exist_ok=True)
    ckpt = os.path.join(output_dir, "tier2_gin.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {"in_channels": in_ch, "hidden_channels": hidden, "num_layers": layers, "num_classes": NUM_CLASSES},
    }, ckpt)
    logger.info("Checkpoint saved: %s", ckpt)
    return ckpt, model, metrics


# =============================================================================
# 6. CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="SolTwin Tier 2 GIN Classifier (FIXED)")
    parser.add_argument("--dataset", default="/mnt/d/soltwin-data/processed/training_dataset.pt")
    parser.add_argument("--output-dir", default="/mnt/d/soltwin-data/processed")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    ckpt, model, metrics = train_tier2(
        dataset_path=args.dataset, output_dir=args.output_dir, epochs=args.epochs,
        lr=args.lr, hidden=args.hidden, layers=args.layers, batch_size=args.batch_size,
        patience=args.patience, device_str=args.device,
    )
    print(f"\n✅ Tier 2 training complete. Checkpoint: {ckpt}")
    print(f"   Test Accuracy:  {metrics['test']['accuracy']:.4f}")
    print(f"   Test Macro F1:  {metrics['test']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()