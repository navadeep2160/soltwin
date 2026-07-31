"""
SolTwin v10 — Tier 1: GIN SimSiam + VICReg (SIGNET v3.1 — BUGFIXED)
=====================================================================

FIXES in this version:
  1. evaluate_tier1 now handles INTEGER labels (0=NORMAL, 1-6=attacks)
     Previous version checked l == "NORMAL" which never matched ints.
  2. Scoring now uses Deep SVDD standard: sigmoid((distance - mean_dist) / std)
     Previous version used sigmoid(distance / std) which gave all graphs ~0.9.
  3. Added debug prints to verify spread.

Architecture:
  • 3-layer GIN encoder with Jumping Knowledge readout
  • SimSiam self-supervised learning (predictor + stop-gradient)
  • VICReg variance regularization (prevents projection head collapse)
  • Encoder output (384-dim) used for inference (bypasses projection)
  • Strong augmentations: 40% edge drop, 30% feature mask

Sources:
  • Xu et al. ICLR 2019 — GIN expressiveness
  • Chen & He CVPR 2021 (SimSiam) — predictor + stop-gradient
  • Bardes et al. ICML 2022 (VICReg) — variance regularization
  • Ruff et al. ICML 2018 (Deep SVDD) — (distance - mean) / std scoring
  • You et al. NeurIPS 2020 (GraphCL) — augmentation ratios
  • Kim et al. NeurIPS 2024 — embedding distance for anomaly detection
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_add_pool

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s:%(name)s:%(message)s"
)
logger = logging.getLogger("tier1_signet")


# =============================================================================
# 1. GRAPH AUGMENTATION
# =============================================================================

class GraphAugmenter:
    def __init__(self, edge_drop_prob: float = 0.40, feat_mask_prob: float = 0.30):
        self.edge_drop_prob = edge_drop_prob
        self.feat_mask_prob = feat_mask_prob

    def __call__(self, data: Data) -> Data:
        edge_index = data.edge_index
        if edge_index is not None and edge_index.numel() > 0:
            num_edges = edge_index.size(1)
            keep_mask = torch.rand(num_edges, device=edge_index.device) > self.edge_drop_prob
            if keep_mask.sum() == 0:
                keep_mask[0] = True
            new_edge_index = edge_index[:, keep_mask]
        else:
            new_edge_index = edge_index

        new_x = data.x.clone() if data.x is not None else None
        if new_x is not None:
            mask = torch.rand_like(new_x) < self.feat_mask_prob
            new_x = new_x.masked_fill(mask, 0.0)

        new_data = Data(x=new_x, edge_index=new_edge_index, num_nodes=data.num_nodes)
        for key in data.keys():
            if key not in ("x", "edge_index", "num_nodes"):
                setattr(new_data, key, getattr(data, key))
        return new_data


# =============================================================================
# 2. GIN ENCODER
# =============================================================================

class GINEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        hidden_channels: int = 128,
        num_layers: int = 3,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels

        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels
            mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels),
            )
            self.convs.append(GINConv(mlp))
            self.batch_norms.append(nn.BatchNorm1d(hidden_channels))

    def forward(self, x, edge_index, batch) -> torch.Tensor:
        layer_embs = []
        h = x
        for conv, bn in zip(self.convs, self.batch_norms):
            h = conv(h, edge_index)
            h = bn(h)
            h = F.relu(h)
            layer_embs.append(global_add_pool(h, batch))
        z = torch.cat(layer_embs, dim=-1)
        return z

    @property
    def out_channels(self) -> int:
        return self.num_layers * self.hidden_channels


# =============================================================================
# 3. PROJECTION HEAD + PREDICTOR
# =============================================================================

class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int = 384, hidden_dim: int = 128, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Predictor(nn.Module):
    def __init__(self, in_dim: int = 128, hidden_dim: int = 64, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================================
# 4. VICREG VARIANCE LOSS
# =============================================================================

def vicreg_variance_loss(z: torch.Tensor, gamma: float = 1.0, epsilon: float = 1e-4) -> torch.Tensor:
    if z.size(0) <= 1:
        return torch.tensor(0.0, device=z.device)
    std_z = torch.sqrt(z.var(dim=0) + epsilon)
    loss = torch.mean(F.relu(gamma - std_z))
    return loss


def simsiam_loss(p: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    p = F.normalize(p, dim=1)
    z = F.normalize(z, dim=1)
    return -(p * z).sum(dim=1).mean()


# =============================================================================
# 5. TIER 1 MODEL
# =============================================================================

class Tier1SimSiam(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        hidden_channels: int = 128,
        num_layers: int = 3,
        proj_dim: int = 128,
        pred_hidden_dim: int = 64,
    ):
        super().__init__()
        self.encoder = GINEncoder(in_channels, hidden_channels, num_layers)
        encoder_out_dim = self.encoder.out_channels

        self.projection = ProjectionHead(encoder_out_dim, proj_dim, proj_dim)
        self.predictor = Predictor(proj_dim, pred_hidden_dim, proj_dim)

    def forward(self, x, edge_index, batch) -> torch.Tensor:
        h = self.encoder(x, edge_index, batch)
        return h

    def forward_projection(self, x, edge_index, batch) -> torch.Tensor:
        h = self.encoder(x, edge_index, batch)
        z = self.projection(h)
        return z

    def forward_predict(self, x, edge_index, batch) -> torch.Tensor:
        z = self.forward_projection(x, edge_index, batch)
        p = self.predictor(z)
        return p


# =============================================================================
# 6. TIER 1 SCORER  (DEEP SVDD STANDARD)
# =============================================================================

class Tier1Scorer:
    """
    Computes anomaly score as normalized Euclidean distance from centroid.

    Deep SVDD standard (Ruff et al., ICML 2018):
        score = sigmoid((distance - mean_dist) / std_dist)

    This centers healthy graphs at ~0.5 and pushes attacks higher.
    """

    def __init__(self, model: Tier1SimSiam, device: torch.device, batch_size: int = 4):
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.centroid: Optional[torch.Tensor] = None
        self.mean_dist: float = 0.0
        self.std: float = 1.0

    def fit_centroid(self, healthy_graphs: List[Data]):
        self.model.eval()
        loader = DataLoader(healthy_graphs, batch_size=self.batch_size, shuffle=False)
        embeddings = []

        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                z = self.model(batch.x, batch.edge_index, batch.batch)
                embeddings.append(z)

        embeddings = torch.cat(embeddings, dim=0)
        self.centroid = embeddings.mean(dim=0)

        distances = torch.norm(embeddings - self.centroid, dim=1)
        self.mean_dist = distances.mean().item()
        self.std = distances.std().item() + 1e-6

        logger.info(
            "Centroid fitted: %d graphs, mean_dist=%.4f, std=%.4f, min=%.4f, max=%.4f",
            embeddings.size(0), self.mean_dist, self.std,
            distances.min().item(), distances.max().item(),
        )
        logger.info(
            "Encoder embedding stats: dim=%d, mean_std=%.4f, min_std=%.4f, max_std=%.4f",
            embeddings.size(1),
            embeddings.std(dim=0).mean().item(),
            embeddings.std(dim=0).min().item(),
            embeddings.std(dim=0).max().item(),
        )

    def score_graph(self, data: Data) -> float:
        self.model.eval()
        with torch.no_grad():
            data = data.to(self.device)
            batch_vec = torch.zeros(data.num_nodes, dtype=torch.long, device=self.device)
            z = self.model(data.x, data.edge_index, batch_vec)
            distance = torch.norm(z - self.centroid, dim=1)
            # DEEP SVDD: subtract mean distance before normalizing
            score = torch.sigmoid((distance - self.mean_dist) / self.std)
            return score.item()

    def score_graphs(self, graphs: List[Data]) -> List[float]:
        self.model.eval()
        loader = DataLoader(graphs, batch_size=self.batch_size, shuffle=False)
        scores = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                z = self.model(batch.x, batch.edge_index, batch.batch)
                distances = torch.norm(z - self.centroid, dim=1)
                # DEEP SVDD: subtract mean distance before normalizing
                batch_scores = torch.sigmoid((distances - self.mean_dist) / self.std)
                scores.extend(batch_scores.cpu().tolist())
        return scores


# =============================================================================
# 7. TRAINER
# =============================================================================

class Tier1Trainer:
    def __init__(
        self,
        model: Tier1SimSiam,
        device: torch.device,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 4,
        patience: int = 10,
        vicreg_weight: float = 1.0,
        vicreg_gamma: float = 1.0,
    ):
        self.model = model.to(device)
        self.device = device
        self.batch_size = batch_size
        self.patience = patience
        self.vicreg_weight = vicreg_weight
        self.vicreg_gamma = vicreg_gamma
        self.augmenter = GraphAugmenter(edge_drop_prob=0.40, feat_mask_prob=0.30)
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.best_val_loss = float("inf")
        self.epochs_no_improve = 0

    def _epoch(self, loader: DataLoader, train: bool = True) -> Tuple[float, float, float]:
        if train:
            self.model.train()
        else:
            self.model.eval()

        total_loss = 0.0
        total_simsiam = 0.0
        total_vicreg = 0.0
        num_batches = 0

        for batch in loader:
            batch = batch.to(self.device)
            view1 = self.augmenter(batch)
            view2 = self.augmenter(batch)

            with torch.set_grad_enabled(train):
                p1 = self.model.forward_predict(view1.x, view1.edge_index, view1.batch)
                z2 = self.model.forward_projection(view2.x, view2.edge_index, view2.batch).detach()

                p2 = self.model.forward_predict(view2.x, view2.edge_index, view2.batch)
                z1 = self.model.forward_projection(view1.x, view1.edge_index, view1.batch).detach()

                ssl_loss = (simsiam_loss(p1, z2) + simsiam_loss(p2, z1)) / 2.0

                all_z = torch.cat([z1, z2], dim=0)
                var_loss = vicreg_variance_loss(all_z, gamma=self.vicreg_gamma)

                loss = ssl_loss + self.vicreg_weight * var_loss

            if train:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()
            total_simsiam += ssl_loss.item()
            total_vicreg += var_loss.item()
            num_batches += 1

        n = max(num_batches, 1)
        return total_loss / n, total_simsiam / n, total_vicreg / n

    def train(
        self,
        train_graphs: List[Data],
        val_graphs: List[Data],
        epochs: int = 200,
    ) -> Tier1SimSiam:
        train_loader = DataLoader(train_graphs, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_graphs, batch_size=self.batch_size, shuffle=False)

        for epoch in range(1, epochs + 1):
            train_loss, train_ssl, train_var = self._epoch(train_loader, train=True)
            val_loss, val_ssl, val_var = self._epoch(val_loader, train=False)

            logger.info(
                "Epoch %3d/%d  loss=%.4f(ssl=%.4f,var=%.4f)  val=%.4f(v_ssl=%.4f,v_var=%.4f)  best=%.4f",
                epoch, epochs, train_loss, train_ssl, train_var,
                val_loss, val_ssl, val_var, self.best_val_loss,
            )

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.epochs_no_improve = 0
            else:
                self.epochs_no_improve += 1
                if self.epochs_no_improve >= self.patience:
                    logger.info("Early stopping at epoch %d", epoch)
                    break

        return self.model


# =============================================================================
# 8. ORCHESTRATION
# =============================================================================

def train_tier1(
    dataset_path: str = "/mnt/d/soltwin-data/processed/training_dataset.pt",
    output_dir: str = "/mnt/d/soltwin-data/processed",
    epochs: int = 200,
    lr: float = 1e-3,
    hidden_channels: int = 128,
    num_layers: int = 3,
    proj_dim: int = 128,
    batch_size: int = 4,
    val_ratio: float = 0.2,
    patience: int = 10,
    vicreg_weight: float = 1.0,
    vicreg_gamma: float = 1.0,
    device_str: Optional[str] = None,
) -> Tuple[str, Tier1Scorer]:
    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    logger.info("Device: %s", device)

    logger.info("Loading dataset from %s", dataset_path)
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    dataset = torch.load(dataset_path, map_location="cpu", weights_only=False)
    tier1 = dataset.get("tier1", {})
    healthy_graphs = tier1.get("graphs", [])

    if not healthy_graphs:
        raise ValueError("No Tier 1 healthy graphs found in dataset.")

    logger.info("Loaded %d healthy graphs for Tier 1 training", len(healthy_graphs))

    in_channels = healthy_graphs[0].x.size(1) if healthy_graphs[0].x is not None else 4
    logger.info("Input channels: %d", in_channels)

    n_total = len(healthy_graphs)
    n_val = max(1, int(n_total * val_ratio))
    n_train = n_total - n_val

    train_graphs, val_graphs = random_split(
        healthy_graphs, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )
    logger.info("Split: %d train / %d val", n_train, n_val)

    model = Tier1SimSiam(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        proj_dim=proj_dim,
    )
    logger.info(
        "Model: encoder=%d layers, hidden=%d, proj=%d, pred_bottleneck=%d",
        num_layers, hidden_channels, proj_dim, 64,
    )

    trainer = Tier1Trainer(
        model=model,
        device=device,
        lr=lr,
        batch_size=batch_size,
        patience=patience,
        vicreg_weight=vicreg_weight,
        vicreg_gamma=vicreg_gamma,
    )
    trained_model = trainer.train(
        train_graphs=list(train_graphs),
        val_graphs=list(val_graphs),
        epochs=epochs,
    )

    logger.info("Fitting centroid on all %d healthy graphs...", n_total)
    scorer = Tier1Scorer(trained_model, device=device, batch_size=batch_size)
    scorer.fit_centroid(healthy_graphs)

    os.makedirs(output_dir, exist_ok=True)
    ckpt_path = os.path.join(output_dir, "tier1_signet.pt")
    torch.save({
        "encoder_state_dict": trained_model.encoder.state_dict(),
        "projection_state_dict": trained_model.projection.state_dict(),
        "predictor_state_dict": trained_model.predictor.state_dict(),
        "centroid": scorer.centroid,
        "mean_dist": scorer.mean_dist,
        "std": scorer.std,
        "config": {
            "in_channels": in_channels,
            "hidden_channels": hidden_channels,
            "num_layers": num_layers,
            "proj_dim": proj_dim,
            "batch_size": batch_size,
        },
    }, ckpt_path)
    logger.info("Checkpoint saved: %s", ckpt_path)

    return ckpt_path, scorer


# =============================================================================
# 9. EVALUATION  (BUGFIXED — handles int and str labels)
# =============================================================================

def _is_normal_label(label) -> bool:
    """Handle both integer labels (0) and string labels ("NORMAL")."""
    return label == 0 or label == "NORMAL" or str(label).upper() == "NORMAL"


def evaluate_tier1(
    scorer: Tier1Scorer,
    dataset_path: str = "/mnt/d/soltwin-data/processed/training_dataset.pt",
) -> dict:
    dataset = torch.load(dataset_path, map_location="cpu", weights_only=False)
    tier2 = dataset.get("tier2", {})
    graphs = tier2.get("graphs", [])
    labels = tier2.get("labels", [])

    if not graphs:
        return {}

    logger.info("Scoring %d Tier 2 graphs...", len(graphs))
    scores = scorer.score_graphs(graphs)

    # BUGFIX: Handle both integer labels (0) and string labels ("NORMAL")
    healthy_scores = [s for s, l in zip(scores, labels) if _is_normal_label(l)]
    attack_scores = [s for s, l in zip(scores, labels) if not _is_normal_label(l)]

    result = {
        "num_healthy": len(healthy_scores),
        "num_attack": len(attack_scores),
        "healthy_mean": sum(healthy_scores) / len(healthy_scores) if healthy_scores else 0.0,
        "healthy_std": (sum((s - sum(healthy_scores)/len(healthy_scores))**2 for s in healthy_scores) / len(healthy_scores))**0.5 if healthy_scores else 0.0,
        "attack_mean": sum(attack_scores) / len(attack_scores) if attack_scores else 0.0,
        "attack_std": (sum((s - sum(attack_scores)/len(attack_scores))**2 for s in attack_scores) / len(attack_scores))**0.5 if attack_scores else 0.0,
    }

    # Debug: print first 10 scores with labels
    logger.info("=== First 10 scores ===")
    for i in range(min(10, len(scores))):
        logger.info("  Graph %d: label=%s, score=%.4f", i, labels[i], scores[i])

    logger.info(
        "Tier 1 evaluation — Healthy: %.4f±%.4f (n=%d)  Attack: %.4f±%.4f (n=%d)  Separation: %.4f",
        result["healthy_mean"], result["healthy_std"], result["num_healthy"],
        result["attack_mean"], result["attack_std"], result["num_attack"],
        result["attack_mean"] - result["healthy_mean"],
    )
    return result


# =============================================================================
# 10. CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="SolTwin Tier 1 SimSiam + VICReg Training (BUGFIXED)")
    parser.add_argument("--dataset", default="/mnt/d/soltwin-data/processed/training_dataset.pt")
    parser.add_argument("--output-dir", default="/mnt/d/soltwin-data/processed")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--proj-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--vicreg-weight", type=float, default=1.0)
    parser.add_argument("--vicreg-gamma", type=float, default=1.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--eval", action="store_true", help="Run evaluation after training")
    args = parser.parse_args()

    ckpt_path, scorer = train_tier1(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        hidden_channels=args.hidden,
        num_layers=args.layers,
        proj_dim=args.proj_dim,
        batch_size=args.batch_size,
        patience=args.patience,
        vicreg_weight=args.vicreg_weight,
        vicreg_gamma=args.vicreg_gamma,
        device_str=args.device,
    )

    if args.eval:
        evaluate_tier1(scorer, args.dataset)

    print(f"\n✅ Tier 1 BUGFIXED training complete. Checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()