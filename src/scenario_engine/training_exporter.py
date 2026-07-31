"""
SolTwin v10 — Training Dataset Exporter
Saves labeled graphs to a single PyTorch file with temporal train/val/test masks.

Structure matches PyG best practice (MDST-GNN, SGAT-BC papers).
"""

import logging
from pathlib import Path
from typing import List, Tuple

import torch

from src.scenario_engine.attack_catalog import LABEL_MAP

logger = logging.getLogger(__name__)


class TrainingExporter:
    """
    Export labeled graphs for Tier 1 and Tier 2 training.

    Usage:
        exporter = TrainingExporter()
        exporter.add_tier1_graphs(tier1_graphs)
        exporter.add_tier2_graphs(tier2_graphs, tier2_labels, tier2_severities, tier2_slots)
        exporter.save("/path/to/training_dataset.pt")
    """

    def __init__(self):
        self.tier1_graphs: List[object] = []
        self.tier1_slots: List[int] = []

        self.tier2_graphs: List[object] = []
        self.tier2_labels: List[int] = []
        self.tier2_severities: List[str] = []
        self.tier2_slots: List[int] = []

    # --------------------------------------------------------------------------
    # Add data
    # --------------------------------------------------------------------------
    def add_tier1_graphs(
        self,
        graphs: List[object],
        slots: List[int],
    ) -> None:
        """Add healthy graphs for Tier 1 (unsupervised) training."""
        self.tier1_graphs.extend(graphs)
        self.tier1_slots.extend(slots)

    def add_tier2_graphs(
        self,
        graphs: List[object],
        labels: List[str],
        severities: List[str],
        slots: List[int],
    ) -> None:
        """Add labeled graphs for Tier 2 (supervised) training."""
        self.tier2_graphs.extend(graphs)
        self.tier2_labels.extend([LABEL_MAP.get(l, 0) for l in labels])
        self.tier2_severities.extend(severities)
        self.tier2_slots.extend(slots)

    # --------------------------------------------------------------------------
    # Temporal split: train 70% / val 15% / test 15% by slot order
    # --------------------------------------------------------------------------
    @staticmethod
    def _temporal_split_indices(slots: List[int]) -> Tuple[List[int], List[int], List[int]]:
        """Return (train_idx, val_idx, test_idx) sorted by slot ascending."""
        indexed = sorted(enumerate(slots), key=lambda x: x[1])
        n = len(indexed)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)

        train_idx = [idx for idx, _ in indexed[:n_train]]
        val_idx = [idx for idx, _ in indexed[n_train:n_train + n_val]]
        test_idx = [idx for idx, _ in indexed[n_train + n_val:]]

        return train_idx, val_idx, test_idx

    # --------------------------------------------------------------------------
    # Save
    # --------------------------------------------------------------------------
    def save(self, output_path: str) -> None:
        """Save the complete dataset to a single .pt file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Tier 1: no masks needed (all healthy, all for training)
        tier1_data = {
            "graphs": self.tier1_graphs,
            "slots": self.tier1_slots,
        }

        # Tier 2: temporal split
        t2_train, t2_val, t2_test = self._temporal_split_indices(self.tier2_slots)

        tier2_data = {
            "graphs": self.tier2_graphs,
            "labels": self.tier2_labels,
            "severities": self.tier2_severities,
            "slots": self.tier2_slots,
            "masks": {
                "train": t2_train,
                "val": t2_val,
                "test": t2_test,
            },
        }

        dataset = {
            "tier1": tier1_data,
            "tier2": tier2_data,
            "metadata": {
                "attack_families": list(LABEL_MAP.keys()),
                "temporal_split": True,
                "tier1_count": len(self.tier1_graphs),
                "tier2_count": len(self.tier2_graphs),
                "tier2_train": len(t2_train),
                "tier2_val": len(t2_val),
                "tier2_test": len(t2_test),
            },
        }

        torch.save(dataset, output_path)
        logger.info(
            "Dataset saved: %s | Tier1=%s, Tier2=%s (train=%s, val=%s, test=%s)",
            output_path,
            len(self.tier1_graphs),
            len(self.tier2_graphs),
            len(t2_train),
            len(t2_val),
            len(t2_test),
        )

    # --------------------------------------------------------------------------
    # Load (static method for verification)
    # --------------------------------------------------------------------------
    @staticmethod
    def load(path: str) -> dict:
        """Load a previously saved dataset."""
        return torch.load(path, weights_only=False)