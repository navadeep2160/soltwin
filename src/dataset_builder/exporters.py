"""SolTwin v9.1 — Dataset Exporters
Convert canonical dataset → framework-specific formats.

Principle: Transform ONLY. No feature computation. No normalization.
All features must already exist in CanonicalRecord.
"""

import logging
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .canonical_schema import CanonicalRecord

logger = logging.getLogger(__name__)


class BaseExporter:
    """Base class for all exporters."""

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export(self, records: List[CanonicalRecord], split: str = "train") -> Path:
        """Export records. Returns path to output file."""
        raise NotImplementedError


class NumPyExporter(BaseExporter):
    """Export to NumPy arrays: X (features), y (labels), slots."""

    DEFAULT_FEATURES = [
        "vote_count", "vote_hash_diversity", "largest_fork_stake_share",
        "validator_participation", "stake_concentration",
        "network_stake_concentration", "empty_slot_rate",
        "consecutive_empty", "vote_to_tx_ratio", "vote_delay_variance",
        "leader_diversity", "leader_failure_rate",
        "nakamoto_33", "nakamoto_66", "stake_gini",
    ]

    def __init__(
        self,
        output_dir: str,
        features: Optional[List[str]] = None,
        label_field: str = "is_anomaly",
    ):
        super().__init__(output_dir)
        self.features = features or self.DEFAULT_FEATURES
        self.label_field = label_field

    def export(self, records: List[CanonicalRecord], split: str = "train") -> Path:
        """Export to .npz file with X, y, slots, stages."""

        X = []
        y = []
        slots = []
        stages = []

        for r in records:
            row = []
            for feat in self.features:
                val = getattr(r, feat, 0.0)
                # Handle None
                if val is None:
                    val = 0.0
                row.append(float(val))

            X.append(row)
            y.append(1 if getattr(r, self.label_field, False) else 0)
            slots.append(r.slot)
            stages.append(r.stage)

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int64)
        slots = np.array(slots, dtype=np.int64)
        stages = np.array(stages)

        output_path = self.output_dir / f"{split}.npz"
        np.savez(
            output_path,
            X=X,
            y=y,
            slots=slots,
            stages=stages,
            feature_names=np.array(self.features),
        )

        logger.info(f"NumPyExporter: wrote {split} — X={X.shape}, y={y.shape} to {output_path}")
        return output_path


class PyTorchExporter(BaseExporter):
    """Export to torch.utils.data.Dataset for classical ML."""

    DEFAULT_FEATURES = NumPyExporter.DEFAULT_FEATURES

    def __init__(
        self,
        output_dir: str,
        features: Optional[List[str]] = None,
        label_field: str = "is_anomaly",
    ):
        super().__init__(output_dir)
        self.features = features or self.DEFAULT_FEATURES
        self.label_field = label_field

    def export(self, records: List[CanonicalRecord], split: str = "train") -> Path:
        """Export to .pt file with TensorDataset."""

        X = []
        y = []
        slots = []

        for r in records:
            row = [float(getattr(r, f, 0.0) or 0.0) for f in self.features]
            X.append(row)
            y.append(1 if getattr(r, self.label_field, False) else 0)
            slots.append(r.slot)

        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        slots_tensor = torch.tensor(slots, dtype=torch.long)

        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor, slots_tensor)

        output_path = self.output_dir / f"{split}.pt"
        torch.save({
            "dataset": dataset,
            "feature_names": self.features,
            "num_features": len(self.features),
            "num_samples": len(records),
            "split": split,
        }, output_path)

        logger.info(f"PyTorchExporter: wrote {split} — {len(records)} samples to {output_path}")
        return output_path


class CSVExporter(BaseExporter):
    """Export to CSV for analysis, notebooks, papers."""

    def __init__(
        self,
        output_dir: str,
        features: Optional[List[str]] = None,
    ):
        super().__init__(output_dir)
        self.features = features or NumPyExporter.DEFAULT_FEATURES

    def export(self, records: List[CanonicalRecord], split: str = "train") -> Path:
        """Export to CSV."""

        rows = []
        for r in records:
            row = {
                "slot": r.slot,
                "epoch": r.epoch,
                "stage": r.stage,
                "is_anomaly": r.is_anomaly,
                "leader": r.leader,
            }
            for feat in self.features:
                row[feat] = getattr(r, feat, None)
            rows.append(row)

        df = pd.DataFrame(rows)
        output_path = self.output_dir / f"{split}.csv"
        df.to_csv(output_path, index=False)

        logger.info(f"CSVExporter: wrote {split} — {len(df)} rows to {output_path}")
        return output_path


class ParquetExporter(BaseExporter):
    """Export to Parquet (already canonical format, but useful for subsets)."""

    def export(self, records: List[CanonicalRecord], split: str = "train") -> Path:
        """Export to Parquet."""

        rows = []
        for r in records:
            d = {}
            for key, value in r.__dict__.items():
                if isinstance(value, (list, dict, tuple)):
                    d[key] = str(value)  # Serialize complex types
                else:
                    d[key] = value
            rows.append(d)

        df = pd.DataFrame(rows)
        output_path = self.output_dir / f"{split}.parquet"
        df.to_parquet(output_path, index=False, compression="zstd")

        logger.info(f"ParquetExporter: wrote {split} — {len(df)} rows to {output_path}")
        return output_path


class PyGDataExporter(BaseExporter):
    """Export to PyG Data object (homogeneous graph).

    Requires graph snapshots. Falls back to node features only if no graph.
    """

    def __init__(
        self,
        output_dir: str,
        graph_snapshots_dir: Optional[str] = None,
    ):
        super().__init__(output_dir)
        self.graph_snapshots_dir = Path(graph_snapshots_dir) if graph_snapshots_dir else None

    def export(self, records: List[CanonicalRecord], split: str = "train") -> Path:
        """Export to PyG Data objects.

        For now, exports node features per slot. Full graph export requires
        loading snapshot files.
        """
        try:
            from torch_geometric.data import Data
        except ImportError:
            logger.error("PyGDataExporter: torch_geometric not installed")
            raise

        data_list = []

        for r in records:
            # Node features: one node per slot (simplified)
            # Full implementation would load graph snapshot
            x = torch.tensor([
                r.vote_count, r.vote_hash_diversity,
                r.largest_fork_stake_share, r.validator_participation,
                r.stake_concentration, r.empty_slot_rate,
                r.consecutive_empty, r.vote_to_tx_ratio,
                r.vote_delay_variance, r.leader_diversity,
                r.leader_failure_rate,
            ], dtype=torch.float32).unsqueeze(0)  # [1, num_features]

            y = torch.tensor([1 if r.is_anomaly else 0], dtype=torch.long)

            data = Data(
                x=x,
                y=y,
                slot=torch.tensor([r.slot], dtype=torch.long),
            )
            data_list.append(data)

        output_path = self.output_dir / f"{split}_pyg.pt"
        torch.save(data_list, output_path)

        logger.info(f"PyGDataExporter: wrote {split} — {len(data_list)} graphs to {output_path}")
        return output_path


class ExporterRegistry:
    """Registry of all exporters."""

    EXPORTERS = {
        "numpy": NumPyExporter,
        "pytorch": PyTorchExporter,
        "csv": CSVExporter,
        "parquet": ParquetExporter,
        "pyg": PyGDataExporter,
    }

    @classmethod
    def get(cls, name: str, output_dir: str, **kwargs) -> BaseExporter:
        """Get exporter by name."""
        exporter_cls = cls.EXPORTERS.get(name)
        if not exporter_cls:
            raise ValueError(f"Unknown exporter: {name}. Choose from {list(cls.EXPORTERS.keys())}")
        return exporter_cls(output_dir, **kwargs)

    @classmethod
    def list_exporters(cls) -> List[str]:
        return list(cls.EXPORTERS.keys())