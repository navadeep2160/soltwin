"""SolTwin v9.1 — Dataset Splitter
Temporal splits only. No random shuffle. No ML awareness.
"""

import logging
from typing import Dict, List, Tuple, Optional
from abc import ABC, abstractmethod

from .canonical_schema import CanonicalRecord

logger = logging.getLogger(__name__)


class SplitStrategy(ABC):
    """Abstract split strategy. Implementations determine how to split."""

    @abstractmethod
    def split(self, records: List[CanonicalRecord]) -> Dict[str, List[CanonicalRecord]]:
        """Return {split_name: records}."""
        pass

    @abstractmethod
    def get_metadata(self) -> Dict[str, any]:
        """Return strategy metadata for manifest."""
        pass


class TemporalSplitStrategy(SplitStrategy):
    """Simple temporal split: first N% train, next M% val, rest test.

    CRITICAL: Records must be sorted by slot before splitting.
    """

    def __init__(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ):
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio

    def split(self, records: List[CanonicalRecord]) -> Dict[str, List[CanonicalRecord]]:
        # Sort by slot (defensive)
        sorted_records = sorted(records, key=lambda r: r.slot)
        n = len(sorted_records)

        train_end = int(n * self.train_ratio)
        val_end = train_end + int(n * self.val_ratio)

        return {
            "train": sorted_records[:train_end],
            "val": sorted_records[train_end:val_end],
            "test": sorted_records[val_end:],
        }

    def get_metadata(self) -> Dict[str, any]:
        return {
            "strategy": "temporal",
            "train_ratio": self.train_ratio,
            "val_ratio": self.val_ratio,
            "test_ratio": self.test_ratio,
        }


class RollingWindowStrategy(SplitStrategy):
    """Rolling window: train on [t-W, t], predict t+1.

    For time-series cross-validation. Not a single split.
    """

    def __init__(self, window_size: int = 1000, step_size: int = 100):
        self.window_size = window_size
        self.step_size = step_size

    def split(self, records: List[CanonicalRecord]) -> Dict[str, List[CanonicalRecord]]:
        sorted_records = sorted(records, key=lambda r: r.slot)
        n = len(sorted_records)

        windows = []
        for start in range(0, n - self.window_size, self.step_size):
            end = start + self.window_size
            train = sorted_records[start:end]
            test = sorted_records[end:end + self.step_size] if end < n else []
            windows.append({"train": train, "test": test})

        # Return last window as primary split
        if windows:
            return {
                "train": windows[-1]["train"],
                "val": [],  # No val in rolling
                "test": windows[-1]["test"],
                "all_windows": windows,
            }
        return {"train": [], "val": [], "test": []}

    def get_metadata(self) -> Dict[str, any]:
        return {
            "strategy": "rolling_window",
            "window_size": self.window_size,
            "step_size": self.step_size,
        }


class EpochBasedStrategy(SplitStrategy):
    """Split by Solana epoch boundaries.

    Train on epoch N, val on N+1, test on N+2.
    """

    def __init__(self, train_epochs: int = 2, val_epochs: int = 1, test_epochs: int = 1):
        self.train_epochs = train_epochs
        self.val_epochs = val_epochs
        self.test_epochs = test_epochs

    def split(self, records: List[CanonicalRecord]) -> Dict[str, List[CanonicalRecord]]:
        # Group by epoch
        epoch_records: Dict[int, List[CanonicalRecord]] = {}
        for r in records:
            epoch = r.epoch if r.epoch is not None else 0
            if epoch not in epoch_records:
                epoch_records[epoch] = []
            epoch_records[epoch].append(r)

        sorted_epochs = sorted(epoch_records.keys())

        train_end = self.train_epochs
        val_end = train_end + self.val_epochs

        train = []
        for e in sorted_epochs[:train_end]:
            train.extend(epoch_records[e])

        val = []
        for e in sorted_epochs[train_end:val_end]:
            val.extend(epoch_records[e])

        test = []
        for e in sorted_epochs[val_end:]:
            test.extend(epoch_records[e])

        return {"train": train, "val": val, "test": test}

    def get_metadata(self) -> Dict[str, any]:
        return {
            "strategy": "epoch_based",
            "train_epochs": self.train_epochs,
            "val_epochs": self.val_epochs,
            "test_epochs": self.test_epochs,
        }


class WalkForwardStrategy(SplitStrategy):
    """Walk-forward: expand training set, fixed test horizon.

    Train: [0, t], Val: [t, t+h], Test: [t+h, t+2h]
    Then slide forward.
    """

    def __init__(self, initial_train: int = 5000, horizon: int = 1000, step: int = 500):
        self.initial_train = initial_train
        self.horizon = horizon
        self.step = step

    def split(self, records: List[CanonicalRecord]) -> Dict[str, List[CanonicalRecord]]:
        sorted_records = sorted(records, key=lambda r: r.slot)
        n = len(sorted_records)

        # Return the FIRST walk-forward split only
        # (callers can iterate for cross-validation)
        train_end = min(self.initial_train, n)
        val_end = min(train_end + self.horizon, n)
        test_end = min(val_end + self.horizon, n)

        return {
            "train": sorted_records[:train_end],
            "val": sorted_records[train_end:val_end],
            "test": sorted_records[val_end:test_end],
        }

    def get_metadata(self) -> Dict[str, any]:
        return {
            "strategy": "walk_forward",
            "initial_train": self.initial_train,
            "horizon": self.horizon,
            "step": self.step,
        }


class DatasetSplitter:
    """Orchestrates dataset splitting. No ML awareness."""

    STRATEGIES = {
        "temporal": TemporalSplitStrategy,
        "rolling_window": RollingWindowStrategy,
        "epoch_based": EpochBasedStrategy,
        "walk_forward": WalkForwardStrategy,
    }

    def __init__(self, strategy: str = "temporal", **strategy_kwargs):
        strategy_cls = self.STRATEGIES.get(strategy)
        if not strategy_cls:
            raise ValueError(f"Unknown strategy: {strategy}. Choose from {list(self.STRATEGIES.keys())}")

        self.strategy = strategy_cls(**strategy_kwargs)
        self.strategy_name = strategy

    def split(self, records: List[CanonicalRecord]) -> Dict[str, List[CanonicalRecord]]:
        """Split records. Always returns {train, val, test}."""
        result = self.strategy.split(records)

        # Ensure all three keys exist
        for key in ["train", "val", "test"]:
            if key not in result:
                result[key] = []

        logger.info(
            f"DatasetSplitter: {self.strategy_name} — "
            f"train={len(result['train'])}, val={len(result['val'])}, test={len(result['test'])}"
        )

        return result

    def get_metadata(self) -> Dict[str, any]:
        return self.strategy.get_metadata()