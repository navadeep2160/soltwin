
"""
SolTwin v8.1 — L1 Delta
Rolling baselines, z-scores, and deviation tracking for L1 metrics.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from src.core.models import L1Record

logger = logging.getLogger(__name__)


@dataclass
class L1Delta:
    """Delta metrics for a single slot."""
    slot: int
    vote_count_z: float
    fork_count_z: float
    empty_slot_rate_z: float
    vote_to_tx_ratio_z: float
    confirmation_latency_z: float
    consecutive_empty_z: float
    baseline_vote_count_mean: float
    baseline_vote_count_std: float


class L1DeltaEngine:
    """Compute rolling z-scores against baseline window."""

    def __init__(self, baseline_window: int = 432000, baseline_start: int = 1000):
        self.baseline_window = baseline_window
        self.baseline_start = baseline_start
        self._baseline: Dict[str, List[float]] = {
            "vote_count": [],
            "fork_count": [],
            "empty_slot_rate": [],
            "vote_to_tx_ratio": [],
            "confirmation_latency": [],
            "consecutive_empty": [],
        }
        self._is_baseline_ready: bool = False

    def _add_to_baseline(self, l1: L1Record) -> None:
        """Accumulate baseline statistics."""
        if l1.slot < self.baseline_start:
            return
        if len(self._baseline["vote_count"]) >= self.baseline_window:
            return

        self._baseline["vote_count"].append(float(l1.vote_count))
        self._baseline["fork_count"].append(float(l1.fork_count))
        self._baseline["empty_slot_rate"].append(l1.empty_slot_rate)
        self._baseline["vote_to_tx_ratio"].append(l1.vote_to_tx_ratio)
        self._baseline["confirmation_latency"].append(float(l1.confirmation_latency))
        self._baseline["consecutive_empty"].append(float(l1.consecutive_empty))

        if len(self._baseline["vote_count"]) >= self.baseline_window:
            self._is_baseline_ready = True
            logger.info(f"Baseline ready: {self.baseline_window} slots")

    def _zscore(self, value: float, history: List[float]) -> float:
        """Compute z-score against history."""
        if not history:
            return 0.0
        mean = np.mean(history)
        std = np.std(history)
        if std == 0:
            return 0.0
        return (value - mean) / std

    def compute_delta(self, l1: L1Record) -> Optional[L1Delta]:
        """Compute delta metrics for an L1 record."""
        self._add_to_baseline(l1)

        if not self._is_baseline_ready:
            return None

        return L1Delta(
            slot=l1.slot,
            vote_count_z=self._zscore(l1.vote_count, self._baseline["vote_count"]),
            fork_count_z=self._zscore(l1.fork_count, self._baseline["fork_count"]),
            empty_slot_rate_z=self._zscore(l1.empty_slot_rate, self._baseline["empty_slot_rate"]),
            vote_to_tx_ratio_z=self._zscore(l1.vote_to_tx_ratio, self._baseline["vote_to_tx_ratio"]),
            confirmation_latency_z=self._zscore(l1.confirmation_latency, self._baseline["confirmation_latency"]),
            consecutive_empty_z=self._zscore(l1.consecutive_empty, self._baseline["consecutive_empty"]),
            baseline_vote_count_mean=np.mean(self._baseline["vote_count"]),
            baseline_vote_count_std=np.std(self._baseline["vote_count"]),
        )

    def compute_batch(self, l1_records: List[L1Record]) -> List[L1Delta]:
        """Compute deltas for batch, ordered by slot."""
        sorted_records = sorted(l1_records, key=lambda r: r.slot)
        deltas = []
        for l1 in sorted_records:
            delta = self.compute_delta(l1)
            if delta:
                deltas.append(delta)
        return deltas

    def get_baseline_stats(self) -> Dict[str, Dict[str, float]]:
        """Return current baseline statistics."""
        return {
            metric: {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "count": len(values),
            }
            for metric, values in self._baseline.items()
        }

    def is_ready(self) -> bool:
        """Check if baseline is established."""
        return self._is_baseline_ready