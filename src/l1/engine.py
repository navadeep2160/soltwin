"""
SolTwin v8.1 — L1 Engine
Computes consensus metrics per slot from L0 records.
"""

import logging
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.core.models import L0Record, L1Record

logger = logging.getLogger(__name__)


class L1Engine:
    """Compute L1 consensus metrics from L0 records."""

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self._empty_history: List[int] = []
        self._last_slot: Optional[int] = None

    def compute_slot(self, l0: L0Record) -> L1Record:
        """Compute L1 metrics for a single L0 record."""
        # Vote count
        vote_count = len(l0.vote_txs)

        # Stake-weighted votes per hash
        stake_by_hash: Dict[str, int] = defaultdict(int)
        for vt in l0.vote_txs:
            if isinstance(vt, dict):
                stake_by_hash[vt["vote_hash"]] += vt.get("stake", 0)
            else:
                stake_by_hash[vt.vote_hash] += getattr(vt, "stake", 0)

        # Fork count: unique vote hashes
        fork_count = len(stake_by_hash) if vote_count > 0 else 0

        # Empty slot detection
        empty_slot = 1 if l0.blockhash == "" or l0.tx_count == 0 else 0

        # Rolling empty slot rate
        self._empty_history.append(empty_slot)
        if len(self._empty_history) > self.window_size:
            self._empty_history.pop(0)
        empty_slot_rate = float(np.mean(self._empty_history))

        # Vote-to-tx ratio
        vote_to_tx_ratio = vote_count / max(l0.tx_count, 1)

        # Confirmation latency: min slot difference between vote and target
        confirmation_latency = self._compute_confirmation_latency(l0)

        # Consecutive empty streak in window
        consecutive_empty = self._max_consecutive_streak(self._empty_history)

        self._last_slot = l0.slot

        return L1Record(
            slot=l0.slot,
            vote_count=vote_count,
            stake_weighted_votes=dict(stake_by_hash),
            fork_count=fork_count,
            empty_slot=empty_slot,
            empty_slot_rate=empty_slot_rate,
            vote_to_tx_ratio=vote_to_tx_ratio,
            confirmation_latency=confirmation_latency,
            consecutive_empty=consecutive_empty,
        )

    def _compute_confirmation_latency(self, l0: L0Record) -> int:
        """Compute min confirmation latency from vote slots."""
        if not l0.vote_txs:
            return 0
        latencies = []
        for vt in l0.vote_txs:
            if isinstance(vt, dict):
                vote_slots = vt.get("vote_slots", [])
                if vote_slots:
                    latencies.append(l0.slot - min(vote_slots))
            else:
                if vt.vote_slots:
                    latencies.append(l0.slot - min(vt.vote_slots))
        return min(latencies) if latencies else 0

    def _max_consecutive_streak(self, binary_list: List[int]) -> int:
        """Max consecutive 1s in binary list."""
        max_streak = current = 0
        for val in binary_list:
            if val == 1:
                current += 1
                max_streak = max(max_streak, current)
            else:
                current = 0
        return max_streak

    def compute_batch(self, l0_records: List[L0Record]) -> List[L1Record]:
        """Compute L1 for batch of L0 records, ordered by slot."""
        sorted_records = sorted(l0_records, key=lambda r: r.slot)
        return [self.compute_slot(r) for r in sorted_records]

    def reset_window(self) -> None:
        """Reset rolling window state."""
        self._empty_history = []
        self._last_slot = None
        logger.info("L1Engine window reset")