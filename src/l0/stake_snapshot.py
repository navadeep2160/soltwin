"""SolTwin v9.1 — Stake Snapshot
Epoch boundary stake capture from validators.parquet.
Reviewer: Good idea, but epoch calc was wrong. Fixed to use dataset epochs.
"""

import logging
from pathlib import Path
from typing import Dict, Optional

import duckdb

logger = logging.getLogger(__name__)


class StakeSnapshot:
    """Captures validator stake at epoch boundaries.

    validators.parquet has multiple epoch snapshots per validator.
    This class provides stake lookup by epoch using ACTUAL epoch values
    from the dataset (NOT slot//432000).
    """

    def __init__(self, validators_path: Path):
        self._validators_path = validators_path
        self._epoch_stakes: Dict[int, Dict[str, int]] = {}
        self._epoch_slots: Dict[int, int] = {}  # epoch -> representative slot
        self._latest_epoch: Optional[int] = None
        self._loaded = False

    def load(self) -> None:
        """Load all epoch snapshots into memory."""
        if self._loaded:
            return

        if not self._validators_path.exists():
            logger.warning("validators.parquet not found: %s", self._validators_path)
            return

        logger.info("Loading stake snapshots from %s", self._validators_path)
        conn = duckdb.connect()

        result = conn.execute(f"""
            SELECT vote_account, identity_pubkey, epoch, activated_stake, slot
            FROM read_parquet('{self._validators_path}')
            WHERE activated_stake > 0
            ORDER BY epoch DESC, activated_stake DESC
        """)

        count = 0
        for batch in result.fetch_record_batch(10_000):
            for row in batch.to_pylist():
                epoch = int(row["epoch"] or 0)
                vote_account = str(row["vote_account"] or "")
                identity = str(row["identity_pubkey"] or "")
                stake = int(row["activated_stake"] or 0)
                slot = int(row["slot"] or 0)

                if epoch not in self._epoch_stakes:
                    self._epoch_stakes[epoch] = {}
                    self._epoch_slots[epoch] = slot

                # Store by identity (primary key for vote join)
                if identity:
                    self._epoch_stakes[epoch][identity] = max(
                        self._epoch_stakes[epoch].get(identity, 0), stake
                    )
                count += 1

        conn.close()
        self._loaded = True
        self._latest_epoch = max(self._epoch_stakes.keys()) if self._epoch_stakes else None

        logger.info(
            "Loaded %s stake entries across %s epochs (latest: %s)",
            count, len(self._epoch_stakes), self._latest_epoch
        )

    def get_stake(self, validator_id: str, epoch: Optional[int] = None) -> int:
        """Get stake for a validator at a specific epoch (or latest)."""
        if not self._loaded:
            self.load()

        target_epoch = epoch if epoch is not None else self._latest_epoch
        if target_epoch is None:
            return 0

        epoch_data = self._epoch_stakes.get(target_epoch, {})
        return epoch_data.get(validator_id, 0)

    def get_epoch_stakes(self, epoch: Optional[int] = None) -> Dict[str, int]:
        """Get all stakes for an epoch."""
        if not self._loaded:
            self.load()

        target_epoch = epoch if epoch is not None else self._latest_epoch
        if target_epoch is None:
            return {}

        return dict(self._epoch_stakes.get(target_epoch, {}))

    def get_total_stake(self, epoch: Optional[int] = None) -> int:
        """Get total active stake for an epoch."""
        stakes = self.get_epoch_stakes(epoch)
        # Deduplicate: each validator appears by identity
        return sum(stakes.values())

    def get_epoch_for_slot(self, slot: int) -> Optional[int]:
        """Get epoch for a slot using actual epoch data.

        REVIEWER FIX: Uses pre-built epoch->slot mapping from validators.
        Falls back to nearest known epoch.
        """
        if not self._loaded:
            self.load()

        # Find which epoch this slot belongs to
        for epoch, epoch_slot in sorted(self._epoch_slots.items(), reverse=True):
            if slot >= epoch_slot:
                return epoch

        return self._latest_epoch

    def get_validator_count(self, epoch: Optional[int] = None) -> int:
        """Get validator count for an epoch."""
        stakes = self.get_epoch_stakes(epoch)
        return len(stakes)

    def get_nakamoto_coefficient(self, threshold: float = 0.33, epoch: Optional[int] = None) -> int:
        """Compute Nakamoto coefficient for given stake threshold.

        Returns minimum number of validators whose cumulative stake exceeds threshold.
        """
        stakes = self.get_epoch_stakes(epoch)
        if not stakes:
            return 0

        total = sum(stakes.values())
        if total == 0:
            return 0

        target = total * threshold
        cumulative = 0
        count = 0

        for _, stake in sorted(stakes.items(), key=lambda x: x[1], reverse=True):
            cumulative += stake
            count += 1
            if cumulative >= target:
                return count

        return count

    def get_stake_gini(self, epoch: Optional[int] = None) -> float:
        """Compute Gini coefficient of stake distribution."""
        stakes = list(self.get_epoch_stakes(epoch).values())
        if not stakes or len(stakes) < 2:
            return 0.0

        n = len(stakes)
        sorted_stakes = sorted(stakes)
        cumsum = 0
        for i, stake in enumerate(sorted_stakes):
            cumsum += (i + 1) * stake

        return (2 * cumsum) / (n * sum(sorted_stakes)) - (n + 1) / n