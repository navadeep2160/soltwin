"""
SolTwin v8.1 — L0 Extractor
Reads Parquet files from /mnt/d/solana-data, produces L0Records.
"""

import logging
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import pandas as pd
import pyarrow.parquet as pq

from src.core.models import L0Record, VoteTx
from src.utils.config_loader import get_config

logger = logging.getLogger(__name__)


class L0Extractor:
    """Extracts L0 records from collector Parquet files."""

    def __init__(self):
        self.config = get_config()
        self._slot_features_path = self.config.source.slot_features
        self._votes_valid_path = self.config.source.votes_valid
        self._blocks_path = self.config.source.blocks
        self._validator_features_path = self.config.source.validator_features

    def _read_parquet_safe(self, path: Path, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Read Parquet with validation."""
        if not path.exists():
            raise FileNotFoundError(f"L0 source missing: {path}")
        try:
            df = pd.read_parquet(path, columns=columns)
            logger.info(f"Read {len(df)} rows from {path.name}")
            return df
        except Exception as e:
            logger.error(f"Failed to read {path}: {e}")
            raise

    def extract_votes_for_slot(self, slot: int, votes_df: pd.DataFrame) -> List[VoteTx]:
        """Extract vote transactions for a specific slot."""
        slot_votes = votes_df[votes_df["slot"] == slot]
        vote_txs = []
        for _, row in slot_votes.iterrows():
            try:
                vote_txs.append(
                    VoteTx(
                        voter=str(row.get("vote_account", "")),
                        vote_hash=str(row.get("vote_hash", "")),
                        vote_slots=tuple(row.get("vote_slots", [])) if isinstance(row.get("vote_slots"), (list, tuple)) else (int(row.get("vote_slots", 0)),),
                        stake=int(row.get("stake", 0)),
                    )
                )
            except (KeyError, ValueError, TypeError) as e:
                logger.warning(f"Skipping malformed vote at slot {slot}: {e}")
                continue
        return vote_txs

    def extract_slot_range(
        self,
        start_slot: Optional[int] = None,
        end_slot: Optional[int] = None,
        chunk_size: int = 10000,
    ) -> Iterator[List[L0Record]]:
        """
        Yield chunks of L0Records from slot_features + votes_valid.
        Reads in chunks to handle large datasets.
        """
        # Read slot-level data
        slot_df = self._read_parquet_safe(self._slot_features_path)
        votes_df = self._read_parquet_safe(self._votes_valid_path)

        # Filter by slot range if specified
        if start_slot is not None:
            slot_df = slot_df[slot_df["slot"] >= start_slot]
        if end_slot is not None:
            slot_df = slot_df[slot_df["slot"] <= end_slot]

        total_slots = len(slot_df)
        logger.info(f"Extracting L0 for {total_slots} slots")

        records = []
        for idx, (_, row) in enumerate(slot_df.iterrows()):
            slot = int(row["slot"])
            vote_txs = self.extract_votes_for_slot(slot, votes_df)

            record = L0Record(
                slot=slot,
                blockhash=str(row.get("blockhash", "")),
                parent_slot=int(row.get("parent_slot", 0)),
                block_time=int(row.get("block_time", 0)),
                leader=str(row.get("leader", "")),
                tx_count=int(row.get("tx_count", 0)),
                vote_txs=tuple(v.to_dict() if hasattr(v, "to_dict") else {
                    "voter": v.voter,
                    "vote_hash": v.vote_hash,
                    "vote_slots": list(v.vote_slots),
                    "stake": v.stake,
                } for v in vote_txs),
            )
            records.append(record)

            if len(records) >= chunk_size:
                logger.debug(f"Yielding chunk of {len(records)} records")
                yield records
                records = []

        if records:
            yield records

    def get_slot_bounds(self) -> Tuple[int, int]:
        """Return (min_slot, max_slot) from slot_features."""
        slot_df = self._read_parquet_safe(self._slot_features_path, columns=["slot"])
        return int(slot_df["slot"].min()), int(slot_df["slot"].max())

    def get_validator_count(self) -> int:
        """Return number of validators from validator_features."""
        val_df = self._read_parquet_safe(self._validator_features_path, columns=["vote_account"])
        return len(val_df["vote_account"].unique())