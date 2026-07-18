"""SolTwin v9.1 — L0 Layer Loader
Canonical loader for L0 records, vote transactions, leader schedule, and stake snapshot.
All L0 consumers MUST use this module. No direct parquet access allowed.

Reconstructs L0Record objects from the 4-file persisted layout:
    {dataset_dir}/
        l0_records.parquet         — slot-level data
        vote_txs.parquet           — individual vote transactions (FK: slot)
        leader_schedule.parquet    — leader per slot (derived from L0)
        stake_snapshot.parquet     — validator stakes (derived from L0 votes)
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd
import pyarrow.parquet as pq
import numpy as np

logger = logging.getLogger(__name__)


# --- Re-export dataclasses from protocol_operations for consistency ---
# These MUST match the Bible schema exactly.

@dataclass(frozen=True)
class VoteTx:
    voter_identity: str
    vote_account: str
    vote_slots: Tuple[int, ...]
    vote_hash: str
    stake: int
    latency_ms: int
    confirmation_status: str = ""
    injected_delay_slots: int = 0  # TEMP: simulation metadata


@dataclass(frozen=True)
class L0Record:
    slot: int
    blockhash: Optional[str]
    parent_slot: int
    block_time: int
    leader: str
    tx_count: int
    is_empty: bool
    vote_txs: Tuple[VoteTx, ...]
    block_known: bool


@dataclass(frozen=True)
class StakeSnapshot:
    validator_id: str
    stake: int


@dataclass(frozen=True)
class LeaderScheduleEntry:
    slot: int
    leader: str


class L0LayerLoader:
    """Canonical loader for the persisted L0 layer.

    Usage:
        loader = L0LayerLoader("data/training_datasets/healthy_v2.0_10k")
        records = loader.load_l0_records(max_slots=1000)
        stake_map = loader.load_stake_snapshot()
        leader_map = loader.load_leader_schedule()
    """

    EXPECTED_FILES = (
        "l0_records.parquet",
        "vote_txs.parquet",
        "leader_schedule.parquet",
        "stake_snapshot.parquet",
    )

    def __init__(self, dataset_dir: str):
        self.dataset_dir = Path(dataset_dir)
        self._validate_layout()

    def _validate_layout(self) -> None:
        missing = [f for f in self.EXPECTED_FILES if not (self.dataset_dir / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"L0 layer incomplete in {self.dataset_dir}. Missing: {missing}"
            )
        logger.info(f"L0LayerLoader: validated layout in {self.dataset_dir}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_l0_records(
        self,
        max_slots: Optional[int] = None,
        slot_start: Optional[int] = None,
        slot_end: Optional[int] = None,
    ) -> List[L0Record]:
        """Load full L0Record objects by joining l0_records + vote_txs.

        Args:
            max_slots: Maximum number of slots to load (from start).
            slot_start: Inclusive start slot filter.
            slot_end: Inclusive end slot filter.

        Returns:
            List of L0Record with fully populated vote_txs.
        """
        l0_path = self.dataset_dir / "l0_records.parquet"
        vote_path = self.dataset_dir / "vote_txs.parquet"

        # --- Load slot-level records ---
        l0_df = pd.read_parquet(l0_path)
        if slot_start is not None:
            l0_df = l0_df[l0_df["slot"] >= slot_start]
        if slot_end is not None:
            l0_df = l0_df[l0_df["slot"] <= slot_end]
        if max_slots is not None:
            l0_df = l0_df.iloc[:max_slots]

        # --- Load and index vote transactions by slot ---
        vote_df = pd.read_parquet(vote_path)
        # Filter to slots we actually need (memory-efficient)
        needed_slots = set(l0_df["slot"].tolist())
        vote_df = vote_df[vote_df["slot"].isin(needed_slots)]

        # Group votes by slot
        vote_groups: Dict[int, List[VoteTx]] = {}
        for slot, group in vote_df.groupby("slot"):
            txs = []
            for _, row in group.iterrows():
                # vote_slots may be stored as list, numpy array, or string
                vs = row.get("vote_slots", [])

                # Handle numpy arrays (from pyarrow list columns)
                if isinstance(vs, np.ndarray):
                    vs = vs.tolist()
                # Handle pandas Series/arrays
                elif hasattr(vs, "tolist"):
                    vs = vs.tolist()
                # Handle string representation
                elif isinstance(vs, str):
                    vs = [int(x) for x in vs.strip("[]()").split(",") if x.strip()]
                # Handle scalar
                elif pd.notna(vs) and not isinstance(vs, (list, tuple)):
                    vs = [int(vs)]
                elif not isinstance(vs, (list, tuple)):
                    vs = []

                # Ensure all elements are int
                vs = [int(x) for x in vs] if vs else []

                txs.append(
                    VoteTx(
                        voter_identity=str(row["voter_identity"]),
                        vote_account=str(row.get("vote_account", "")),
                        vote_slots=tuple(vs),
                        vote_hash=str(row["vote_hash"]),
                        stake=int(row["stake"]),
                        latency_ms=int(row.get("latency_ms", 0)),
                        confirmation_status=str(row.get("confirmation_status", "")),
                        injected_delay_slots=int(row.get("injected_delay_slots", 0)),
                    )
                )
            vote_groups[int(slot)] = tuple(txs)

        # --- Reconstruct L0Record objects ---
        records: List[L0Record] = []
        for _, row in l0_df.iterrows():
            slot = int(row["slot"])
            bh = row["blockhash"]
            # Handle empty string / None consistently
            blockhash = None if bh is None else str(bh)
            is_empty = bool(row.get("is_empty", blockhash is None))

            records.append(
                L0Record(
                    slot=slot,
                    blockhash=blockhash,
                    parent_slot=int(row["parent_slot"]),
                    block_time=int(row["block_time"]),
                    leader=str(row["leader"]),
                    tx_count=int(row["tx_count"]),
                    is_empty=is_empty,
                    vote_txs=vote_groups.get(slot, ()),
                    block_known=bool(row.get("block_known", blockhash is not None)),
                )
            )

        logger.info(
            f"L0LayerLoader: loaded {len(records)} L0Records, "
            f"{sum(len(r.vote_txs) for r in records)} total votes"
        )
        return records

    def load_stake_snapshot(self) -> Dict[str, int]:
        """Load stake snapshot as {validator_id: stake}."""
        path = self.dataset_dir / "stake_snapshot.parquet"
        df = pd.read_parquet(path)
        return {
            str(row["validator_id"]): int(row["stake"])
            for _, row in df.iterrows()
        }

    def load_leader_schedule(self) -> Dict[int, str]:
        """Load leader schedule as {slot: leader}."""
        path = self.dataset_dir / "leader_schedule.parquet"
        df = pd.read_parquet(path)
        return {
            int(row["slot"]): str(row["leader"])
            for _, row in df.iterrows()
        }

    def get_summary(self) -> Dict[str, Any]:
        """Quick diagnostic summary without loading full data."""
        l0_meta = pq.read_metadata(self.dataset_dir / "l0_records.parquet")
        vote_meta = pq.read_metadata(self.dataset_dir / "vote_txs.parquet")
        stake_meta = pq.read_metadata(self.dataset_dir / "stake_snapshot.parquet")

        return {
            "dataset_dir": str(self.dataset_dir),
            "l0_records_rows": l0_meta.num_rows,
            "vote_txs_rows": vote_meta.num_rows,
            "stake_snapshot_rows": stake_meta.num_rows,
            "files_present": list(self.EXPECTED_FILES),
        }


# --- Convenience free functions (use these in scripts) ---

def load_l0_layer(
    dataset_dir: str,
    max_slots: Optional[int] = None,
    slot_start: Optional[int] = None,
    slot_end: Optional[int] = None,
) -> Tuple[List[L0Record], Dict[str, int], Dict[int, str]]:
    """One-shot load of the complete L0 layer.

    Returns:
        (l0_records, stake_snapshot, leader_schedule)
    """
    loader = L0LayerLoader(dataset_dir)
    records = loader.load_l0_records(max_slots, slot_start, slot_end)
    stake = loader.load_stake_snapshot()
    leaders = loader.load_leader_schedule()
    return records, stake, leaders