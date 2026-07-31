"""
SolTwin v9.1 — L0 Extractor v2 (Full Upgrade)

CRITICAL FIXES:
1. Real vote latency: collection_timestamp - block_time (not hardcoded 0)
2. Correct stake mapping: vote_account_pubkey -> stake (not validator_identity -> stake)
3. Skip rate join: loaded from vote_accounts parquet
4. Vote slot vs execution slot: vote_slot field added (proxy: execution_slot - 1)
5. Alpenglow adapter interface for future migration
6. Deduplication by vote_account_pubkey (not validator_identity which is often empty)

DATA SOURCES EXPECTED:
- votes/*.parquet: slot, vote_account_pubkey, validator_identity, vote_hash,
                   latency_ms, confirmation_status, collection_timestamp
- blocks/*.parquet: slot, blockhash, parent_slot, block_time, tx_count, leader
- vote_accounts/*.parquet: vote_account_pubkey OR node_pubkey, validator_identity, 
                           activatedStake OR self_stake OR delegated_stake, skip_rate OR vote_success_rate
- validators/*.parquet: slot, epoch, geo data
- epochs/*.parquet: start_slot, epoch_number
"""

import logging
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
from datetime import datetime

import duckdb

from src.core.models import L0Record, VoteTx

logger = logging.getLogger(__name__)

REALISTIC_MIN_SLOT = 0
REALISTIC_MAX_SLOT = 1_000_000_000


class VoteSourceAdapter:
    """Adapter for TowerBFT vs Alpenglow vote sources."""
    TOWER_BFT = "tower_bft"
    ALPENGLOW = "alpenglow"

    def __init__(self, source_type: str = TOWER_BFT):
        self.source_type = source_type

    def get_latency_field(self) -> str:
        if self.source_type == self.ALPENGLOW:
            return "certificate_delay_ms"
        return "latency_ms"

    def get_participation_from_data(self, data: dict) -> float:
        if self.source_type == self.ALPENGLOW:
            total = data.get("total_stake", 1)
            participating = data.get("participation_stake", 0)
            return participating / total if total > 0 else 0.0
        return data.get("validator_participation", 0.0)


class L0Extractor:
    """Extracts L0 records from Parquet files with corrected mappings."""

    def __init__(
        self,
        votes_path: Optional[Path] = None,
        blocks_path: Optional[Path] = None,
        validators_path: Optional[Path] = None,
        vote_accounts_path: Optional[Path] = None,
        epochs_path: Optional[Path] = None,
        use_paths_yaml: bool = True,
        vote_source: str = VoteSourceAdapter.TOWER_BFT,
    ):
        self._vote_source = VoteSourceAdapter(vote_source)

        if use_paths_yaml:
            from src.config.paths_loader import paths, get_parquet_glob
            p = paths()["raw_data"]
            self._votes_path = votes_path or get_parquet_glob(p["votes"])
            self._blocks_path = blocks_path or get_parquet_glob(p["blocks"])
            self._validators_path = validators_path or get_parquet_glob(p["validators"])
            self._vote_accounts_path = vote_accounts_path or get_parquet_glob(p["vote_accounts"])
            self._epochs_path = epochs_path or get_parquet_glob(p["epochs"])
        else:
            self._votes_path = votes_path or Path("/mnt/d/soltwin-data/raw/votes/*.parquet")
            self._blocks_path = blocks_path or Path("/mnt/d/soltwin-data/raw/blocks/*.parquet")
            self._validators_path = validators_path or Path("/mnt/d/soltwin-data/raw/validators/*.parquet")
            self._vote_accounts_path = vote_accounts_path or Path("/mnt/d/soltwin-data/raw/vote_accounts/*.parquet")
            self._epochs_path = epochs_path or Path("/mnt/d/soltwin-data/raw/epochs/*.parquet")

        # Indices
        self._vote_account_to_identity: Dict[str, str] = {}
        self._vote_account_to_stake: Dict[str, int] = {}
        self._vote_account_to_skip_rate: Dict[str, float] = {}
        self._slot_to_block_time: Dict[int, int] = {}
        self._slot_to_block: Dict[int, Dict] = {}
        self._epoch_map: Dict[int, int] = {}
        self._total_validators: int = 0
        self._total_network_stake: int = 0

    def _path_exists(self, path) -> bool:
        if isinstance(path, str):
            d = Path(path.split("*.parquet")[0])
            return d.exists() and any(d.glob("*.parquet"))
        # Path object with glob pattern
        path_str = str(path)
        if "*.parquet" in path_str:
            d = Path(path_str.split("*.parquet")[0])
            return d.exists() and any(d.glob("*.parquet"))
        return path.exists()

    def _build_vote_account_indices(self) -> None:
        """Build vote_account_pubkey -> {identity, stake, skip_rate}."""
        if self._vote_account_to_identity:
            return

        logger.info("L0 v2: Building vote_account indices from vote_accounts...")
        conn = duckdb.connect()
        try:
            result = conn.execute(f"""
                SELECT
                    COALESCE(vote_account_pubkey, node_pubkey, '') as vote_account,
                    validator_identity,
                    COALESCE(delegated_stake, 0) as stake,
                    COALESCE(skip_rate, vote_success_rate, 0.0) as skip_rate
                FROM read_parquet(\'{self._vote_accounts_path}\')
                WHERE COALESCE(vote_account_pubkey, node_pubkey, '') != ''
            """)

            for batch in result.fetch_record_batch(10_000):
                for row in batch.to_pylist():
                    va = str(row.get("vote_account") or "").strip()
                    identity = str(row.get("validator_identity") or "").strip()
                    stake = int(row.get("stake") or 0)
                    skip = float(row.get("skip_rate") or 0.0)
                    if va:
                        self._vote_account_to_identity[va] = identity
                        self._vote_account_to_stake[va] = stake
                        self._vote_account_to_skip_rate[va] = skip

            self._total_validators = len(self._vote_account_to_identity)
            self._total_network_stake = sum(self._vote_account_to_stake.values())

            logger.info(
                "vote_account indices: %s accounts, total_stake=%s",
                len(self._vote_account_to_identity),
                self._total_network_stake,
            )
        except Exception as e:
            logger.warning("vote_accounts build failed: %s", e)
        finally:
            conn.close()

    def _build_block_time_index(self) -> None:
        """Build slot -> block_time (unix seconds) from blocks."""
        if self._slot_to_block_time:
            return

        logger.info("L0 v2: Building block_time index...")
        conn = duckdb.connect()
        try:
            result = conn.execute(f"""
                SELECT DISTINCT slot, block_time
                FROM read_parquet(\'{self._blocks_path}\', union_by_name=True)
                WHERE slot IS NOT NULL AND block_time IS NOT NULL
            """)
            for batch in result.fetch_record_batch(10_000):
                for row in batch.to_pylist():
                    slot = int(row.get("slot") or 0)
                    bt = row.get("block_time")
                    if slot and bt is not None:
                        self._slot_to_block_time[slot] = int(bt)
            logger.info("block_time index: %s slots", len(self._slot_to_block_time))
        except Exception as e:
            logger.warning("block_time build failed: %s", e)
        finally:
            conn.close()

    def _compute_latency(self, row: dict) -> float:
        """Compute vote latency in ms: vote_arrival - block_time_of_voted_slot."""
        exec_slot = int(row.get("slot", 0))
        collection_ts = str(row.get("collection_timestamp") or "")

        if not collection_ts or exec_slot == 0:
            return 0.0

        voted_slot = exec_slot - 1
        block_time = self._slot_to_block_time.get(voted_slot)
        if block_time is None:
            block_time = self._slot_to_block_time.get(exec_slot)
        if block_time is None:
            return 0.0

        try:
            if collection_ts.endswith("Z"):
                collection_ts = collection_ts[:-1] + "+00:00"
            vote_dt = datetime.fromisoformat(collection_ts)
            vote_ts_ms = vote_dt.timestamp() * 1000.0
            block_time_ms = block_time * 1000.0
            latency = vote_ts_ms - block_time_ms
            return max(0.0, latency)
        except Exception:
            return 0.0

    def get_total_validators(self) -> int:
        self._build_vote_account_indices()
        return self._total_validators

    def get_total_network_stake(self) -> int:
        self._build_vote_account_indices()
        return self._total_network_stake

    def get_vote_bounds(self) -> Tuple[int, int]:
        if not self._path_exists(self._votes_path):
            return (0, 0)
        conn = duckdb.connect()
        try:
            result = conn.execute(f"""
                SELECT MIN(slot) as clean_min, MAX(slot) as clean_max
                FROM read_parquet(\'{self._votes_path}\')
                WHERE slot IS NOT NULL
                  AND slot > {REALISTIC_MIN_SLOT}
                  AND slot <= {REALISTIC_MAX_SLOT}
            """).fetchone()
            clean_min, clean_max = result
            if clean_min is None:
                return (0, 0)
            return (int(clean_min), int(clean_max))
        finally:
            conn.close()

    def _build_block_indices(self) -> None:
        if self._slot_to_block:
            return
        logger.info("L0 v2: Building block indices...")
        conn = duckdb.connect()
        try:
            result = conn.execute(f"""
                SELECT DISTINCT
                    slot,
                    blockhash,
                    parent_slot,
                    tx_count,
                    leader,
                    block_time
                FROM read_parquet(\'{self._blocks_path}\', union_by_name=True)
                WHERE slot IS NOT NULL
                ORDER BY slot
            """)
            for batch in result.fetch_record_batch(10_000):
                for row in batch.to_pylist():
                    slot = int(row.get("slot", 0) or 0)
                    blockhash = str(row.get("blockhash", "") or "")
                    tx_count = int(row.get("tx_count", 0) or 0)
                    leader = str(row.get("leader", "") or "")
                    parent_slot = row.get("parent_slot")
                    parent_slot = int(parent_slot) if parent_slot is not None else 0
                    block_time = row.get("block_time")
                    block_time = int(block_time) if block_time is not None else 0

                    if slot > 0:
                        self._slot_to_block[slot] = {
                            "blockhash": blockhash,
                            "parent_slot": parent_slot,
                            "tx_count": tx_count,
                            "leader": leader,
                            "block_time": block_time,
                        }
            logger.info("slot_to_block: %s blocks", len(self._slot_to_block))
        except Exception as e:
            logger.warning("block indices failed: %s", e)
        finally:
            conn.close()

    def _build_epoch_map(self) -> None:
        if self._epoch_map:
            return
        logger.info("L0 v2: Building epoch_map...")
        conn = duckdb.connect()
        try:
            result = conn.execute(f"""
                SELECT DISTINCT start_slot, epoch_number
                FROM read_parquet(\'{self._epochs_path}\')
                WHERE start_slot IS NOT NULL AND epoch_number IS NOT NULL
                ORDER BY start_slot
            """)
            for batch in result.fetch_record_batch(10_000):
                for row in batch.to_pylist():
                    slot = int(row.get("start_slot") or 0)
                    epoch = int(row.get("epoch_number") or 0)
                    if slot > 0:
                        self._epoch_map[slot] = epoch
            logger.info("epoch_map: %s mappings", len(self._epoch_map))
        except Exception as e:
            logger.warning("epoch_map failed: %s", e)
        finally:
            conn.close()

    def _stream_deduped_votes(
        self, min_slot: int, max_slot: int
    ) -> Iterator[Dict]:
        """Stream votes deduped by (slot, vote_account_pubkey)."""
        self._build_vote_account_indices()
        self._build_block_time_index()

        conn = duckdb.connect()
        query = f"""
            SELECT
                slot,
                vote_account_pubkey,
                vote_hash,
                confirmation_status,
                collection_timestamp
            FROM (
                SELECT *,
                    ROW_NUMBER() OVER (
                        PARTITION BY slot, vote_account_pubkey
                        ORDER BY collection_timestamp DESC
                    ) as rn
                FROM read_parquet(\'{self._votes_path}\')
                WHERE slot >= ? AND slot <= ?
            )
            WHERE rn = 1
            ORDER BY slot
        """
        result = conn.execute(query, (min_slot, max_slot))
        for batch in result.fetch_record_batch(10_000):
            for row in batch.to_pylist():
                vote_account = str(row.get("vote_account_pubkey") or "").strip()
                if not vote_account:
                    continue

                identity = self._vote_account_to_identity.get(vote_account, "")
                stake = self._vote_account_to_stake.get(vote_account, 0)
                skip_rate = self._vote_account_to_skip_rate.get(vote_account, 0.0)
                latency = self._compute_latency(row)
                exec_slot = int(row.get("slot", 0))

                yield {
                    "slot": exec_slot,
                    "vote_slot": exec_slot - 1,
                    "voter_identity": identity,
                    "vote_account": vote_account,
                    "vote_hash": str(row.get("vote_hash") or ""),
                    "latency_ms": latency,
                    "confirmation_status": str(row.get("confirmation_status") or ""),
                    "skip_rate": skip_rate,
                    "stake": stake,
                }
        conn.close()

    def extract_slot_range(
        self,
        start_slot: Optional[int] = None,
        end_slot: Optional[int] = None,
        chunk_size: int = 50,
    ) -> Iterator[List[L0Record]]:
        """Extract L0 records for a slot range."""
        vote_min, vote_max = self.get_vote_bounds()
        min_slot = start_slot if start_slot is not None else vote_min
        max_slot = end_slot if end_slot is not None else vote_max
        if min_slot < vote_min:
            min_slot = vote_min
        if max_slot > vote_max:
            max_slot = vote_max

        logger.info("L0 v2 extract: %s - %s", min_slot, max_slot)
        self._build_block_indices()
        self._build_epoch_map()

        vote_index: Dict[int, List[VoteTx]] = {}
        total_votes = 0
        for row in self._stream_deduped_votes(min_slot, max_slot):
            exec_slot = row["slot"]
            vote_tx = VoteTx(
                voter_identity=row["voter_identity"],
                vote_account=row["vote_account"],
                vote_slots=(row["vote_slot"],),
                vote_hash=row["vote_hash"],
                stake=row["stake"],
                latency_ms=row["latency_ms"],
                confirmation_status=row["confirmation_status"],
                skip_rate=row["skip_rate"],
                vote_slot=row["vote_slot"],
            )
            vote_index.setdefault(exec_slot, []).append(vote_tx)
            total_votes += 1

        logger.info("Vote index: %s votes across %s slots", total_votes, len(vote_index))

        chunk: List[L0Record] = []
        total_slots = 0
        for slot in range(min_slot, max_slot + 1):
            block_info = self._slot_to_block.get(slot, {})
            vote_txs = vote_index.get(slot, [])
            has_block = slot in self._slot_to_block

            if has_block:
                blockhash = block_info.get("blockhash", "")
                is_empty = (blockhash is None or blockhash == "") and len(vote_txs) == 0
            else:
                blockhash = ""
                is_empty = len(vote_txs) == 0

            l0 = L0Record(
                slot=slot,
                blockhash=blockhash,
                parent_slot=block_info.get("parent_slot", 0) if has_block else 0,
                block_time=block_info.get("block_time", 0) if has_block else 0,
                leader=block_info.get("leader", "") if has_block else "",
                tx_count=block_info.get("tx_count", 0) if has_block else 0,
                is_empty=is_empty,
                block_known=has_block,
                vote_txs=tuple(vote_txs),
            )
            chunk.append(l0)
            total_slots += 1
            if len(chunk) >= chunk_size:
                yield chunk
                chunk = []

        if chunk:
            yield chunk

        logger.info("Extraction complete: %s slots, %s votes", total_slots, total_votes)

    def extract_slot_list(
        self, slot_list: list, chunk_size: int = 50
    ) -> Iterator[List[L0Record]]:
        if not slot_list:
            return
        self._build_block_indices()
        self._build_epoch_map()

        vote_index: Dict[int, List[VoteTx]] = {}
        total_votes = 0
        min_slot = min(slot_list)
        max_slot = max(slot_list)

        for row in self._stream_deduped_votes(min_slot, max_slot):
            exec_slot = row["slot"]
            if exec_slot not in slot_list:
                continue
            vote_tx = VoteTx(
                voter_identity=row["voter_identity"],
                vote_account=row["vote_account"],
                vote_slots=(row["vote_slot"],),
                vote_hash=row["vote_hash"],
                stake=row["stake"],
                latency_ms=row["latency_ms"],
                confirmation_status=row["confirmation_status"],
                skip_rate=row["skip_rate"],
                vote_slot=row["vote_slot"],
            )
            vote_index.setdefault(exec_slot, []).append(vote_tx)
            total_votes += 1

        chunk: List[L0Record] = []
        for slot in sorted(slot_list):
            block_info = self._slot_to_block.get(slot, {})
            vote_txs = vote_index.get(slot, [])
            has_block = slot in self._slot_to_block

            if has_block:
                blockhash = block_info.get("blockhash", "")
                is_empty = (blockhash is None or blockhash == "") and len(vote_txs) == 0
            else:
                blockhash = ""
                is_empty = len(vote_txs) == 0

            l0 = L0Record(
                slot=slot,
                blockhash=blockhash,
                parent_slot=block_info.get("parent_slot", 0) if has_block else 0,
                block_time=block_info.get("block_time", 0) if has_block else 0,
                leader=block_info.get("leader", "") if has_block else "",
                tx_count=block_info.get("tx_count", 0) if has_block else 0,
                is_empty=is_empty,
                block_known=has_block,
                vote_txs=tuple(vote_txs),
            )
            chunk.append(l0)
            if len(chunk) >= chunk_size:
                yield chunk
                chunk = []

        if chunk:
            yield chunk

    def close(self) -> None:
        self._vote_account_to_identity.clear()
        self._vote_account_to_stake.clear()
        self._vote_account_to_skip_rate.clear()
        self._slot_to_block_time.clear()
        self._slot_to_block.clear()
        self._epoch_map.clear()
        logger.info("L0Extractor v2 closed")