"""SolTwin v9.1 — L0 Extractor
CRITICAL FIX: get_vote_bounds() now uses DuckDB MIN/MAX with corruption filter.
get_first_dense_slot() finds first healthy region for testing.
"""

import logging
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import duckdb

from src.core.models import L0Record, VoteTx

logger = logging.getLogger(__name__)

# Solana realistic slot bounds for data quality filtering
# Mainnet launched ~March 2020 at slot 0
# As of mid-2026, slots are ~430M-500M range
# Anything >1B or <0 is corrupted data
REALISTIC_MIN_SLOT = 0
REALISTIC_MAX_SLOT = 1_000_000_000


class L0Extractor:
    """Extracts L0 records from Parquet files."""

    def __init__(
        self,
        votes_path: Optional[Path] = None,
        blocks_path: Optional[Path] = None,
        validators_path: Optional[Path] = None,
    ):
        self._votes_path = votes_path or Path("/mnt/d/solana-data/clean/votes_valid.parquet")
        self._blocks_path = blocks_path or Path("/mnt/d/solana-data/clean/blocks_fixed.parquet")
        self._validators_path = validators_path or Path("/mnt/d/solana-data/clean/validators.parquet")

        self._vote_min: Optional[int] = None
        self._vote_max: Optional[int] = None
        self._stake_map: Dict[str, int] = {}
        self._identity_to_vote_account: Dict[str, str] = {}
        self._hash_to_slot: Dict[str, int] = {}
        self._slot_to_block: Dict[int, Dict] = {}
        self._epoch_map: Dict[int, int] = {}
        self._total_stake: int = 0
        self._total_validators: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_vote_bounds(self) -> Tuple[int, int]:
        """Get execution slot range from votes_valid.parquet.
        
        CRITICAL FIX: Filters corrupted/outlier slots (>1B is impossible).
        Uses DuckDB MIN/MAX for accuracy (PyArrow batch sampling is unreliable).
        """
        if not self._votes_path.exists():
            return (0, 0)

        conn = duckdb.connect()
        try:
            # Raw bounds for diagnostics
            raw = conn.execute(f"""
                SELECT 
                    MIN(slot) as raw_min,
                    MAX(slot) as raw_max,
                    COUNT(*) as total_rows,
                    COUNT(DISTINCT slot) as unique_slots
                FROM read_parquet('{self._votes_path}')
                WHERE slot IS NOT NULL
            """).fetchone()

            raw_min, raw_max, total_rows, unique_slots = raw
            logger.info(
                "Raw vote bounds: %s - %s (rows=%s, unique_slots=%s)",
                raw_min, raw_max, total_rows, unique_slots
            )

            # Clean bounds with corruption filter
            result = conn.execute(f"""
                SELECT 
                    MIN(slot) as clean_min,
                    MAX(slot) as clean_max
                FROM read_parquet('{self._votes_path}')
                WHERE slot IS NOT NULL
                  AND slot > {REALISTIC_MIN_SLOT}
                  AND slot <= {REALISTIC_MAX_SLOT}
            """).fetchone()

            clean_min, clean_max = result

            if clean_min is None:
                logger.warning("No valid slots found after filtering")
                return (0, 0)

            logger.info(
                "Clean vote bounds (execution slot): %s - %s",
                clean_min, clean_max
            )
            return (int(clean_min), int(clean_max))

        finally:
            conn.close()

    def get_first_dense_slot(self, min_votes: int = 500) -> Optional[int]:
        """Find first slot with dense vote activity.
        
        CRITICAL FIX: Tests should use this instead of get_vote_bounds()[0]
        because the global minimum may be a sparse outlier (e.g., slot 436
        with 1 vote, while real data starts at 430M+).
        """
        if not self._votes_path.exists():
            return None

        conn = duckdb.connect()
        try:
            result = conn.execute(f"""
                SELECT slot, COUNT(*) as vote_count
                FROM read_parquet('{self._votes_path}')
                WHERE slot IS NOT NULL
                  AND slot > {REALISTIC_MIN_SLOT}
                  AND slot <= {REALISTIC_MAX_SLOT}
                GROUP BY slot
                HAVING COUNT(*) >= {min_votes}
                ORDER BY slot
                LIMIT 1
            """).fetchone()

            if result:
                slot, count = result
                logger.info(
                    "First dense slot: %s with %s votes",
                    slot, count
                )
                return int(slot)

            logger.warning("No dense slots found with >= %s votes", min_votes)
            return None

        finally:
            conn.close()

    def get_stake_map(self) -> Dict[str, int]:
        """Return identity -> stake mapping."""
        self._build_stake_map()
        return dict(self._stake_map)

    def get_total_stake(self) -> int:
        """Return total active stake."""
        self._build_stake_map()
        return self._total_stake

    def get_total_validators(self) -> int:
        """Return total validator count."""
        self._build_stake_map()
        return self._total_validators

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

        logger.info("Request: start={:,}, end={:,}".format(start_slot or 0, end_slot or 0))
        logger.info("Using range: {:,} - {:,}".format(min_slot, max_slot))

        self._build_stake_map()
        self._build_block_indices()
        self._build_epoch_map()

        # Phase 1: Index votes by execution slot
        logger.info("Phase 1: Indexing votes by execution slot...")
        vote_index: Dict[int, List[VoteTx]] = {}
        total_votes = 0

        for row in self._stream_deduped_votes(min_slot, max_slot):
            exec_slot = row["slot"]
            voted_for = row["vote_slot"]
            identity = row["voter_identity"]

            stake = self._stake_map.get(identity, 0)

            vote_tx = VoteTx(
                voter_identity=identity,
                vote_account=row["vote_account"],
                vote_slots=(voted_for,),
                vote_hash=row["vote_hash"],
                stake=stake,
                latency_ms=row["latency_ms"],
                confirmation_status=row["confirmation_status"],
            )

            if exec_slot not in vote_index:
                vote_index[exec_slot] = []
            vote_index[exec_slot].append(vote_tx)
            total_votes += 1

        logger.info("Vote index: {:,} votes across {:,} execution slots".format(
            total_votes, len(vote_index)))

        # Phase 2: Stream slots and merge with votes
        logger.info("Phase 2: Streaming slots and merging with votes...")
        chunk: List[L0Record] = []
        total_slots = 0

        for slot in range(min_slot, max_slot + 1):
            block_info = self._slot_to_block.get(slot, {})
            vote_txs = vote_index.get(slot, [])

            # THREE-STATE BLOCK STATUS (protocol-faithful)
            has_block_record = slot in self._slot_to_block
            
            if has_block_record:
                blockhash = block_info.get("blockhash", "")
                block_known = True
                is_empty = blockhash is None or blockhash == ""
            else:
                # Collector gap — block record missing, but votes may exist
                blockhash = ""
                block_known = False
                # Empty ONLY if no votes AND no block; votes mean slot is active
                is_empty = len(vote_txs) == 0
            has_block_record = slot in self._slot_to_block

            l0 = L0Record(
                slot=slot,
                blockhash=blockhash,
                parent_slot=self._hash_to_slot.get(block_info.get("previous_blockhash", ""), 0) if has_block_record else 0,
                block_time=0,
                leader=block_info.get("leader", "") if has_block_record else "",
                tx_count=block_info.get("tx_count", 0) if has_block_record else 0,
                is_empty=is_empty,
                block_known=has_block_record,   # NEW
                vote_txs=tuple(vote_txs),
            )

            chunk.append(l0)
            total_slots += 1

            if len(chunk) >= chunk_size:
                yield chunk
                chunk = []

        if chunk:
            yield chunk

        logger.info("Extraction complete: {:,} slots, {:,} votes".format(total_slots, total_votes))

    def close(self) -> None:
        """Cleanup."""
        self._stake_map.clear()
        self._hash_to_slot.clear()
        self._slot_to_block.clear()
        self._epoch_map.clear()
        logger.info("L0Extractor closed")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_stake_map(self) -> None:
        """Build stake map: identity_pubkey -> activated_stake."""
        if self._stake_map:
            return

        logger.info("Building stake_map from validators.parquet")
        conn = duckdb.connect()

        result = conn.execute(f"""
            SELECT 
                vote_account,
                identity_pubkey,
                epoch,
                MAX(activated_stake) as stake
            FROM read_parquet('{self._validators_path}')
            WHERE activated_stake > 0
            GROUP BY vote_account, identity_pubkey, epoch
            ORDER BY epoch DESC
        """)

        count = 0
        for batch in result.fetch_record_batch(10_000):
            for row in batch.to_pylist():
                identity = str(row["identity_pubkey"] or "")
                vote_account = str(row["vote_account"] or "")
                stake = int(row["stake"] or 0)

                if identity and stake > 0:
                    self._stake_map[identity] = max(self._stake_map.get(identity, 0), stake)
                    self._identity_to_vote_account[identity] = vote_account
                    count += 1

        conn.close()

        self._total_stake = sum(self._stake_map.values())
        self._total_validators = len(self._stake_map)

        logger.info("stake_map: {:,} validators (deduplicated by identity), total_stake={:,}".format(
            len(self._stake_map), self._total_stake))

    def _build_epoch_map(self) -> None:
        """Build slot -> epoch mapping from validators.parquet."""
        if self._epoch_map:
            return

        logger.info("Building epoch_map from validators.parquet")
        conn = duckdb.connect()

        result = conn.execute(f"""
            SELECT DISTINCT slot, epoch
            FROM read_parquet('{self._validators_path}')
            WHERE slot IS NOT NULL AND epoch IS NOT NULL
            ORDER BY slot
        """)

        for batch in result.fetch_record_batch(10_000):
            for row in batch.to_pylist():
                slot = int(row["slot"] or 0)
                epoch = int(row["epoch"] or 0)
                if slot > 0:
                    self._epoch_map[slot] = epoch

        conn.close()
        logger.info("epoch_map: {:,} slot->epoch mappings".format(len(self._epoch_map)))

    def _build_block_indices(self) -> None:
        """Build hash_to_slot and slot_to_block indices."""
        if self._hash_to_slot:
            return

        logger.info("Building hash_to_slot from blocks.parquet")
        conn = duckdb.connect()

        result = conn.execute(f"""
            SELECT DISTINCT slot, blockhash, previous_blockhash, tx_count, leader
            FROM read_parquet('{self._blocks_path}')
            ORDER BY slot
        """)


        count = 0
        for batch in result.fetch_record_batch(10_000):
            for row in batch.to_pylist():
                slot = int(row["slot"] or 0)
                blockhash = str(row["blockhash"] or "")
                prev_hash = str(row["previous_blockhash"] or "")
                tx_count = int(row["tx_count"] or 0)
                leader = str(row["leader"] or "")

                if blockhash:
                    self._hash_to_slot[blockhash] = slot
                if slot > 0:
                    self._slot_to_block[slot] = {
                        "blockhash": blockhash,
                        "previous_blockhash": prev_hash,
                        "tx_count": tx_count,
                        "leader": leader,
                    }
                count += 1

        conn.close()
        logger.info("hash_to_slot: {:,} blocks".format(len(self._hash_to_slot)))
        logger.info("slot_to_block: {:,} blocks".format(len(self._slot_to_block)))

    def _stream_deduped_votes(
        self, min_slot: int, max_slot: int
    ) -> Iterator[Dict]:
        """Stream deduplicated votes by EXECUTION slot."""
        conn = duckdb.connect()

        query = f"""
            SELECT slot, vote_slot, voter_identity, vote_account, vote_hash, latency_ms, confirmation_status
            FROM (
                SELECT *,
                    ROW_NUMBER() OVER (
                        PARTITION BY slot, voter_identity
                        ORDER BY slot DESC
                    ) as rn
                FROM read_parquet('{self._votes_path}')
                WHERE slot >= ? AND slot <= ?
            )
            WHERE rn = 1
            ORDER BY slot
        """

        result = conn.execute(query, (min_slot, max_slot))
        for batch in result.fetch_record_batch(10_000):
            for row in batch.to_pylist():
                yield {
                    "slot": int(row["slot"]),
                    "vote_slot": int(row["vote_slot"] or 0),
                    "voter_identity": str(row["voter_identity"] or ""),
                    "vote_account": str(row["vote_account"] or ""),
                    "vote_hash": str(row["vote_hash"] or ""),
                    "latency_ms": int(row["latency_ms"] or 0),
                    "confirmation_status": str(row["confirmation_status"] or ""),
                }

        conn.close()

    def _get_epoch_for_slot(self, slot: int) -> int:
        """Get epoch for slot, with fallback calculation.
        
        CRITICAL FIX: If validators.parquet has limited epochs,
        derive from slot using Solana's ~432000 slots/epoch.
        """
        if slot in self._epoch_map:
            return self._epoch_map[slot]
        
        # Fallback: Solana epoch calculation
        EPOCH_SLOTS = 432_000
        derived_epoch = slot // EPOCH_SLOTS
        
        logger.debug(
            "Epoch not in epoch_map for slot %s, derived: %s",
            slot, derived_epoch
        )
        return derived_epoch