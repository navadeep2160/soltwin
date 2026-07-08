"""
SolTwin v8.1 — Raw Feature Store
DuckDB persistence for L0/L1 records with append-only semantics.
"""

import logging
from pathlib import Path
from typing import Iterator, List, Optional

import duckdb
import pandas as pd

from src.core.models import L0Record
from src.utils.config_loader import get_config

logger = logging.getLogger(__name__)


class RawStore:
    """DuckDB-backed storage for raw and processed features."""

    def __init__(self, db_path: Optional[Path] = None):
        self.config = get_config()
        self.db_path = db_path or Path(self.config.data.raw_feature_store) / "features.duckdb"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[duckdb.DuckDBPyConnection] = None

    def _connect(self) -> duckdb.DuckDBPyConnection:
        """Lazy connection."""
        if self._conn is None:
            self._conn = duckdb.connect(str(self.db_path))
            self._init_schema()
        return self._conn

    def _init_schema(self) -> None:
        """Create tables if not exist."""
        conn = self._conn
        conn.execute("""
            CREATE TABLE IF NOT EXISTS l0_records (
                slot BIGINT PRIMARY KEY,
                blockhash VARCHAR,
                parent_slot BIGINT,
                block_time BIGINT,
                leader VARCHAR,
                tx_count BIGINT,
                vote_count BIGINT,
                vote_txs JSON,
                ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS ingestion_log (
                batch_id UUID DEFAULT gen_random_uuid(),
                start_slot BIGINT,
                end_slot BIGINT,
                record_count BIGINT,
                source_files JSON,
                ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        logger.info("Schema initialized")

    def write_l0_chunk(self, records: List[L0Record]) -> int:
        """Write chunk of L0Records to DuckDB. Upsert on slot."""
        if not records:
            return 0

        df = pd.DataFrame([
            {
                "slot": r.slot,
                "blockhash": r.blockhash,
                "parent_slot": r.parent_slot,
                "block_time": r.block_time,
                "leader": r.leader,
                "tx_count": r.tx_count,
                "vote_count": len(r.vote_txs),
                "vote_txs": r.vote_txs,
            }
            for r in records
        ])

        conn = self._connect()
        conn.register("df", df)

        # Upsert: delete existing slots, insert new
        slots = tuple(df["slot"].tolist()) if len(df) > 1 else (df["slot"].iloc[0],)
        if len(df) == 1:
            conn.execute(f"DELETE FROM l0_records WHERE slot = {slots[0]}")
        else:
            conn.execute(f"DELETE FROM l0_records WHERE slot IN {slots}")

        conn.execute("INSERT INTO l0_records SELECT * FROM df")
        conn.commit()

        logger.debug(f"Wrote {len(df)} L0 records")
        return len(df)

    def ingest_l0_stream(
        self,
        record_stream: Iterator[List[L0Record]],
        source_files: Optional[List[str]] = None,
    ) -> dict:
        """
        Ingest stream of L0 record chunks.
        Returns ingestion metadata.
        """
        total = 0
        min_slot = None
        max_slot = None

        for chunk in record_stream:
            if not chunk:
                continue
            self.write_l0_chunk(chunk)
            total += len(chunk)
            chunk_slots = [r.slot for r in chunk]
            if min_slot is None:
                min_slot = min(chunk_slots)
            min_slot = min(min_slot, min(chunk_slots))
            max_slot = max(max_slot, max(chunk_slots)) if max_slot else max(chunk_slots)

        # Log ingestion
        conn = self._connect()
        conn.execute("""
            INSERT INTO ingestion_log (start_slot, end_slot, record_count, source_files)
            VALUES (?, ?, ?, ?)
        """, (min_slot, max_slot, total, str(source_files or [])))
        conn.commit()

        logger.info(f"Ingested {total} L0 records (slots {min_slot}-{max_slot})")
        return {
            "records": total,
            "start_slot": min_slot,
            "end_slot": max_slot,
        }

    def read_l0_range(self, start_slot: int, end_slot: int) -> pd.DataFrame:
        """Read L0 records for slot range."""
        conn = self._connect()
        return conn.execute("""
            SELECT * FROM l0_records
            WHERE slot >= ? AND slot <= ?
            ORDER BY slot
        """, (start_slot, end_slot)).fetchdf()

    def get_stats(self) -> dict:
        """Return store statistics."""
        conn = self._connect()
        count = conn.execute("SELECT COUNT(*) FROM l0_records").fetchone()[0]
        slot_range = conn.execute("""
            SELECT MIN(slot), MAX(slot) FROM l0_records
        """).fetchone()
        return {
            "total_records": count,
            "min_slot": slot_range[0],
            "max_slot": slot_range[1],
        }

    def close(self) -> None:
        """Close connection."""
        if self._conn:
            self._conn.close()
            self._conn = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()