"""SolTwin v9.1 — Raw Feature Store
Persist L0/L1/L1-Delta to DuckDB.
Reviewer: Very good. Saves enormous time by caching computations.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import duckdb
import pandas as pd

from src.core.models import L0Record, L1Record
from src.l1.delta import DeltaMetrics

logger = logging.getLogger(__name__)


class RawFeatureStore:
    """Stores L0, L1, and L1-Delta features in DuckDB."""

    def __init__(self, db_path: Path):
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(db_path))
        self._init_tables()

    def _init_tables(self) -> None:
        """Create tables if not exist."""
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS l0_records (
                slot BIGINT PRIMARY KEY,
                blockhash VARCHAR,
                parent_slot BIGINT,
                block_time BIGINT,
                leader VARCHAR,
                tx_count BIGINT,
                is_empty BOOLEAN,
                vote_count BIGINT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS l1_records (
                slot BIGINT PRIMARY KEY,
                vote_count BIGINT,
                fork_count BIGINT,
                empty_slot BIGINT,
                empty_slot_rate DOUBLE,
                vote_to_tx_ratio DOUBLE,
                consecutive_empty BIGINT,
                blockhash VARCHAR,
                parent_slot BIGINT,
                vote_delay_variance DOUBLE,
                validator_participation DOUBLE,
                stake_concentration DOUBLE,
                leader_diversity DOUBLE,
                leader_failure_rate DOUBLE,
                nakamoto_33 BIGINT,
                nakamoto_66 BIGINT,
                stake_gini DOUBLE,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS l1_delta (
                slot BIGINT,
                feature_name VARCHAR,
                value DOUBLE,
                z_score DOUBLE,
                percentile DOUBLE,
                baseline_mean DOUBLE,
                baseline_std DOUBLE,
                is_anomaly BOOLEAN,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (slot, feature_name)
            )
        """)

        logger.info("RawFeatureStore initialized: %s", self._db_path)

    def store_l0(self, records: List[L0Record]) -> None:
        """Store L0 records."""
        if not records:
            return

        data = []
        for r in records:
            data.append({
                "slot": r.slot,
                "blockhash": r.blockhash,
                "parent_slot": r.parent_slot,
                "block_time": r.block_time,
                "leader": r.leader,
                "tx_count": r.tx_count,
                "is_empty": r.is_empty,
                "vote_count": len(r.vote_txs),
            })

        df = pd.DataFrame(data)
        self._conn.execute("""
            INSERT OR REPLACE INTO l0_records
            SELECT * FROM df
        """)
        logger.debug("Stored %s L0 records", len(records))

    def store_l1(self, records: List[L1Record]) -> None:
        """Store L1 records."""
        if not records:
            return

        data = []
        for r in records:
            data.append({
                "slot": r.slot,
                "vote_count": r.vote_count,
                "fork_count": r.fork_count,
                "empty_slot": r.empty_slot,
                "empty_slot_rate": r.empty_slot_rate,
                "vote_to_tx_ratio": r.vote_to_tx_ratio,
                "consecutive_empty": r.consecutive_empty,
                "blockhash": r.blockhash,
                "parent_slot": r.parent_slot,
                "vote_delay_variance": r.vote_delay_variance,
                "validator_participation": r.validator_participation,
                "stake_concentration": r.stake_concentration,
                "leader_diversity": r.leader_diversity,
                "leader_failure_rate": r.leader_failure_rate,
                "nakamoto_33": r.nakamoto_33,
                "nakamoto_66": r.nakamoto_66,
                "stake_gini": r.stake_gini,
            })

        df = pd.DataFrame(data)
        self._conn.execute("""
            INSERT OR REPLACE INTO l1_records
            SELECT * FROM df
        """)
        logger.debug("Stored %s L1 records", len(records))

    def store_delta(self, slot: int, deltas: Dict[str, DeltaMetrics]) -> None:
        """Store L1 delta metrics."""
        if not deltas:
            return

        data = []
        for feature, metric in deltas.items():
            data.append({
                "slot": slot,
                "feature_name": feature,
                "value": metric.value,
                "z_score": metric.z_score,
                "percentile": metric.percentile,
                "baseline_mean": metric.baseline_mean,
                "baseline_std": metric.baseline_std,
                "is_anomaly": metric.is_anomaly,
            })

        df = pd.DataFrame(data)
        self._conn.execute("""
            INSERT OR REPLACE INTO l1_delta
            SELECT * FROM df
        """)
        logger.debug("Stored %s delta metrics for slot %s", len(deltas), slot)

    def query_l1_range(self, start_slot: int, end_slot: int) -> pd.DataFrame:
        """Query L1 records for a slot range."""
        return self._conn.execute("""
            SELECT * FROM l1_records
            WHERE slot >= ? AND slot <= ?
            ORDER BY slot
        """, (start_slot, end_slot)).fetchdf()

    def query_delta_range(self, start_slot: int, end_slot: int) -> pd.DataFrame:
        """Query delta metrics for a slot range."""
        return self._conn.execute("""
            SELECT * FROM l1_delta
            WHERE slot >= ? AND slot <= ?
            ORDER BY slot, feature_name
        """, (start_slot, end_slot)).fetchdf()

    def close(self) -> None:
        self._conn.close()
        logger.info("RawFeatureStore closed")