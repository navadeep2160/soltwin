"""SolTwin v9.1 — L2 Slow Engine
Graph enrichment with geo, version, ASN features.
Reviewer: geo_conc and ver_clust are placeholders. Accepted until external data exists.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import duckdb

from src.core.models import L2Record

logger = logging.getLogger(__name__)


class L2SlowEngine:
    """Enriches L2 records with external features."""

    def __init__(
        self,
        slot_features_path: Optional[Path] = None,
        validator_features_path: Optional[Path] = None,
        asn_features_path: Optional[Path] = None,
    ):
        self._slot_features_path = slot_features_path or Path(
            "/mnt/d/solana-data/features/features/slot_features.parquet"
        )
        self._validator_features_path = validator_features_path or Path(
            "/mnt/d/solana-data/features/features/validator_features.parquet"
        )
        self._asn_features_path = asn_features_path or Path(
            "/mnt/d/solana-data/features/features/asn_features.parquet"
        )

        self._slot_features: Dict[int, Dict] = {}
        self._validator_features: Dict[str, Dict] = {}
        self._asn_features: Dict[str, Dict] = {}
        self._loaded = False

    def load(self) -> None:
        """Load external feature files."""
        if self._loaded:
            return

        self._load_slot_features()
        self._load_validator_features()
        self._load_asn_features()
        self._loaded = True

    def _load_slot_features(self) -> None:
        if not self._slot_features_path.exists():
            logger.warning("slot_features not found: %s", self._slot_features_path)
            return

        conn = duckdb.connect()
        result = conn.execute(f"""
            SELECT slot, tx_count, leader, block_time, is_empty
            FROM read_parquet('{self._slot_features_path}')
        """)

        count = 0
        for batch in result.fetch_record_batch(10_000):
            for row in batch.to_pylist():
                slot = int(row["slot"] or 0)
                self._slot_features[slot] = {
                    "tx_count": int(row["tx_count"] or 0),
                    "leader": str(row["leader"] or ""),
                    "block_time": int(row["block_time"] or 0),
                    "is_empty": bool(row["is_empty"]),
                }
                count += 1

        conn.close()
        logger.info("Loaded slot features: %s rows", count)

    def _load_validator_features(self) -> None:
        if not self._validator_features_path.exists():
            logger.warning("validator_features not found: %s", self._validator_features_path)
            return

        conn = duckdb.connect()
        result = conn.execute(f"""
            SELECT identity_pubkey, vote_account, activated_stake, stake_percentage,
                   commission, delinquent, total_votes, slots_voted, votes_per_slot,
                   vote_success_rate, latency_mean, latency_median, latency_std,
                   latency_max, latency_p95, latency_spike_score, vote_gap
            FROM read_parquet('{self._validator_features_path}')
        """)

        count = 0
        for batch in result.fetch_record_batch(10_000):
            for row in batch.to_pylist():
                identity = str(row["identity_pubkey"] or "")
                self._validator_features[identity] = {
                    "vote_account": str(row["vote_account"] or ""),
                    "activated_stake": int(row["activated_stake"] or 0),
                    "stake_percentage": float(row["stake_percentage"] or 0),
                    "delinquent": bool(row["delinquent"]),
                    "vote_success_rate": float(row["vote_success_rate"] or 0),
                    "latency_mean": float(row["latency_mean"] or 0),
                }
                count += 1

        conn.close()
        logger.info("Loaded validator features: %s rows", count)

    def _load_asn_features(self) -> None:
        if not self._asn_features_path.exists():
            logger.warning("asn_features not found: %s", self._asn_features_path)
            return

        conn = duckdb.connect()
        result = conn.execute(f"""
            SELECT asn_id, organization, validator_count, node_sample
            FROM read_parquet('{self._asn_features_path}')
        """)

        count = 0
        for batch in result.fetch_record_batch(10_000):
            for row in batch.to_pylist():
                asn_id = str(row["asn_id"] or "")
                self._asn_features[asn_id] = {
                    "organization": str(row["organization"] or ""),
                    "validator_count": int(row["validator_count"] or 0),
                    "node_sample": str(row["node_sample"] or ""),
                }
                count += 1

        conn.close()
        logger.info("Loaded ASN features: %s rows", count)

    def enrich(self, l2: L2Record) -> L2Record:
        """Enrich L2 record with external features."""
        if not self._loaded:
            self.load()

        # Placeholder enrichments
        # TODO: Implement real geo concentration from validator IP data
        # TODO: Implement real version clustering from validator version data
        return L2Record(
            slot=l2.slot,
            vote_concentration=l2.vote_concentration,
            vote_entropy=l2.vote_entropy,
            fork_entropy=l2.fork_entropy,
            fork_lifetime=l2.fork_lifetime,
            chain_depth=l2.chain_depth,
            dominant_fork_ratio=l2.dominant_fork_ratio,
            validator_influence=l2.validator_influence,
            influence_gini=l2.influence_gini,
            max_influence=l2.max_influence,
            connected_components=l2.connected_components,
            largest_component_ratio=l2.largest_component_ratio,
            graph_density=l2.graph_density,
            average_degree=l2.average_degree,
            geographic_concentration=0.0,
            version_clustering=0.0,
        )

    def enrich_batch(self, l2_records: List[L2Record]) -> List[L2Record]:
        return [self.enrich(l2) for l2 in l2_records]

    def get_epoch_summary(self, l2_records: List[L2Record]) -> Dict:
        """Compute epoch-level summary from ALL L2 records."""
        if not l2_records:
            return {}

        total_slots = len(l2_records)
        empty_slots = sum(1 for r in l2_records if r.empty_slot == 1)
        slots_with_votes = total_slots - empty_slots

        slots_with_forks = sum(
            1 for r in l2_records
            if r.fork_entropy > 0.01
        )

        fork_rate = slots_with_forks / max(slots_with_votes, 1)

        avg_vote_concentration = sum(r.vote_concentration for r in l2_records) / max(total_slots, 1)
        avg_vote_entropy = sum(r.vote_entropy for r in l2_records) / max(total_slots, 1)
        max_chain_depth = max(r.chain_depth for r in l2_records)
        avg_influence_gini = sum(r.influence_gini for r in l2_records) / max(total_slots, 1)

        return {
            "total_slots": total_slots,
            "empty_slots": empty_slots,
            "slots_with_votes": slots_with_votes,
            "slots_with_forks": slots_with_forks,
            "fork_rate": fork_rate,
            "avg_vote_concentration": avg_vote_concentration,
            "avg_vote_entropy": avg_vote_entropy,
            "max_chain_depth": max_chain_depth,
            "avg_influence_gini": avg_influence_gini,
        }

    def reset(self) -> None:
        self._slot_features.clear()
        self._validator_features.clear()
        self._asn_features.clear()
        self._loaded = False
        logger.info("L2SlowEngine reset complete")