"""SolTwin v9.1 — Dataset Extractor
Reads L1, L2, Rules, Baselines → produces CanonicalRecord.
Model-agnostic. No ML awareness.
"""

import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import asdict

from src.core.models import L1Record
from src.dataset_builder.baseline_loader import BaselineLoader
from src.dataset_builder.baseline_schema import FeatureBaseline

from .canonical_schema import CanonicalRecord

logger = logging.getLogger(__name__)


class DatasetExtractor:
    """Extract canonical records from L1/L2/Rule outputs.

    Principle: Extract everything. Let downstream choose.
    """

    # Feature names that have baselines (for z-score computation)
    BASELINE_FEATURES = [
        "vote_count", "vote_hash_diversity", "largest_fork_stake_share",
        "validator_participation", "stake_concentration",
        "empty_slot_rate", "vote_to_tx_ratio", "vote_delay_variance",
        "leader_diversity", "leader_failure_rate",
    ]

    def __init__(
        self,
        baseline_loader: Optional[BaselineLoader] = None,
        baseline_id: Optional[str] = None,
    ):
        self.baseline_loader = baseline_loader
        self.baseline_id = baseline_id
        self._baselines: Dict[str, Dict] = {}

        if baseline_loader and baseline_id:
            self._load_baselines()

    def _load_baselines(self) -> None:
        """Load all feature baselines for z-score computation."""
        if not self.baseline_loader or not self.baseline_id:
            return

        self._baselines = self.baseline_loader.load_all_baselines(self.baseline_id)
        logger.info(f"DatasetExtractor: loaded {len(self._baselines)} baselines")

    def extract(
        self,
        l1_record: L1Record,
        stage: str = "S0",
        triggered_rules: Optional[List[str]] = None,
        rule_scores: Optional[Dict[str, float]] = None,
        graph_snapshot_id: Optional[str] = None,
        graph_snapshot_hash: Optional[str] = None,
        node_count: Optional[int] = None,
        edge_count: Optional[int] = None,
        evidence_ids: Optional[List[str]] = None,
        **metadata: str,
    ) -> CanonicalRecord:
        """Extract one CanonicalRecord from all available data."""

        # Compute derived statistics from baselines
        derived = self._compute_derived(l1_record)

        return CanonicalRecord(
            # Identity
            slot=l1_record.slot,
            epoch=metadata.get("epoch"),
            timestamp=metadata.get("timestamp"),
            leader=l1_record.blockhash if hasattr(l1_record, "leader") else None,
            parent_slot=l1_record.parent_slot,
            blockhash=l1_record.blockhash,

            # L1 Raw Features
            vote_count=l1_record.vote_count,
            vote_hash_diversity=l1_record.vote_hash_diversity,
            largest_fork_stake_share=l1_record.largest_fork_stake_share,
            validator_participation=l1_record.validator_participation,
            stake_concentration=l1_record.stake_concentration,
            network_stake_concentration=(getattr(l1_record, "network_stake_concentration", None) or 0.0),
            empty_slot=getattr(l1_record, "empty_slot", 0),
            empty_slot_rate=l1_record.empty_slot_rate,
            consecutive_empty=l1_record.consecutive_empty,
            vote_to_tx_ratio=l1_record.vote_to_tx_ratio,
            vote_delay_variance=l1_record.vote_delay_variance,
            leader_diversity=l1_record.leader_diversity,
            leader_failure_rate=l1_record.leader_failure_rate,
            nakamoto_33=getattr(l1_record, "nakamoto_33", 0),
            nakamoto_66=getattr(l1_record, "nakamoto_66", 0),
            stake_gini=getattr(l1_record, "stake_gini", 0.0),

            # Derived Statistics
            vote_count_z=derived.get("vote_count_z"),
            vote_count_delta=derived.get("vote_count_delta"),
            vote_count_percentile=derived.get("vote_count_percentile"),
            validator_participation_z=derived.get("validator_participation_z"),
            stake_concentration_z=derived.get("stake_concentration_z"),

            # L2 Graph
            graph_snapshot_id=graph_snapshot_id,
            graph_snapshot_hash=graph_snapshot_hash,
            node_count=node_count,
            edge_count=edge_count,

            # Rules
            stage=stage,
            is_anomaly=stage in ("S2", "S3", "S4"),
            triggered_rules=triggered_rules or [],
            rule_scores=rule_scores or {},

            # Evidence
            evidence_ids=evidence_ids or [],

            # Provenance
            baseline_id=self.baseline_id or "",
            feature_registry_version=metadata.get("feature_registry_version", ""),
            rule_registry_version=metadata.get("rule_registry_version", ""),
            l1_engine_version=metadata.get("l1_engine_version", ""),
            l2_builder_version=metadata.get("l2_builder_version", ""),
            dataset_version=metadata.get("dataset_version", ""),

            # QA
            qa_passed=True,
            qa_issues=[],

            # Source
            l0_source_file=metadata.get("l0_source_file"),
            l0_source_hash=metadata.get("l0_source_hash"),
        )

    def _compute_derived(self, l1_record: L1Record) -> Dict[str, Optional[float]]:
        """Compute z-scores, deltas, percentiles from baselines."""
        derived = {}

        for feature_name in self.BASELINE_FEATURES:
            baseline = self._baselines.get(feature_name)
            if not baseline:
                continue

            stats = baseline.get("statistics", {})
            mean = stats.get("mean", 0.0)
            std = stats.get("std", 0.0)

            raw_value = getattr(l1_record, feature_name, None)
            if raw_value is None:
                continue

            # Z-score
            if std > 1e-12:
                derived[f"{feature_name}_z"] = (raw_value - mean) / std

            # Delta from mean
            derived[f"{feature_name}_delta"] = raw_value - mean

            # Percentile (approximate from p01-p99)
            if "p01" in stats and "p99" in stats:
                p01 = stats["p01"]
                p99 = stats["p99"]
                if p99 > p01:
                    derived[f"{feature_name}_percentile"] = (raw_value - p01) / (p99 - p01)

        return derived

    def extract_batch(
        self,
        l1_records: List[L1Record],
        stages: Optional[List[str]] = None,
        **metadata,
    ) -> List[CanonicalRecord]:
        """Extract batch of canonical records."""
        stages = stages or ["S0"] * len(l1_records)

        records = []
        for l1, stage in zip(l1_records, stages):
            try:
                rec = self.extract(l1, stage=stage, **metadata)
                records.append(rec)
            except Exception as e:
                logger.error(f"Extraction failed for slot {l1.slot}: {e}")
                continue

        return records