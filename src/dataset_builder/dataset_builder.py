"""SolTwin v9.1 — Dataset Builder (Orchestrator)

Pipeline:
    L1/L2/Rules/Baselines
        │
        ▼
    DatasetExtractor ──→ CanonicalRecord list
        │
        ▼
    DatasetValidator ──→ (pass/fail, quality report)
        │
        ▼
    DatasetSplitter ──→ {train, val, test}
        │
        ▼
    DatasetWriter ──→ Parquet + Manifest (immutable)

Principles:
    - Model-agnostic: knows nothing about VGAE/HGT/TGN
    - Raw features: never normalized-only
    - Immutable: new version = new directory
    - Temporal splits: no shuffle, no leakage
    - Provenance: every dependency hashed
"""

import hashlib
import json
import logging
import platform
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np

from src.core.models import L1Record

from .canonical_schema import CanonicalRecord, DatasetManifest
from .dataset_extractor import DatasetExtractor
from .dataset_validator import DatasetValidator
from .dataset_splitter import DatasetSplitter
from .dataset_writer import DatasetWriter

logger = logging.getLogger(__name__)


class DatasetBuilder:
    """Build versioned, model-agnostic datasets from SolTwin pipeline outputs.

    Usage:
        builder = DatasetBuilder(
            baseline_id="baseline_v1.0_10k_test",
            dataset_id="healthy_v1.0_10k",
            split_strategy="temporal",
        )

        for l1_record, stage in zip(l1_records, stages):
            builder.add_record(l1_record, stage=stage)

        paths = builder.build()
    """

    def __init__(
        self,
        dataset_id: str,
        baseline_id: str,
        baseline_loader: Any,  # BaselineLoader instance
        split_strategy: str = "temporal",
        output_dir: str = "data/training_datasets",
        **split_kwargs,
    ):
        self.dataset_id = dataset_id
        self.baseline_id = baseline_id

        # Components
        self.extractor = DatasetExtractor(
            baseline_loader=baseline_loader,
            baseline_id=baseline_id,
        )
        self.validator = DatasetValidator()
        self.splitter = DatasetSplitter(strategy=split_strategy, **split_kwargs)
        self.writer = DatasetWriter(output_dir=output_dir)

        # State
        self._records: List[CanonicalRecord] = []
        self._quality_report: Optional[Dict] = None

        # Metadata for manifest
        self._feature_registry_version = ""
        self._rule_registry_version = ""
        self._l1_engine_version = ""
        self._l2_builder_version = ""
        self._git_commit = ""

    def set_versions(
        self,
        feature_registry_version: str = "",
        rule_registry_version: str = "",
        l1_engine_version: str = "",
        l2_builder_version: str = "",
        git_commit: str = "",
    ) -> None:
        """Set dependency versions for manifest."""
        self._feature_registry_version = feature_registry_version
        self._rule_registry_version = rule_registry_version
        self._l1_engine_version = l1_engine_version
        self._l2_builder_version = l2_builder_version
        self._git_commit = git_commit

    def add_record(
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
        **metadata,
    ) -> None:
        """Add one L1 record + metadata → CanonicalRecord."""

        record = self.extractor.extract(
            l1_record=l1_record,
            stage=stage,
            triggered_rules=triggered_rules,
            rule_scores=rule_scores,
            graph_snapshot_id=graph_snapshot_id,
            graph_snapshot_hash=graph_snapshot_hash,
            node_count=node_count,
            edge_count=edge_count,
            evidence_ids=evidence_ids,
            feature_registry_version=self._feature_registry_version,
            rule_registry_version=self._rule_registry_version,
            l1_engine_version=self._l1_engine_version,
            l2_builder_version=self._l2_builder_version,
            dataset_version=self.dataset_id,
            **metadata,
        )

        self._records.append(record)

    def add_records(
        self,
        l1_records: List[L1Record],
        stages: Optional[List[str]] = None,
        **metadata,
    ) -> None:
        """Add batch of records."""
        stages = stages or ["S0"] * len(l1_records)

        for l1, stage in zip(l1_records, stages):
            self.add_record(l1, stage=stage, **metadata)

    def build(self) -> Dict[str, Path]:
        """Build dataset: validate → split → write → manifest.

        Returns paths to all written files.
        """

        if not self._records:
            raise ValueError("No records added. Call add_record() first.")

        # ── Step 1: Validate ──
        logger.info(f"DatasetBuilder: validating {len(self._records)} records...")

        passed, self._quality_report = self.validator.validate(
            self._records,
            expected_feature_registry_version=self._feature_registry_version or None,
            expected_baseline_id=self.baseline_id or None,
        )

        if not passed:
            logger.error("DatasetBuilder: validation FAILED")
            self._write_quality_report()
            raise ValueError(f"Dataset validation failed: {self._quality_report['issues']}")

        logger.info("DatasetBuilder: validation PASSED")

        # ── Step 2: Split ──
        logger.info("DatasetBuilder: splitting...")
        splits = self.splitter.split(self._records)

        # ── Step 3: Compute metadata ──
        slots = [r.slot for r in self._records]
        epochs = [r.epoch for r in self._records if r.epoch is not None]

        stage_dist = {}
        for r in self._records:
            stage_dist[r.stage] = stage_dist.get(r.stage, 0) + 1

        anomaly_count = sum(1 for r in self._records if r.is_anomaly)
        healthy_count = len(self._records) - anomaly_count

        # Get split slot ranges
        train_slots = [r.slot for r in splits["train"]] if splits["train"] else []
        val_slots = [r.slot for r in splits["val"]] if splits["val"] else []
        test_slots = [r.slot for r in splits["test"]] if splits["test"] else []

        # ── Step 4: Compute dependency checksums ──
        baseline_checksum = self._compute_baseline_checksum()

        # ── Step 5: Build manifest ──
        manifest = DatasetManifest(
            dataset_id=self.dataset_id,
            baseline_id=self.baseline_id,
            baseline_checksum=baseline_checksum,
            feature_registry_version=self._feature_registry_version,
            feature_registry_checksum="",  # TODO: compute from registry file
            rule_registry_version=self._rule_registry_version,
            rule_registry_checksum="",  # TODO: compute from registry file
            graph_schema_version="l2_v2.1",
            graph_schema_checksum="",  # TODO: compute from schema file
            slot_range=(min(slots), max(slots)),
            epoch_range=(min(epochs), max(epochs)) if epochs else (0, 0),
            split_strategy=self.splitter.strategy_name,
            train_slots=(min(train_slots), max(train_slots)) if train_slots else (0, 0),
            val_slots=(min(val_slots), max(val_slots)) if val_slots else (0, 0),
            test_slots=(min(test_slots), max(test_slots)) if test_slots else (0, 0),
            total_samples=len(self._records),
            stage_distribution=stage_dist,
            anomaly_count=anomaly_count,
            healthy_count=healthy_count,
            feature_count=len(self.validator.feature_names),
            feature_names=self.validator.feature_names,
            builder_version="soltwin_v9.1",
            git_commit=self._git_commit,
            python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            numpy_version=np.__version__,
            pandas_version="",  # Will be filled by writer
            pyg_version="",  # Will be filled if available
        )

        # ── Step 6: Write ──
        logger.info(f"DatasetBuilder: writing {self.dataset_id}...")
        paths = self.writer.write(self._records, manifest, splits)

        # ── Step 7: Write quality report ──
        self._write_quality_report()

        logger.info(f"DatasetBuilder: DONE — {self.dataset_id}")
        logger.info(f"  Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])}")
        logger.info(f"  Anomalies: {anomaly_count}, Healthy: {healthy_count}")

        return paths

    def _compute_baseline_checksum(self) -> str:
        """Compute checksum of baseline files for manifest."""
        # TODO: Use BaselineLoader to read and hash baseline files
        # For now, return empty string
        return ""
    def load_l0_layer(self, dataset_id: str, **kwargs):
        """Canonical L0 loader — all consumers must use this."""
        dataset_dir = Path(self.output_dir) / dataset_id
        return load_l0_layer(str(dataset_dir), **kwargs)

    def _write_quality_report(self) -> None:
        """Write quality.json alongside dataset."""
        if not self._quality_report:
            return

        dataset_dir = self.writer.output_dir / self.dataset_id
        # Validation can fail before DatasetWriter creates the dataset directory.
        # Ensure it exists so the quality report is always written.
        dataset_dir.mkdir(parents=True, exist_ok=True)
        quality_path = dataset_dir / "quality.json"

        quality = {
            "dataset_id": self.dataset_id,
            "baseline_id": self.baseline_id,
            **self._quality_report,
            "split_strategy": self.splitter.strategy_name,
            "split_metadata": self.splitter.get_metadata(),
        }

        with open(quality_path, 'w') as f:
            json.dump(quality, f, indent=2)

        logger.info(f"DatasetBuilder: wrote quality report to {quality_path}")

    def get_quality_report(self) -> Optional[Dict]:
        """Get the quality report from last build."""
        return self._quality_report
    def save_l0_layer(self, l0_records: List, dataset_id: str, output_dir: str) -> None:
        """Save raw L0 records alongside L1 dataset for Scenario Engine consumption.
        
        The Scenario Engine v1.3 requires L0 primitive state to apply protocol
        mutations and recompute features. This method persists L0 records, leader
        schedule, and stake snapshot as parquet files.
        
        All derived artifacts (leader_schedule, stake_snapshot) are built from
        L0 at load time — no cached duplicates stored.
        """
        import pandas as pd
        from pathlib import Path
        
        dataset_dir = Path(output_dir) / dataset_id
        
        # --- Save L0 records ---
        # Extract serializable fields from L0Record
        l0_data = []
        for r in l0_records:
            l0_data.append({
                'slot': r.slot,
                'blockhash': r.blockhash,
                'parent_slot': r.parent_slot,
                'block_time': r.block_time,
                'leader': r.leader,
                'tx_count': r.tx_count,
                'is_empty': r.is_empty,
                'vote_count': len(r.vote_txs),
                'block_known': r.block_known,
            })
        
        l0_df = pd.DataFrame(l0_data)
        l0_path = dataset_dir / 'l0_records.parquet'
        l0_df.to_parquet(l0_path, index=False)
        logger.info(f"DatasetBuilder: saved {len(l0_data)} L0 records to {l0_path}")
        
        # --- Save vote transactions (expanded) ---
        # VoteTx data needed for mutation: voter_identity, vote_hash, stake, vote_slots
        vote_data = []
        for r in l0_records:
            for tx in r.vote_txs:
                vote_data.append({
                    'slot': r.slot,
                    'voter_identity': tx.voter_identity,
                    'vote_account': tx.vote_account,
                    'vote_hash': tx.vote_hash,
                    'stake': tx.stake,
                    'latency_ms': tx.latency_ms,
                    'confirmation_status': tx.confirmation_status,
                    'vote_slots': list(tx.vote_slots) if tx.vote_slots else [],
                    'vote_slots': list(tx.vote_slots) if tx.vote_slots else [],
                })
        
        if vote_data:
            vote_df = pd.DataFrame(vote_data)
            vote_path = dataset_dir / 'vote_txs.parquet'
            vote_df.to_parquet(vote_path, index=False)
            logger.info(f"DatasetBuilder: saved {len(vote_data)} vote txs to {vote_path}")
        
        # --- Leader schedule (reconstructed from L0, not cached) ---
        leader_schedule = {r.slot: r.leader for r in l0_records}
        leader_df = pd.DataFrame([
            {'slot': k, 'leader': v} 
            for k, v in sorted(leader_schedule.items())
        ])
        leader_path = dataset_dir / 'leader_schedule.parquet'
        leader_df.to_parquet(leader_path, index=False)
        logger.info(f"DatasetBuilder: saved leader schedule ({len(leader_schedule)} slots) to {leader_path}")
        
        # --- Stake snapshot (reconstructed from L0 vote txs, not cached) ---
        stake_map = {}
        for r in l0_records:
            for tx in r.vote_txs:
                # Use max stake seen per validator (stakes don't change within epoch)
                stake_map[tx.voter_identity] = max(
                    stake_map.get(tx.voter_identity, 0),
                    tx.stake
                )
        
        stake_df = pd.DataFrame([
            {'validator_id': k, 'stake': v} 
            for k, v in sorted(stake_map.items())
        ])
        stake_path = dataset_dir / 'stake_snapshot.parquet'
        stake_df.to_parquet(stake_path, index=False)
        logger.info(f"DatasetBuilder: saved stake snapshot ({len(stake_map)} validators) to {stake_path}")
        
        # --- Update manifest with L0 layer info ---
        manifest_path = dataset_dir / 'manifest.json'
        if manifest_path.exists():
            with open(manifest_path) as f:
                manifest = json.load(f)
            
            manifest['l0_layer'] = {
                'l0_records_file': 'l0_records.parquet',
                'l0_records_count': len(l0_data),
                'vote_txs_file': 'vote_txs.parquet',
                'vote_txs_count': len(vote_data),
                'leader_schedule_file': 'leader_schedule.parquet',
                'stake_snapshot_file': 'stake_snapshot.parquet',
                'stake_snapshot_validators': len(stake_map),
                'reconstructed_from_l0': True,  # Key: everything derived from L0
            }
            
            with open(manifest_path, 'w') as f:
                json.dump(manifest, f, indent=2)