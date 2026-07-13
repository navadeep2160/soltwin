"""SolTwin v9.1 — Canonical Record Schema
Model-agnostic. Raw features only. No normalization.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime


@dataclass(frozen=True)
class CanonicalRecord:
    """One record per slot. Contains EVERYTHING — raw, derived, metadata.

    Principle: Store raw + derived, never normalized-only.
    Exporters choose their own preprocessing.
    """
    # ── Identity ──
    slot: int
    epoch: Optional[int] = None
    timestamp: Optional[int] = None  # block_time from L0
    leader: Optional[str] = None
    parent_slot: Optional[int] = None
    blockhash: Optional[str] = None

    # ── L1 Raw Features ──
    vote_count: int = 0
    vote_hash_diversity: int = 0
    largest_fork_stake_share: float = 0.0
    validator_participation: float = 0.0
    stake_concentration: float = 0.0
    network_stake_concentration: float = 0.0
    empty_slot: int = 0
    empty_slot_rate: float = 0.0
    consecutive_empty: int = 0
    vote_to_tx_ratio: float = 0.0
    vote_delay_variance: float = 0.0
    leader_diversity: float = 0.0
    leader_failure_rate: float = 0.0
    nakamoto_33: int = 0
    nakamoto_66: int = 0
    stake_gini: float = 0.0

    # ── L1 Derived Statistics (from Baselines) ──
    # Stored alongside raw so exporters can choose
    vote_count_z: Optional[float] = None
    vote_count_delta: Optional[float] = None
    vote_count_percentile: Optional[float] = None
    validator_participation_z: Optional[float] = None
    stake_concentration_z: Optional[float] = None
    # ... one z-score, delta, percentile per feature

    # ── L2 Graph Metadata ──
    graph_snapshot_id: Optional[str] = None
    graph_snapshot_hash: Optional[str] = None
    node_count: Optional[int] = None
    edge_count: Optional[int] = None

    # ── Rule Engine Outputs ──
    stage: str = "S0"  # S0, S1, S2, S3, S4
    is_anomaly: bool = False  # S2+ = True
    triggered_rules: List[str] = field(default_factory=list)
    rule_scores: Dict[str, float] = field(default_factory=dict)

    # ── Evidence IDs (links to evidence objects) ──
    evidence_ids: List[str] = field(default_factory=list)

    # ── Provenance ──
    baseline_id: str = ""
    feature_registry_version: str = ""
    rule_registry_version: str = ""
    l1_engine_version: str = ""
    l2_builder_version: str = ""
    dataset_version: str = ""

    # ── QA ──
    qa_passed: bool = True
    qa_issues: List[str] = field(default_factory=list)

    # ── Source ──
    l0_source_file: Optional[str] = None
    l0_source_hash: Optional[str] = None


@dataclass(frozen=True)
class DatasetManifest:
    """Immutable manifest for every dataset version."""
    dataset_id: str
    schema_version: str = "dataset_v1.0"

    # ── Dependencies (hashes for reproducibility) ──
    baseline_id: str = ""
    baseline_checksum: str = ""
    feature_registry_version: str = ""
    feature_registry_checksum: str = ""
    rule_registry_version: str = ""
    rule_registry_checksum: str = ""
    graph_schema_version: str = ""
    graph_schema_checksum: str = ""

    # ── Temporal Bounds ──
    slot_range: Tuple[int, int] = (0, 0)
    epoch_range: Tuple[int, int] = (0, 0)

    # ── Splits ──
    split_strategy: str = "temporal"  # temporal, rolling, walk_forward, epoch_based, custom
    train_slots: Tuple[int, int] = (0, 0)
    val_slots: Tuple[int, int] = (0, 0)
    test_slots: Tuple[int, int] = (0, 0)

    # ── Label Distribution ──
    total_samples: int = 0
    stage_distribution: Dict[str, int] = field(default_factory=dict)
    anomaly_count: int = 0
    healthy_count: int = 0

    # ── Feature Metadata ──
    feature_count: int = 0
    feature_names: List[str] = field(default_factory=list)

    # ── Environment ──
    builder_version: str = "soltwin_v9.1"
    git_commit: str = ""
    python_version: str = ""
    numpy_version: str = ""
    pandas_version: str = ""
    pyg_version: str = ""

    # ── Checksum ──
    canonical_checksum: str = ""  # SHA256 of canonical.parquet
    manifest_checksum: str = ""   # SHA256 of this manifest (excluding this field)

    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    created_by: str = "agent_dataset_builder_01"