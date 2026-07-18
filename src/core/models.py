"""SolTwin v9.1 — Core Data Models
Per Bible: Immutable dataclasses, no business logic.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class VoteTx:
    """Single vote transaction from L0 extraction."""
    voter_identity: str
    vote_account: str
    vote_slots: Tuple[int, ...]
    vote_hash: str
    stake: int = 0
    latency_ms: int = 0  # Collection lag, NOT protocol latency (see vote_parser.py)
    injected_delay_slots: int = 0  # TEMPORARY: simulation metadata, remove when overlay supports per-vote effects
    confirmation_status: str = ""


@dataclass(frozen=True)
class L0Record:
    """Raw blockchain observation per slot."""
    slot: int
    blockhash: str
    parent_slot: int
    block_time: int
    leader: str
    tx_count: int
    is_empty: bool  
    vote_txs: Tuple[VoteTx, ...]
    block_known: bool = False


@dataclass(frozen=True)
class L1Record:
    """Consensus metrics per slot."""
    slot: int
    vote_count: int
    validator_votes: Dict[str, Dict[str, int]]
    stake_weighted_votes: Dict[str, int]
    fork_count: int
    empty_slot: int
    
    empty_slot_rate: float
    vote_to_tx_ratio: float
    consecutive_empty: int
    blockhash: str = ""
    parent_slot: Optional[int] = None
    vote_delay_variance: float = 0.0
    validator_participation: float = 0.0
    vote_hash_diversity: int = 0
    largest_fork_stake_share: float = 0.0
    network_stake_concentration: float = 0.0
    stake_concentration: float = 0.0
    leader_diversity: float = 0.0
    leader_failure_rate: float = 0.0
    asn_concentration: float = 0.0
    nakamoto_33: int = 0
    nakamoto_66: int = 0
    stake_gini: float = 0.0


@dataclass(frozen=True)
class L2Record:
    """Graph-derived metrics per slot."""
    slot: int
    vote_concentration: float
    vote_entropy: float
    fork_entropy: float
    fork_lifetime: int
    chain_depth: int
    dominant_fork_ratio: float
    validator_influence: Dict[str, float]
    influence_gini: float
    max_influence: float
    connected_components: int
    largest_component_ratio: float
    graph_density: float
    average_degree: float
    geographic_concentration: float
    version_clustering: float


@dataclass(frozen=True)
class BaselineState:
    """Baseline computation state — separate from statistics.
    
    DESIGN: Separates "can we trust this baseline?" from "what are the statistics?"
    This prevents downstream components from inspecting delta internals.
    """
    source: str  # "HISTORICAL" | "ROLLING" | "WARMUP"
    ready: bool  # True only when baseline is statistically reliable
    sample_count: int
    required_samples: int
    variance_stable: bool = True  # Future: CV stability check
    
    def warmup_progress(self) -> float:
        """Return warmup progress as fraction 0.0-1.0."""
        if self.ready:
            return 1.0
        if self.required_samples == 0:
            return 1.0
        return min(self.sample_count / self.required_samples, 1.0)


@dataclass(frozen=True)
class DeltaMetrics:
    """Z-score and percentile deviations for a single feature.
    
    Per Bible: Includes baseline provenance for uncertainty quantification.
    NO anomaly flag — Delta computes statistics ONLY. Rules detect anomalies.
    """
    feature_name: str
    value: float
    z_score: Optional[float]  # None during WARMUP (honest uncertainty)
    percentile: Optional[float]  # None during WARMUP
    baseline_mean: Optional[float]  # None during WARMUP
    baseline_std: Optional[float]  # None during WARMUP
    baseline: BaselineState  # Provenance: where did these statistics come from?


@dataclass(frozen=True)
class RuleResult:
    """Output of Rule Detector S0-S4."""
    slot: int
    stage: str
    severity: float
    triggered_rules: Tuple[str, ...]  # Rule IDs: "R1", "R2", etc.
    rule_descriptions: Tuple[str, ...]  # Human-readable descriptions
    features: Tuple[str, ...]
    description: str
    confidence: str


@dataclass(frozen=True)
class Evidence:
    """Immutable evidence per Bible v9.1."""
    evidence_version: str = "evidence_v1.0"
    pipeline_version: str = "soltwin_v9.1"
    attack_type: str = ""
    severity: float = 0.0
    confidence: str = "LOW"
    evidence_count: int = 0
    features: Tuple[str, ...] = field(default_factory=tuple)
    triggered_rules: Tuple[str, ...] = field(default_factory=tuple)
    supporting_models: Tuple[str, ...] = field(default_factory=tuple)
    slot: int = 0
    timestamp: Optional[datetime] = None
    validator: Optional[str] = None
    uncertainty: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphSnapshot:
    """Canonical graph snapshot per Bible v9.1 Schema 2."""
    snapshot_id: str
    snapshot_type: str
    slot_range: Tuple[int, int]
    epoch_range: Tuple[int, int]
    timestamp: datetime
    graph_schema_version: str
    feature_registry_version: str
    l1_schema_version: str
    graph: object
    node_counts: Dict[str, int]
    edge_counts: Dict[str, int]
    node_features: Dict[str, List[str]]
    edge_features: Dict[str, List[str]]
    l1_summary: Dict[str, object]
    source_snapshots: List[str]
    l0_provenance: str
    l1_provenance: str
    validation_status: str
    validation_errors: List[str]
    checksum: str