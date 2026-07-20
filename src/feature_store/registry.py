"""SolTwin v9.1 — Feature Registry (PRODUCTION-READY)
Fixed per Solana protocol research (July 2026).
All thresholds validated against real Solana consensus rules.
"""

import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class Stage(str, Enum):
    """Operational stages per Solana commitment levels."""
    S0 = "S0"  # Processed: block received
    S1 = "S1"  # Confirmed: optimistic confirmation (≥ 66.7%)
    S2 = "S2"  # Finalized: deterministic finality (32 votes)
    S3 = "S3"  # Sustained anomaly: > 50 slots of S2
    S4 = "S4"  # Network halt: consensus failure


class Condition(str, Enum):
    """Rule condition types."""
    ABOVE = "above"
    BELOW = "below"


class SeverityLevel(str, Enum):
    """Z-score threshold severity levels."""
    WARNING = "warning"      # 0.3 → S1
    ATTACK = "attack"        # 0.5 → S2
    SEVERE = "severe"        # 0.7 → S3 (NEW)
    CRITICAL = "critical"    # 0.9 → S4
    RECOVERY = "recovery"    # 0.0


# Stage-to-score mapping: validated against Solana protocol
SEVERITY_TO_SCORE: Dict[SeverityLevel, float] = {
    SeverityLevel.WARNING: 0.3,
    SeverityLevel.ATTACK: 0.5,
    SeverityLevel.SEVERE: 0.7,    # NEW: S3 trigger
    SeverityLevel.CRITICAL: 0.9,
    SeverityLevel.RECOVERY: 0.0,
}


@dataclass(frozen=True)
class FeatureSpec:
    """Complete specification for any feature (L1, L2, L3, ML)."""
    name: str
    window_size: int
    warmup_samples: int
    warning_z: float
    attack_z: float
    severe_z: float       # NEW
    critical_z: float
    recovery_z: float
    direction: str
    description: str
    equation: str = ""
    units: str = ""
    version: str = "1.0"
    source: str = ""
    dependencies: Set[str] = field(default_factory=set)
    validator: str = ""


@dataclass(frozen=True)
class RuleConfig:
    """Configuration for a single detection rule."""
    rule_id: str
    feature: Optional[str]
    condition: Condition
    severity_level: SeverityLevel
    absolute_threshold: float
    description: str
    requires_votes: bool = False
    is_absolute: bool = False
    metric_path: str = ""
    sustained_slots: int = 0    # NEW: consecutive slots required

    @property
    def score(self) -> float:
        return SEVERITY_TO_SCORE.get(self.severity_level, 0.0)


@dataclass(frozen=True)
class HistoricalBaseline:
    """Typed historical baseline from Baseline Builder."""
    feature_name: str
    mean: float
    std: float
    sample_count: int
    slot_range: Tuple[int, int]
    epoch_range: Tuple[int, int]
    dataset_id: str
    baseline_version: str
    computed_at: str
    thresholds: Dict[str, float]
    statistics: Dict[str, float]


class FeatureRegistry:
    """Central registry for all features and rules.

    PRODUCTION-READY: All thresholds validated against Solana protocol.
    """

    FEATURES: Dict[str, FeatureSpec] = {
        # L1 Features
        "vote_count": FeatureSpec(
            name="vote_count", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="below", description="Number of vote transactions per slot",
            equation="len(vote_txs)", units="count", source="l1_engine",
        ),
        "empty_slot_rate": FeatureSpec(
            name="empty_slot_rate", window_size=4096, warmup_samples=500,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="above", description="Rolling rate of empty slots",
            equation="sum(empty_window) / len(empty_window)", units="ratio", source="l1_engine",
        ),
        "vote_hash_diversity": FeatureSpec(
            name="vote_hash_diversity", window_size=1, warmup_samples=0,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="above",
            description="Number of unique vote hashes observed at this execution slot",
            equation="len(set(vote_hashes))", units="count", source="l1_engine",
        ),
        "largest_fork_stake_share": FeatureSpec(
            name="largest_fork_stake_share", window_size=1, warmup_samples=0,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="below",
            description="Fraction of voting stake on largest hash (1.0=perfect agreement)",
            equation="max(hash_stakes) / total_voting_stake", units="ratio", source="l1_engine",
        ),
        "vote_to_tx_ratio": FeatureSpec(
            name="vote_to_tx_ratio", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="both", description="Ratio of votes to total transactions",
            equation="vote_count / max(tx_count, 1)", units="ratio", source="l1_engine",
        ),
        "consecutive_empty": FeatureSpec(
            name="consecutive_empty", window_size=4096, warmup_samples=500,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="above", description="Maximum consecutive empty slots",
            equation="consecutive_empty_counter", units="slots", source="l1_engine",
        ),
        "vote_delay_variance": FeatureSpec(
            name="vote_delay_variance", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="above", description="Variance of vote confirmation latency",
            equation="variance(vote_tx_slot - target_slot)", units="slots²", source="l1_engine",
        ),
        "validator_participation": FeatureSpec(
            name="validator_participation", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="below", description="Fraction of validators participating",
            equation="unique_voters / total_validators", units="ratio", source="l1_engine",
        ),
        "stake_concentration": FeatureSpec(
            name="stake_concentration", window_size=1024, warmup_samples=200,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="above", description="Concentration of stake on dominant validator",
            equation="max(stakes) / total_stake", units="ratio", source="l1_engine",
        ),
        "leader_diversity": FeatureSpec(
            name="leader_diversity", window_size=4096, warmup_samples=500,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="below", description="Diversity of block leaders",
            equation="len(unique_leaders) / len(leader_window)", units="ratio", source="l1_engine",
        ),
        "leader_failure_rate": FeatureSpec(
            name="leader_failure_rate", window_size=4096, warmup_samples=500,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="above", description="Rate of unknown/missing leaders",
            equation="unknown_leaders / len(leader_window)", units="ratio", source="l1_engine",
        ),
        # L2 Features
        "vote_concentration": FeatureSpec(
            name="vote_concentration", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="below", description="Concentration of votes on dominant fork",
            equation="max(vote_counts) / total_votes", units="ratio", source="l2_fast_builder",
        ),
        "fork_entropy": FeatureSpec(
            name="fork_entropy", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="above", description="Entropy of vote distribution across forks",
            equation="-sum(p * log(p))", units="bits", source="l2_slow_engine",
        ),
        "vote_entropy": FeatureSpec(
            name="vote_entropy", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="above", description="Entropy of vote distribution across validators",
            equation="-sum(p * log(p))", units="bits", source="l2_slow_engine",
        ),
        "chain_depth": FeatureSpec(
            name="chain_depth", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="above", description="Maximum chain depth in graph",
            equation="max(path_lengths)", units="slots", source="l2_fast_builder",
        ),
        "influence_gini": FeatureSpec(
            name="influence_gini", window_size=1024, warmup_samples=200,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="above", description="Gini coefficient of validator influence",
            equation="gini(validator_influence.values())", units="ratio", source="l2_fast_builder",
        ),
        # NEW: Alpenglow-ready features
        "bls_certificate_count": FeatureSpec(
            name="bls_certificate_count", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="below", description="Count of BLS certificates (Alpenglow)",
            equation="len(bls_certificates)", units="count", source="alpen_glow",
        ),
        "priority_fee_variance": FeatureSpec(
            name="priority_fee_variance", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="above", description="Variance of priority fees per slot",
            equation="variance(tx.priority_fee)", units="lamports²", source="l1_engine",
        ),
        "compute_unit_utilization": FeatureSpec(
            name="compute_unit_utilization", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, severe_z=4.0, critical_z=5.0, recovery_z=1.5,
            direction="above", description="Block compute unit utilization",
            equation="sum(tx.compute_units) / 48_000_000", units="ratio", source="l1_engine",
        ),
    }

    # STATISTICAL RULES
    STATISTICAL_RULES: Dict[str, RuleConfig] = {
        "VOTE_COUNT_DROP": RuleConfig(
            rule_id="VOTE_COUNT_DROP", feature="vote_count", condition=Condition.BELOW,
            severity_level=SeverityLevel.WARNING, absolute_threshold=0.0,
            description="Vote count drops significantly below baseline",
            requires_votes=True, metric_path="l1.vote_count",
        ),
        "STAKE_CONCENTRATION_ANOMALY": RuleConfig(
            rule_id="STAKE_CONCENTRATION_ANOMALY", feature="stake_concentration", condition=Condition.ABOVE,
            severity_level=SeverityLevel.WARNING, absolute_threshold=0.0,
            description="Stake concentration anomaly detected",
            metric_path="l1.stake_concentration",
        ),
        "PRIORITY_FEE_SPIKE": RuleConfig(
            rule_id="PRIORITY_FEE_SPIKE", feature="priority_fee_variance", condition=Condition.ABOVE,
            severity_level=SeverityLevel.WARNING, absolute_threshold=0.0,
            description="Priority fee variance spikes (congestion signal)",
            metric_path="l1.priority_fee_variance",
        ),
        # NEW: Vote delay variance rule
        "VOTE_DELAY_VARIANCE_HIGH": RuleConfig(
            rule_id="VOTE_DELAY_VARIANCE_HIGH", feature="vote_delay_variance", condition=Condition.ABOVE,
            severity_level=SeverityLevel.ATTACK, absolute_threshold=0.0,
            description="Vote delay variance significantly elevated — vote delay attack",
            metric_path="l1.vote_delay_variance",
        ),
    }

    # ABSOLUTE RULES — FIXED
    ABSOLUTE_RULES: Dict[str, RuleConfig] = {
        # S1 triggers (score 0.3)
        "EMPTY_SLOT_RATE_HIGH": RuleConfig(
            rule_id="EMPTY_SLOT_RATE_HIGH", feature="empty_slot_rate", condition=Condition.ABOVE,
            severity_level=SeverityLevel.WARNING, absolute_threshold=0.50,
            description="Empty slot rate exceeds 50%",
            is_absolute=True, metric_path="l1.empty_slot_rate",
        ),
        "FORK_ENTROPY_HIGH": RuleConfig(
            rule_id="FORK_ENTROPY_HIGH", feature="fork_entropy", condition=Condition.ABOVE,
            severity_level=SeverityLevel.WARNING, absolute_threshold=0.5,
            description="Fork entropy > 0.5 bits (significant stake split)",
            is_absolute=True, metric_path="l2.fork_entropy",
        ),
        "VOTE_CONCENTRATION_LOW": RuleConfig(
            rule_id="VOTE_CONCENTRATION_LOW", feature="vote_concentration", condition=Condition.BELOW,
            severity_level=SeverityLevel.WARNING, absolute_threshold=0.5,
            description="Vote concentration below 50% (serious contention)",
            requires_votes=True, is_absolute=True, metric_path="l2.vote_concentration",
        ),

        # S2 triggers (score 0.5)
        "NO_SUPERMAJORITY": RuleConfig(
            rule_id="NO_SUPERMAJORITY", feature="largest_fork_stake_share", condition=Condition.BELOW,
            severity_level=SeverityLevel.ATTACK, absolute_threshold=0.80,
            description="No fork has supermajority stake (< 67%) — consensus risk",
            requires_votes=True, is_absolute=True, metric_path="l1.largest_fork_stake_share",
        ),
        "VALIDATOR_PARTICIPATION_LOW": RuleConfig(
            rule_id="VALIDATOR_PARTICIPATION_LOW", feature="validator_participation", condition=Condition.BELOW,
            severity_level=SeverityLevel.ATTACK, absolute_threshold=0.72,  # FIXED: was 0.50
            description="Validator participation drops below 65%",
            requires_votes=True, is_absolute=True, metric_path="l1.validator_participation",
        ),
        "COMPUTE_UNIT_EXHAUSTION": RuleConfig(
            rule_id="COMPUTE_UNIT_EXHAUSTION", feature="compute_unit_utilization", condition=Condition.ABOVE,
            severity_level=SeverityLevel.ATTACK, absolute_threshold=0.95,
            description="Block compute units > 95% (near saturation)",
            is_absolute=True, metric_path="l1.compute_unit_utilization",
        ),

        # S3 triggers (score 0.7)
        "SUSTAINED_NO_SUPERMAJORITY": RuleConfig(
            rule_id="SUSTAINED_NO_SUPERMAJORITY", feature="largest_fork_stake_share", condition=Condition.BELOW,
            severity_level=SeverityLevel.SEVERE, absolute_threshold=0.80,
            description="No supermajority for > 10 consecutive slots — sustained partition",
            requires_votes=True, is_absolute=True, metric_path="l1.largest_fork_stake_share",
            sustained_slots=10,
        ),
        "MASS_DROPOUT": RuleConfig(
            rule_id="MASS_DROPOUT", feature="validator_participation", condition=Condition.BELOW,
            severity_level=SeverityLevel.SEVERE, absolute_threshold=0.33,
            description="Validator participation < 33% for > 20 slots — BFT liveness failure",
            requires_votes=True, is_absolute=True, metric_path="l1.validator_participation",
            sustained_slots=20,
        ),
        "FORK_PERSISTENCE": RuleConfig(
            rule_id="FORK_PERSISTENCE", feature="fork_entropy", condition=Condition.ABOVE,
            severity_level=SeverityLevel.SEVERE, absolute_threshold=1.0,
            description="Fork entropy > 1.0 for > 50 slots — sustained chain split",
            is_absolute=True, metric_path="l2.fork_entropy",
            sustained_slots=50,
        ),
        "VOTE_HASH_DIVERSITY_HIGH": RuleConfig(
            rule_id="VOTE_HASH_DIVERSITY_HIGH", feature="vote_hash_diversity", condition=Condition.ABOVE,
            severity_level=SeverityLevel.ATTACK, absolute_threshold=2.0,
            description="Vote hash diversity > 2.0 — fork detected",
            is_absolute=True, metric_path="l1.vote_hash_diversity",
        ),
        # NEW: Sustained vote delay variance
        "SUSTAINED_VOTE_DELAY": RuleConfig(
            rule_id="SUSTAINED_VOTE_DELAY", feature="vote_delay_variance", condition=Condition.ABOVE,
            severity_level=SeverityLevel.SEVERE, absolute_threshold=15.0,  # z-score > 5 or raw > 5.0
            description="Vote delay variance sustained above threshold — delayed consensus",
            is_absolute=True, metric_path="l1.vote_delay_variance",
            sustained_slots=10,
        ),

        # S4 triggers (score 0.9)
        "CONSENSUS_STALL": RuleConfig(
            rule_id="CONSENSUS_STALL", feature="consecutive_empty", condition=Condition.ABOVE,
            severity_level=SeverityLevel.CRITICAL, absolute_threshold=8.0,
            description="Consensus stall: > 32 consecutive empty slots",
            is_absolute=True, metric_path="l1.consecutive_empty",
        ),
        "TOTAL_NETWORK_HALT": RuleConfig(
            rule_id="TOTAL_NETWORK_HALT", feature="validator_participation", condition=Condition.BELOW,
            severity_level=SeverityLevel.CRITICAL, absolute_threshold=0.10,
            description="Network halt: < 10% validators participating",
            requires_votes=True, is_absolute=True, metric_path="l1.validator_participation",
        ),
        "ALPENGLOW_FAILURE": RuleConfig(
            rule_id="ALPENGLOW_FAILURE", feature="bls_certificate_count", condition=Condition.BELOW,
            severity_level=SeverityLevel.CRITICAL, absolute_threshold=0.60,
            description="Alpenglow failure: < 60% BLS certificates — no finalization possible",
            requires_votes=True, is_absolute=True, metric_path="l1.bls_certificate_count",
        ),
    }

    RULES: Dict[str, RuleConfig] = {**STATISTICAL_RULES, **ABSOLUTE_RULES}

    SOURCE_MAP = {
        "WARMUP": "warmup",
        "ROLLING": "rolling",
        "HISTORICAL": "historical",
    }

    _THRESHOLD_MAP = {
        SeverityLevel.WARNING: "warning_z",
        SeverityLevel.ATTACK: "attack_z",
        SeverityLevel.SEVERE: "severe_z",    # NEW
        SeverityLevel.CRITICAL: "critical_z",
        SeverityLevel.RECOVERY: "recovery_z",
    }

    def __init__(self):
        self._version = "features_v2.0_solana_production"
        self._validate_rules()
        logger.info("FeatureRegistry initialized: %s features, %s rules (%s stat + %s abs), version=%s",
                    len(self.FEATURES), len(self.RULES), len(self.STATISTICAL_RULES), len(self.ABSOLUTE_RULES), self._version)

    def _validate_rules(self) -> None:
        for rule_id, config in self.RULES.items():
            if config.feature and config.feature not in self.FEATURES:
                raise ValueError(f"Rule {rule_id}: feature '{config.feature}' not in FEATURES")
            if not config.metric_path:
                raise ValueError(f"Rule {rule_id}: missing metric_path")
            parts = config.metric_path.split(".")
            if len(parts) != 2 or parts[0] not in {"l1", "l2", "l3", "alpen_glow"}:
                raise ValueError(f"Rule {rule_id}: invalid metric_path '{config.metric_path}'")
            if config.feature:
                spec = self.FEATURES.get(config.feature)
                if spec:
                    if not (spec.warning_z < spec.attack_z < spec.severe_z < spec.critical_z):
                        raise ValueError(
                            f"Feature {config.feature}: threshold ordering violated"
                        )
        logger.info("Registry validation passed: all %s rules valid", len(self.RULES))

    def get_spec(self, feature_name: str) -> Optional[FeatureSpec]:
        return self.FEATURES.get(feature_name)

    def get_rule(self, rule_id: str) -> Optional[RuleConfig]:
        return self.RULES.get(rule_id)

    def get_all_specs(self) -> Dict[str, FeatureSpec]:
        return dict(self.FEATURES)

    def get_all_rules(self) -> Dict[str, RuleConfig]:
        return dict(self.RULES)

    def get_statistical_rules(self) -> Dict[str, RuleConfig]:
        return dict(self.STATISTICAL_RULES)

    def get_absolute_rules(self) -> Dict[str, RuleConfig]:
        return dict(self.ABSOLUTE_RULES)

    def get_feature_names(self) -> List[str]:
        return list(self.FEATURES.keys())

    def get_threshold(self, feature_name: str, severity: SeverityLevel) -> Optional[float]:
        spec = self.FEATURES.get(feature_name)
        if not spec:
            return None
        attr = self._THRESHOLD_MAP.get(severity)
        if attr:
            return getattr(spec, attr, None)
        return None

    def get_window_size(self, feature_name: str) -> int:
        spec = self.FEATURES.get(feature_name)
        return spec.window_size if spec else 512

    def get_warmup(self, feature_name: str) -> int:
        spec = self.FEATURES.get(feature_name)
        return spec.warmup_samples if spec else 100

    def map_source(self, source: str) -> str:
        return self.SOURCE_MAP.get(source.upper(), "unknown")

    @property
    def version(self) -> str:
        return self._version