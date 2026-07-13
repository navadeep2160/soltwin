"""SolTwin v9.1 — Feature Registry
Centralized feature metadata per Bible.
Single source of truth for ALL features: L1, L2, and future L3/ML.
Both Delta and RuleDetector read from here. NO hardcoded values anywhere else.
"""

import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class Stage(str, Enum):
    """Operational stages per Bible S0-S4 table."""
    S0 = "S0"
    S1 = "S1"
    S2 = "S2"
    S3 = "S3"
    S4 = "S4"


class Condition(str, Enum):
    """Rule condition types."""
    ABOVE = "above"
    BELOW = "below"


class SeverityLevel(str, Enum):
    """Z-score threshold severity levels."""
    WARNING = "warning"
    ATTACK = "attack"
    CRITICAL = "critical"
    RECOVERY = "recovery"


# Stage-to-score mapping: eliminates arbitrary score values
# Bible S0-S4: thresholds at 0.3, 0.5, 0.7, 0.9
SEVERITY_TO_SCORE: Dict[SeverityLevel, float] = {
    SeverityLevel.WARNING: 0.3,
    SeverityLevel.ATTACK: 0.5,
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
    critical_z: float
    recovery_z: float
    direction: str            # "above" | "below" | "both"
    description: str
    equation: str = ""
    units: str = ""
    version: str = "1.0"
    source: str = ""          # Module that produces this feature
    dependencies: Set[str] = field(default_factory=set)
    validator: str = ""


@dataclass(frozen=True)
class RuleConfig:
    """Configuration for a single detection rule.
    
    CRITICAL: Does NOT store numeric z-score thresholds or arbitrary scores.
    severity_level maps to FeatureSpec z-threshold via registry.
    Score is DERIVED from severity_level via SEVERITY_TO_SCORE mapping.
    
    Absolute rules use absolute_threshold for protocol-derived values.
    """
    rule_id: str              # Descriptive ID: "EMPTY_SLOT_RATE", "FORK_SPLIT", etc.
    feature: Optional[str]    # Feature name for data-driven lookup
    condition: Condition      # ABOVE | BELOW
    severity_level: SeverityLevel  # WARNING | ATTACK | CRITICAL — maps to FeatureSpec z-threshold
    absolute_threshold: float    # For absolute rules (protocol-derived). Ignored for z-score rules.
    description: str
    requires_votes: bool = False
    is_absolute: bool = False    # True = use absolute_threshold with getattr(), False = query registry for z-threshold
    metric_path: str = ""        # Fully qualified: "l1.vote_count", "l2.fork_entropy"

    @property
    def score(self) -> float:
        """Derive stage score from severity_level. Eliminates arbitrary manual scores."""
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
    
    Per Bible: Versioned metadata, single source of truth.
    # TODO: Load FEATURES and RULES from config/features.yaml and config/rules.yaml
    """

    # ALL FEATURES — L1, L2, and future. True single source of truth.
    FEATURES: Dict[str, FeatureSpec] = {
        # L1 Features (from l1_engine)
        "vote_count": FeatureSpec(
            name="vote_count", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="below", description="Number of vote transactions per slot",
            equation="len(vote_txs)", units="count", source="l1_engine",
        ),
        "fork_count": FeatureSpec(
            name="fork_count", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="above",
            description="DEPRECATED: Renamed to vote_hash_diversity. Kept for backward compatibility.",
            equation="len(set(vote_hashes))", units="count", source="l1_engine",
        ),
        "empty_slot_rate": FeatureSpec(
            name="empty_slot_rate", window_size=4096, warmup_samples=500,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="above", description="Rolling rate of empty slots",
            equation="sum(empty_window) / len(empty_window)", units="ratio", source="l1_engine",
        ),
        "vote_hash_diversity": FeatureSpec(
            name="vote_hash_diversity", window_size=1, warmup_samples=0,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="above",
            description="Number of unique vote hashes observed at this execution slot (raw observable, NOT true fork count)",
            equation="len(set(vote_hashes))", units="count", source="l1_engine",
        ),
        "largest_fork_stake_share": FeatureSpec(
            name="largest_fork_stake_share", window_size=1, warmup_samples=0,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="below",  # BELOW because low = bad (no supermajority)
            description="Fraction of voting stake on the largest hash (1.0=perfect agreement, <0.667=no supermajority)",
            equation="max(hash_stakes) / total_voting_stake", units="ratio", source="l1_engine",
        ),
        "network_stake_concentration": FeatureSpec(
            name="network_stake_concentration", window_size=1, warmup_samples=0,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="above",
            description="Largest validator stake / total NETWORK stake (static, epoch-level)",
            equation="max(validator_stakes) / total_network_stake", units="ratio", source="l1_engine",
        ),
        "vote_to_tx_ratio": FeatureSpec(
            name="vote_to_tx_ratio", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="both", description="Ratio of votes to total transactions",
            equation="vote_count / max(tx_count, 1)", units="ratio", source="l1_engine",
        ),
        "consecutive_empty": FeatureSpec(
            name="consecutive_empty", window_size=4096, warmup_samples=500,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="above", description="Maximum consecutive empty slots",
            equation="consecutive_empty_counter", units="slots", source="l1_engine",
        ),
        "vote_delay_variance": FeatureSpec(
            name="vote_delay_variance", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="above", description="Variance of vote delays",
            equation="variance(slot - max(vote_slots))", units="slots²", source="l1_engine",
        ),
        "validator_participation": FeatureSpec(
            name="validator_participation", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="below", description="Fraction of validators participating",
            equation="unique_voters / total_validators", units="ratio", source="l1_engine",
        ),
        "stake_concentration": FeatureSpec(
            name="stake_concentration", window_size=1024, warmup_samples=200,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="above", description="Concentration of stake on dominant validator",
            equation="max(stakes) / total_stake", units="ratio", source="l1_engine",
        ),
        "leader_diversity": FeatureSpec(
            name="leader_diversity", window_size=4096, warmup_samples=500,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="below", description="Diversity of block leaders",
            equation="len(unique_leaders) / len(leader_window)", units="ratio", source="l1_engine",
        ),
        "leader_failure_rate": FeatureSpec(
            name="leader_failure_rate", window_size=4096, warmup_samples=500,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="above", description="Rate of unknown/missing leaders",
            equation="unknown_leaders / len(leader_window)", units="ratio", source="l1_engine",
        ),
        # L2 Features (from l2_slow_engine / fast_builder)
        "vote_concentration": FeatureSpec(
            name="vote_concentration", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="below", description="Concentration of votes on dominant fork",
            equation="max(vote_counts) / total_votes", units="ratio", source="l2_fast_builder",
        ),
        "fork_entropy": FeatureSpec(
            name="fork_entropy", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="above", description="Entropy of vote distribution across forks",
            equation="-sum(p * log(p))", units="bits", source="l2_slow_engine",
        ),
        "vote_entropy": FeatureSpec(
            name="vote_entropy", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="above", description="Entropy of vote distribution across validators",
            equation="-sum(p * log(p))", units="bits", source="l2_slow_engine",
        ),
        "chain_depth": FeatureSpec(
            name="chain_depth", window_size=512, warmup_samples=100,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="above", description="Maximum chain depth in graph",
            equation="max(path_lengths)", units="slots", source="l2_fast_builder",
        ),
        "influence_gini": FeatureSpec(
            name="influence_gini", window_size=1024, warmup_samples=200,
            warning_z=2.0, attack_z=3.0, critical_z=4.0, recovery_z=1.5,
            direction="above", description="Gini coefficient of validator influence",
            equation="gini(validator_influence.values())", units="ratio", source="l2_fast_builder",
        ),
    }

    # STATISTICAL RULES — z-score based, thresholds from FeatureSpec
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
    }

    # ABSOLUTE RULES — protocol-derived thresholds, no z-scores
    ABSOLUTE_RULES: Dict[str, RuleConfig] = {
        "EMPTY_SLOT_RATE_HIGH": RuleConfig(
            rule_id="EMPTY_SLOT_RATE_HIGH", feature="empty_slot_rate", condition=Condition.ABOVE,
            severity_level=SeverityLevel.WARNING, absolute_threshold=0.50,
            description="Empty slot rate exceeds 50% (majority of recent slots empty)",  # Fixed description
            is_absolute=True, metric_path="l1.empty_slot_rate",
        ),
        # REMOVED: FORK_SPLIT based on fork_count (arbitrary threshold, wrong semantics)
        # The old fork_count was really vote_hash_diversity, not true fork count.
        # 
        # NEW: NO_SUPERMAJORITY — protocol-derived threshold from Solana Tower BFT.
        # Solana requires 2/3 stake for finality. Below this = consensus risk.
        "NO_SUPERMAJORITY": RuleConfig(
            rule_id="NO_SUPERMAJORITY", feature="largest_fork_stake_share", condition=Condition.BELOW,
            severity_level=SeverityLevel.ATTACK, absolute_threshold=0.667,
            description="No fork has supermajority stake (< 67%) — consensus risk per Solana protocol",
            requires_votes=True, is_absolute=True, metric_path="l1.largest_fork_stake_share",
        ),
        "CONSENSUS_STALL": RuleConfig(
            rule_id="CONSENSUS_STALL", feature="consecutive_empty", condition=Condition.ABOVE,
            severity_level=SeverityLevel.CRITICAL, absolute_threshold=32.0,  # Was 10.0
            description="Consensus stall: >32 consecutive empty slots (full epoch rotation)",
            is_absolute=True, metric_path="l1.consecutive_empty",
        ),
        "VALIDATOR_PARTICIPATION_LOW": RuleConfig(
            rule_id="VALIDATOR_PARTICIPATION_LOW", feature="validator_participation", condition=Condition.BELOW,
            severity_level=SeverityLevel.ATTACK, absolute_threshold=0.30,  # Was 0.33
            description="Validator participation drops below 30%",
            requires_votes=True, is_absolute=True, metric_path="l1.validator_participation",
        ),
        "FORK_ENTROPY_HIGH": RuleConfig(
            rule_id="FORK_ENTROPY_HIGH", feature="fork_entropy", condition=Condition.ABOVE,
            severity_level=SeverityLevel.WARNING, absolute_threshold=0.5,  # Was 0.01, was ATTACK
            description="Fork entropy >0.5 bits (significant stake split, not minor dissent)",
            is_absolute=True, metric_path="l2.fork_entropy",
        ),
        "VOTE_CONCENTRATION_LOW": RuleConfig(
            rule_id="VOTE_CONCENTRATION_LOW", feature="vote_concentration", condition=Condition.BELOW,
            severity_level=SeverityLevel.WARNING, absolute_threshold=0.5,  # Was 0.7, was ATTACK
            description="Vote concentration below 50% (no majority, serious contention)",
            requires_votes=True, is_absolute=True, metric_path="l2.vote_concentration",
        ),
    }

    # Combined rules for iteration
    RULES: Dict[str, RuleConfig] = {**STATISTICAL_RULES, **ABSOLUTE_RULES}

    SOURCE_MAP = {
        "WARMUP": "warmup",
        "ROLLING": "rolling",
        "HISTORICAL": "historical",
    }

    _THRESHOLD_MAP = {
        SeverityLevel.WARNING: "warning_z",
        SeverityLevel.ATTACK: "attack_z",
        SeverityLevel.CRITICAL: "critical_z",
        SeverityLevel.RECOVERY: "recovery_z",
    }

    def __init__(self):
        self._version = "features_v1.0"
        self._validate_rules()
        logger.info("FeatureRegistry initialized: %s features, %s rules (%s stat + %s abs), version=%s",
                    len(self.FEATURES), len(self.RULES), len(self.STATISTICAL_RULES), len(self.ABSOLUTE_RULES), self._version)

    def _validate_rules(self) -> None:
        """Fail fast on invalid registry configuration."""
        for rule_id, config in self.RULES.items():
            if config.feature and config.feature not in self.FEATURES:
                raise ValueError(f"Rule {rule_id}: feature '{config.feature}' not in FEATURES")
            
            if not config.metric_path:
                raise ValueError(f"Rule {rule_id}: missing metric_path")
            
            parts = config.metric_path.split(".")
            if len(parts) != 2 or parts[0] not in {"l1", "l2", "l3"}:
                raise ValueError(f"Rule {rule_id}: invalid metric_path '{config.metric_path}'")
            
            # Validate threshold ordering: warning < attack < critical
            if config.feature:
                spec = self.FEATURES.get(config.feature)
                if spec:
                    if not (spec.warning_z < spec.attack_z < spec.critical_z):
                        raise ValueError(
                            f"Feature {config.feature}: threshold ordering violated "
                            f"(warning={spec.warning_z}, attack={spec.attack_z}, critical={spec.critical_z})"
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
        """Get z-score threshold for a feature at given severity. Clean mapping, no elif chain."""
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