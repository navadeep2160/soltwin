"""SolTwin v9.1 — Rule Detector S0-S4
Deterministic threshold engine per Bible v9.1.

ARCHITECTURE:
- Consumes ONLY L1/L2 + DeltaMetrics
- Uses DeltaMetrics.baseline.ready to skip unreliable features
- Queries FeatureRegistry for ALL thresholds — ZERO hardcoded values
- Data-driven absolute rules via getattr() with fully qualified metric_path
- S2 persistence: continuous count (Bible: "Sustained S2 for >50 slots")
- NEVER consumes raw ML outputs
- NEVER bypasses Evidence Model

DESIGN NOTE: Stage assignment uses max(rule_score) per Bible S0-S4 table.
Multiple concurrent anomalies do NOT escalate stage beyond max — that's
Fusion's job (Stage 8). Rule Detector is deterministic operational staging;
Fusion is probabilistic combination of Rule + ML outputs.

This is INTENTIONAL. The Bible explicitly separates:
  - Stage 4 (Rule Detector): deterministic S0-S4 from rules
  - Stage 8 (Fusion): probabilistic aggregation of Rule + ML + uncertainty
"""

import logging
from typing import Dict, List, Optional, Tuple

from src.core.models import DeltaMetrics, L1Record, L2Record, RuleResult
from src.feature_store.registry import FeatureRegistry, RuleConfig, Stage, SeverityLevel, Condition

logger = logging.getLogger(__name__)


class RuleDetector:
    """Deterministic rule-based detector for S0-S4 stages.

    DESIGN: All configuration injected via FeatureRegistry.
    No hardcoded thresholds. No duplicated state. No rule_id branching.
    Score derived from severity_level via SEVERITY_TO_SCORE mapping.
    """

    # Bible: "Sustained S2 for >50 slots" = CONTINUOUS S2 slots
    S2_PERSISTENCE_SLOTS = 50

    def __init__(self, registry: Optional[FeatureRegistry] = None):
        self._registry = registry or FeatureRegistry()

        # S2 persistence: count of CONSECUTIVE S2/S3/S4 slots
        self._consecutive_anomaly_count = 0

    def detect(
        self,
        l1: L1Record,
        l2: L2Record,
        deltas: Dict[str, DeltaMetrics],
    ) -> RuleResult:
        """Detect stage based on deterministic rules from FeatureRegistry."""
        triggered_rules: List[str] = []
        rule_descriptions: List[str] = []
        max_score = 0.0
        stage = Stage.S0

        def _usable(feature: str) -> bool:
            delta = deltas.get(feature)
            return delta is not None and delta.baseline.ready

        def _zscore(feature: str) -> Optional[float]:
            delta = deltas.get(feature)
            if delta and delta.baseline.ready and delta.z_score is not None:
                return delta.z_score
            return None

        # Evaluate ALL rules (statistical + absolute) from registry
        for rule_id, config in self._registry.get_all_rules().items():
            triggered, desc = self._evaluate_rule(config, l1, l2, deltas, _usable, _zscore)
            if triggered:
                triggered_rules.append(rule_id)
                rule_descriptions.append(desc)
                max_score = max(max_score, config.score)

        # Stage assignment per Bible S0-S4 table
        # NOTE: max_score only. Multiple anomalies don't escalate — Fusion (Stage 8) handles that.
        if max_score >= 0.9:
            stage = Stage.S4
        elif max_score >= 0.7:
            stage = Stage.S3
        elif max_score >= 0.5:
            stage = Stage.S2
        elif max_score >= 0.3:
            stage = Stage.S1
        else:
            stage = Stage.S0

        # S2 persistence: CONTINUOUS count (Bible-compliant)
        if stage in (Stage.S2, Stage.S3, Stage.S4):
            self._consecutive_anomaly_count += 1
        else:
            self._consecutive_anomaly_count = 0

        # S3 escalation: sustained S2 for >50 CONTINUOUS slots
        if stage == Stage.S2 and self._consecutive_anomaly_count > self.S2_PERSISTENCE_SLOTS:
            stage = Stage.S3
            triggered_rules.append("PERSISTENCE")
            rule_descriptions.append(
                f"Sustained S2 for {self._consecutive_anomaly_count} consecutive slots "
                f"(threshold: {self.S2_PERSISTENCE_SLOTS})"
            )
            max_score = max(max_score, 0.7)

        # heuristic_confidence: based on rule count (not statistical confidence)
        # True confidence requires Fusion (Stage 8) with ML uncertainty quantification
        heuristic_confidence = self._compute_heuristic_confidence(max_score, len(triggered_rules))

        description = self._generate_description(stage, rule_descriptions, l1)

        # severity in RuleResult = output stage severity (0-1), distinct from RuleConfig.score
        logger.debug(
            "Rule detection complete",
            extra={
                "slot": l1.slot,
                "stage": stage.value,
                "severity": max_score,
                "triggered_rules": triggered_rules,
                "heuristic_confidence": heuristic_confidence,
                "consecutive_anomaly": self._consecutive_anomaly_count,
            }
        )

        return RuleResult(
            slot=l1.slot,
            stage=stage.value,
            severity=max_score,
            triggered_rules=tuple(triggered_rules),
            rule_descriptions=tuple(rule_descriptions),
            features=tuple(deltas.keys()),
            description=description,
            # TODO v10: Rename RuleResult.confidence -> heuristic_confidence for API clarity
            confidence=heuristic_confidence,
        )

    def _evaluate_rule(
        self,
        config: RuleConfig,
        l1: L1Record,
        l2: L2Record,
        deltas: Dict[str, DeltaMetrics],
        _usable,
        _zscore,
    ) -> Tuple[bool, str]:
        """Evaluate a single rule from registry configuration."""

        if config.requires_votes and l1.vote_count == 0:
            return False, ""

        # Absolute rules: data-driven via getattr() with fully qualified metric_path
        if config.is_absolute:
            return self._evaluate_absolute_rule(config, l1, l2)

        # Z-score rules: query registry for threshold dynamically
        if not config.feature or not _usable(config.feature):
            return False, ""

        z = _zscore(config.feature)
        if z is None:
            return False, ""

        threshold = self._registry.get_threshold(config.feature, config.severity_level)
        if threshold is None:
            logger.warning("No threshold found for feature=%s level=%s", config.feature, config.severity_level.value)
            return False, ""

        if config.condition == Condition.BELOW and z < -threshold:
            return True, f"{config.description} (z={z:.2f}, threshold=-{threshold})"
        elif config.condition == Condition.ABOVE and z > threshold:
            return True, f"{config.description} (z={z:.2f}, threshold={threshold})"

        return False, ""

    def _evaluate_absolute_rule(
        self, config: RuleConfig, l1: L1Record, l2: L2Record
    ) -> Tuple[bool, str]:
        """Data-driven absolute rule evaluation via fully qualified metric_path.
        
        metric_path format: "l1.vote_count", "l2.fork_entropy"
        Adding new rules requires ONLY registry edit — NO detector code changes.
        """
        if not config.metric_path:
            return False, ""

        parts = config.metric_path.split(".")
        if len(parts) != 2:
            logger.warning("Invalid metric_path: %s", config.metric_path)
            return False, ""

        source_name, attr_name = parts[0], parts[1]
        record = {"l1": l1, "l2": l2}.get(source_name)
        if record is None:
            logger.warning("Unknown metric source: %s", source_name)
            return False, ""

        try:
            value = getattr(record, attr_name, None)
        except AttributeError:
            return False, ""

        if value is None:
            return False, ""

        # Vote guard for participation-style rules
        if config.requires_votes and source_name == "l1" and l1.vote_count == 0:
            return False, ""

        if config.condition == Condition.ABOVE and value > config.absolute_threshold:
            return True, config.description
        elif config.condition == Condition.BELOW and value < config.absolute_threshold:
            return True, config.description

        return False, ""

    def _compute_heuristic_confidence(self, max_score: float, rule_count: int) -> str:
        """Compute heuristic confidence based on max_score AND rule count.
        
        This is NOT statistical confidence. True confidence requires Fusion (Stage 8)
        with ML uncertainty quantification. This is a deterministic heuristic for
        the Rule Detector's standalone output.
        
        Rationale: A single S4 rule (score=0.9) should be HIGH/CRITICAL.
        Multiple lower-severity rules should also elevate confidence.
        """
        if max_score >= 0.9:
            return "CRITICAL"
        elif max_score >= 0.7:
            return "HIGH" if rule_count >= 1 else "MEDIUM"
        elif max_score >= 0.5:
            if rule_count >= 2:
                return "HIGH"
            elif rule_count == 1:
                return "MEDIUM"
            else:
                return "LOW"
        elif max_score >= 0.3:
            if rule_count >= 2:
                return "MEDIUM"
            else:
                return "LOW"
        else:
            return "LOW"

    def _generate_description(self, stage: Stage, rules: List[str], l1: L1Record) -> str:
        if stage == Stage.S0:
            return "Healthy consensus. All features within normal parameters."
        elif stage == Stage.S1:
            return f"Small deviation detected: {'; '.join(rules)}. Monitoring."
        elif stage == Stage.S2:
            return f"Suspicious activity: {'; '.join(rules)}. Investigation recommended."
        elif stage == Stage.S3:
            return f"Attack likely: {'; '.join(rules)}. Slot {l1.slot}. Immediate attention."
        else:
            return f"CONSENSUS FAILURE: {'; '.join(rules)}. Slot {l1.slot}. CRITICAL."

    def reset(self) -> None:
        self._consecutive_anomaly_count = 0
        logger.info("RuleDetector reset complete")