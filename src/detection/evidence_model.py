"""SolTwin v9.1 — Evidence Model
Immutable contract between ML and downstream components.
Per Bible: Never bypass. Never modify after creation.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from src.core.models import Evidence, L1Record, L2Record, RuleResult

logger = logging.getLogger(__name__)


class EvidenceModel:
    """Produces structured evidence from rule results and ML outputs."""

    def __init__(self):
        self._evidence_history: List[Evidence] = []

    def from_rule_result(
        self,
        result: RuleResult,
        l1: L1Record,
        l2: L2Record,
    ) -> Evidence:
        """Create evidence from rule detector output."""
        # Map stage to attack type
        attack_type = self._stage_to_attack_type(result.stage)

        # Compute uncertainty
        uncertainty = {
            "entropy": l2.vote_entropy,
            "confidence_interval": self._compute_confidence_interval(result),
            "model_disagreement": 0.0,  # No ML yet
        }

        evidence = Evidence(
            attack_type=attack_type,
            severity=result.severity,
            confidence=result.confidence,
            evidence_count=len(result.triggered_rules),
            features=result.features,
            triggered_rules=result.triggered_rules,
            supporting_models=tuple(),  # No ML yet
            slot=result.slot,
            timestamp=datetime.now(timezone.utc),
            validator=None,  # Could be derived from max influence
            uncertainty=uncertainty,
        )

        self._evidence_history.append(evidence)
        return evidence

    def _stage_to_attack_type(self, stage: str) -> str:
        """Map S0-S4 to attack type."""
        mapping = {
            "S0": "HEALTHY",
            "S1": "SMALL_DEVIATION",
            "S2": "SUSPICIOUS",
            "S3": "ATTACK_LIKELY",
            "S4": "CONSENSUS_FAILURE",
        }
        return mapping.get(stage, "UNKNOWN")

    def _compute_confidence_interval(self, result: RuleResult) -> float:
        """Compute confidence interval width based on rule strength."""
        base = 0.1
        if result.confidence == "CRITICAL":
            return base * 0.5
        elif result.confidence == "HIGH":
            return base
        elif result.confidence == "MEDIUM":
            return base * 2
        return base * 5

    def get_latest(self, n: int = 1) -> List[Evidence]:
        """Get latest n evidence records."""
        return self._evidence_history[-n:] if self._evidence_history else []

    def get_for_slot(self, slot: int) -> List[Evidence]:
        """Get all evidence for a slot."""
        return [e for e in self._evidence_history if e.slot == slot]

    def get_by_severity(self, min_severity: float) -> List[Evidence]:
        """Get evidence above severity threshold."""
        return [e for e in self._evidence_history if e.severity >= min_severity]

    def reset(self) -> None:
        """Clear evidence history."""
        self._evidence_history.clear()
        logger.info("EvidenceModel reset complete")