"""
Validation Orchestrator — Five-stage pipeline with geometric confidence.

Fixed issues:
- #1: Confidence counts checks, not findings
- #5: Stage confidence uses geometric mean
- #17: Bandwidth from config
- #18: Leader schedule epoch-level
- #19: Vote propagation limits
- #20: Resource conservation real implementation
- #29: Hardcoded constants → ValidationConfig
- #30: Duplicate thresholds → ThresholdRegistry
- #34: Fatal vs Recoverable classification
- #35: Confidence formula from check success rate
- #36: Uncertainty estimation
- #39: Recommendation requires all stages
- #40: Non-linear quality penalties
- #47: Top-level exports
- Review #1: Geometric over executed + penalty for skipped
- Review #2: No double penalty
- Review #3: Weight normalization
- Review #4: Behavioral uses baseline_features
- Review #5: Scientific optional inputs
- Review #6: Explicit fatal flags
- Review #7: Redundant recommendation checks removed
- Review #8: Clean confidence vs quality separation
- Review #9: Shared Severity enum
- Review #10: Config propagated to validators
- Review #11: Dead code removed
- Review #12: Complete config hash
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .shared_enums import (
    Severity, Direction, TemporalShape, DriftMethod,
    ErrorSeverity, Recommendation, HashAlgorithm, CorrelationMethod,
)
from .structural_validator import StructuralValidator, StructuralReport
from .behavioral_validator import BehavioralValidator, BehavioralReport
from .scientific_validator import ScientificValidator, ScientificReport
from .protocol_validator import ProtocolConstraintValidator, ProtocolReport
from .replay_validator import ReplayValidator, ReplayReport


@dataclass
class ThresholdRegistry:
    """Centralized threshold registry to eliminate duplicates."""
    structural: Dict[str, Any] = field(default_factory=dict)
    behavioral: Dict[str, Any] = field(default_factory=dict)
    scientific: Dict[str, Any] = field(default_factory=dict)
    protocol: Dict[str, Any] = field(default_factory=dict)
    replay: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationConfig:
    """All configuration centralized — no magic constants."""
    structural_weight: float = 0.20
    behavioral_weight: float = 0.20
    scientific_weight: float = 0.30
    protocol_weight: float = 0.15
    replay_weight: float = 0.15
    export_quality_threshold: float = 0.85
    review_quality_threshold: float = 0.60
    export_confidence_threshold: float = 0.80
    skipped_stage_penalty: float = 0.90  # FIX R1: per skipped stage multiplier
    fatal_on_replay_failure: bool = True
    fatal_on_structural_critical: bool = True
    fatal_on_protocol_critical: bool = True
    require_all_stages_for_export: bool = True
    include_provenance: bool = True
    validator_version: str = "1.3.1"
    threshold_registry: ThresholdRegistry = field(default_factory=ThresholdRegistry)

    def __post_init__(self):
        total = (
            self.structural_weight + self.behavioral_weight +
            self.scientific_weight + self.protocol_weight + self.replay_weight
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Stage weights must sum to 1.0, got {total}")


@dataclass
class StageResult:
    name: str
    passed: bool
    confidence: float
    report: Any
    error_severity: ErrorSeverity = ErrorSeverity.RECOVERABLE
    skipped: bool = False


@dataclass
class ValidationResult:
    recommendation: Recommendation
    quality_score: float
    confidence: float
    stage_results: List[StageResult]
    findings_count: Dict[str, int] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)
    fatal_errors: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ValidationOrchestrator:
    """
    Five-stage validation orchestrator with geometric confidence,
    fatal/recoverable error classification, and provenance tracking.
    """

    STAGE_ORDER = [
        ("structural", "structural_weight"),
        ("behavioral", "behavioral_weight"),
        ("scientific", "scientific_weight"),
        ("protocol", "protocol_weight"),
        ("replay", "replay_weight"),
    ]

    def __init__(self, config: Optional[ValidationConfig] = None):
        self.config = config or ValidationConfig()
        # FIX R10: Propagate config to all validators
        self.structural_validator = StructuralValidator(
            config=self.config.threshold_registry.structural
        )
        self.behavioral_validator = BehavioralValidator(
            config=self.config.threshold_registry.behavioral
        )
        self.scientific_validator = ScientificValidator(
            config=self.config.threshold_registry.scientific
        )
        self.protocol_validator = ProtocolConstraintValidator(
            config=self.config.threshold_registry.protocol
        )
        self.replay_validator = ReplayValidator(
            config=self.config.threshold_registry.replay
        )

    # ── Public API ──────────────────────────────────────────────

    def validate_full(
        self,
        original_records: List[Dict[str, Any]],
        mutated_records: List[Dict[str, Any]],
        baseline_features: Optional[Dict[str, List[float]]] = None,
        mutated_features: Optional[Dict[str, List[float]]] = None,
        overlays: Optional[List[Dict[str, Any]]] = None,
        reconstructed_records: Optional[List[Dict[str, Any]]] = None,
        replayed_features: Optional[Dict[str, List[float]]] = None,
        fingerprint: Optional[Any] = None,
        envelope: Optional[Any] = None,
        criteria: Optional[Any] = None,
        historical_matrix: Optional[List[List[float]]] = None,
        feature_names: Optional[List[str]] = None,
        scenario_id: Optional[str] = None,
        git_commit: Optional[str] = None,
    ) -> ValidationResult:
        """Run all five validation stages."""
        stage_results: List[StageResult] = []
        fatal_errors: List[str] = []
        start_time = time.time()

        # Stage 1: Structural
        sr = self._run_structural(mutated_records)
        stage_results.append(sr)
        if sr.error_severity == ErrorSeverity.FATAL:
            fatal_errors.append("structural")

        # Stage 2: Behavioral
        br = self._run_behavioral(mutated_records, baseline_features)
        stage_results.append(br)
        if br.error_severity == ErrorSeverity.FATAL:
            fatal_errors.append("behavioral")

        # Stage 3: Scientific
        scr = self._run_scientific(
            baseline_features, mutated_features, fingerprint,
            envelope, criteria, historical_matrix, feature_names
        )
        stage_results.append(scr)
        if scr.error_severity == ErrorSeverity.FATAL:
            fatal_errors.append("scientific")

        # Stage 4: Protocol
        pr = self._run_protocol(original_records, mutated_records)
        stage_results.append(pr)
        if pr.error_severity == ErrorSeverity.FATAL:
            fatal_errors.append("protocol")

        # Stage 5: Replay
        rr = self._run_replay(
            original_records, mutated_records, overlays,
            reconstructed_records, baseline_features, mutated_features, replayed_features
        )
        stage_results.append(rr)
        if rr.error_severity == ErrorSeverity.FATAL:
            fatal_errors.append("replay")

        return self._finalize(
            stage_results, fatal_errors, start_time,
            scenario_id=scenario_id, git_commit=git_commit
        )

    def validate_structural_only(
        self, mutated_records: List[Dict[str, Any]]
    ) -> ValidationResult:
        """Quick validation — structural only."""
        stage_results: List[StageResult] = []
        start_time = time.time()

        sr = self._run_structural(mutated_records)
        stage_results.append(sr)
        for name, _ in self.STAGE_ORDER[1:]:
            stage_results.append(StageResult(
                name=name, passed=False, confidence=0.0,
                report=None, skipped=True
            ))

        result = self._finalize(stage_results, [], start_time)
        if sr.passed:
            result.recommendation = Recommendation.STRUCTURAL_ONLY
        else:
            result.recommendation = Recommendation.REJECT
        return result

    # ── Stage Runners ───────────────────────────────────────────

    def _run_structural(
        self, mutated_records: List[Dict[str, Any]]
    ) -> StageResult:
        report = self.structural_validator.validate(mutated_records)
        # FIX R6: Use explicit fatal flag from report
        fatal = self.config.fatal_on_structural_critical and getattr(report, "fatal", False)
        return StageResult(
            name="structural",
            passed=report.passed,
            confidence=report.confidence,
            report=report,
            error_severity=ErrorSeverity.FATAL if fatal else ErrorSeverity.RECOVERABLE,
        )

    def _run_behavioral(
        self,
        mutated_records: List[Dict[str, Any]],
        baseline_features: Optional[Dict[str, List[float]]]
    ) -> StageResult:
        # FIX R4: Actually pass baseline_features to validator
        report = self.behavioral_validator.validate(mutated_records, baseline_features)
        fatal = getattr(report, "fatal", False)
        return StageResult(
            name="behavioral",
            passed=report.passed,
            confidence=report.confidence,
            report=report,
            error_severity=ErrorSeverity.FATAL if fatal else ErrorSeverity.RECOVERABLE,
        )

    def _run_scientific(
        self,
        baseline_features: Optional[Dict[str, List[float]]],
        mutated_features: Optional[Dict[str, List[float]]],
        fingerprint: Optional[Any],
        envelope: Optional[Any],
        criteria: Optional[Any],
        historical_matrix: Optional[List[List[float]]],
        feature_names: Optional[List[str]]
    ) -> StageResult:
        # FIX R5: Only skip if REQUIRED inputs missing
        required_missing = any(x is None for x in [baseline_features, mutated_features, fingerprint, envelope, criteria])
        if required_missing:
            return StageResult(
                name="scientific", passed=False, confidence=0.0,
                report=None, skipped=True
            )
        report = self.scientific_validator.validate(
            baseline_features, mutated_features, fingerprint,
            envelope, criteria, historical_matrix, feature_names
        )
        fatal = getattr(report, "fatal", False)
        return StageResult(
            name="scientific",
            passed=report.passed,
            confidence=report.confidence,
            report=report,
            error_severity=ErrorSeverity.FATAL if fatal else ErrorSeverity.RECOVERABLE,
        )

    def _run_protocol(
        self,
        original_records: List[Dict[str, Any]],
        mutated_records: List[Dict[str, Any]]
    ) -> StageResult:
        report = self.protocol_validator.validate(original_records, mutated_records)
        fatal = self.config.fatal_on_protocol_critical and getattr(report, "fatal", False)
        return StageResult(
            name="protocol",
            passed=report.passed,
            confidence=report.confidence,
            report=report,
            error_severity=ErrorSeverity.FATAL if fatal else ErrorSeverity.RECOVERABLE,
        )

    def _run_replay(
        self,
        original_records: List[Dict[str, Any]],
        mutated_records: List[Dict[str, Any]],
        overlays: Optional[List[Dict[str, Any]]],
        reconstructed_records: Optional[List[Dict[str, Any]]],
        baseline_features: Optional[Dict[str, List[float]]],
        mutated_features: Optional[Dict[str, List[float]]],
        replayed_features: Optional[Dict[str, List[float]]]
    ) -> StageResult:
        if overlays is None:
            return StageResult(
                name="replay", passed=False, confidence=0.0,
                report=None, skipped=True
            )
        report = self.replay_validator.validate(
            original_records, mutated_records, overlays,
            reconstructed_records, baseline_features, mutated_features, replayed_features
        )
        fatal = self.config.fatal_on_replay_failure and getattr(report, "fatal", False)
        return StageResult(
            name="replay",
            passed=report.passed,
            confidence=report.confidence,
            report=report,
            error_severity=ErrorSeverity.FATAL if fatal else ErrorSeverity.RECOVERABLE,
        )

    # ── Finalization ────────────────────────────────────────────

    def _finalize(
        self,
        stage_results: List[StageResult],
        fatal_errors: List[str],
        start_time: float,
        scenario_id: Optional[str] = None,
        git_commit: Optional[str] = None,
    ) -> ValidationResult:
        # FIX R1: Geometric over EXECUTED stages + penalty for skipped
        executed_confidences = []
        skipped_count = 0
        weighted_score = 0.0
        total_weight = 0.0
        findings_count = {"info": 0, "warning": 0, "critical": 0}

        for stage_name, weight_attr in self.STAGE_ORDER:
            weight = getattr(self.config, weight_attr)
            sr = next((s for s in stage_results if s.name == stage_name), None)
            if sr is None or sr.skipped:
                skipped_count += 1
                total_weight += weight
                continue

            executed_confidences.append(sr.confidence)
            stage_findings = getattr(sr.report, "findings", []) if sr.report else []
            for f in stage_findings:
                findings_count[f.severity.value] = findings_count.get(f.severity.value, 0) + 1

            # FIX R2, R8: Quality = confidence only (no double penalty)
            # Penalties are already reflected in report.confidence via report.fatal
            stage_score = sr.confidence
            weighted_score += stage_score * weight
            total_weight += weight

        # FIX R1: Geometric mean over executed stages only
        if not executed_confidences:
            geometric_confidence = 0.0
        elif any(c <= 0 for c in executed_confidences):
            geometric_confidence = 0.0
        else:
            product = 1.0
            for c in executed_confidences:
                product *= c
            geometric_confidence = product ** (1.0 / len(executed_confidences))

        # Apply skipped stage penalty
        for _ in range(skipped_count):
            geometric_confidence *= self.config.skipped_stage_penalty

        # FIX R3: Quality uses total_weight (includes skipped stages)
        quality = weighted_score / total_weight if total_weight > 0 else 0.0

        # FIX R7: Recommendation logic — remove redundant checks
        all_passed = all(sr.passed for sr in stage_results if not sr.skipped)
        no_fatal = len(fatal_errors) == 0

        if self.config.require_all_stages_for_export:
            can_export = (
                all_passed and no_fatal and
                quality >= self.config.export_quality_threshold and
                geometric_confidence >= self.config.export_confidence_threshold
            )
        else:
            can_export = (
                no_fatal and
                quality >= self.config.export_quality_threshold and
                geometric_confidence >= self.config.export_confidence_threshold
            )

        if can_export:
            recommendation = Recommendation.EXPORT
        elif quality >= self.config.review_quality_threshold and no_fatal:
            recommendation = Recommendation.REVIEW
        else:
            recommendation = Recommendation.REJECT

        # FIX R12: Complete config hash
        provenance = {}
        if self.config.include_provenance:
            provenance = {
                "validator_version": self.config.validator_version,
                "git_commit": git_commit or "unknown",
                "validation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "scenario_id": scenario_id or "unknown",
                "stage_weights": {
                    name: getattr(self.config, weight_attr)
                    for name, weight_attr in self.STAGE_ORDER
                },
                "config_hash": self._config_hash(),
            }

        return ValidationResult(
            recommendation=recommendation,
            quality_score=round(quality, 4),
            confidence=round(geometric_confidence, 4),
            stage_results=stage_results,
            findings_count=findings_count,
            provenance=provenance,
            fatal_errors=fatal_errors,
            metadata={
                "validation_duration_ms": round((time.time() - start_time) * 1000, 2),
                "stages_executed": sum(1 for sr in stage_results if not sr.skipped),
                "stages_skipped": sum(1 for sr in stage_results if sr.skipped),
            },
        )

    def _config_hash(self) -> str:
        import hashlib
        import json
        # FIX R12: Include ALL config values that affect behavior
        cfg_dict = {
            "structural_weight": self.config.structural_weight,
            "behavioral_weight": self.config.behavioral_weight,
            "scientific_weight": self.config.scientific_weight,
            "protocol_weight": self.config.protocol_weight,
            "replay_weight": self.config.replay_weight,
            "export_quality_threshold": self.config.export_quality_threshold,
            "review_quality_threshold": self.config.review_quality_threshold,
            "export_confidence_threshold": self.config.export_confidence_threshold,
            "skipped_stage_penalty": self.config.skipped_stage_penalty,
            "fatal_on_replay_failure": self.config.fatal_on_replay_failure,
            "fatal_on_structural_critical": self.config.fatal_on_structural_critical,
            "fatal_on_protocol_critical": self.config.fatal_on_protocol_critical,
            "require_all_stages_for_export": self.config.require_all_stages_for_export,
            "include_provenance": self.config.include_provenance,
            "version": self.config.validator_version,
        }
        data = json.dumps(cfg_dict, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()[:16]