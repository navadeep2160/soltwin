"""Scenario Engine scenario validator.

Validates typed ScenarioConfig objects against catalog entries. No raw
Dict[str, Any] --- all configs are parsed into typed dataclasses first.

Produces a standardized ValidationReport with derived properties (no
redundant state).

Plugin-based architecture (Fix #9): validators are modular, orchestrated
by ScenarioValidator. Each plugin validates one aspect and returns
findings.

References:
    - Scenario Engine v1.3 Spec: Section 7 (Three-Stage Validation)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Protocol

from ..version import SCHEMA_VERSION, VALIDATION_VERSION
from .scenario_catalog import CatalogEntry, ScenarioCatalog

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums (Fix #8: typed instead of raw strings)
# ---------------------------------------------------------------------------

class ValidationSeverity(Enum):
    """Severity levels for validation findings."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class ExpectedDirection(Enum):
    """Valid expected direction values for success criteria."""
    INCREASE = "increase"
    DECREASE = "decrease"
    CHANGE = "change"
    STABLE = "stable"


class OperationType(Enum):
    """Types of protocol operations."""
    DELAY_VOTES = "DelayValidatorVotes"
    SUPPRESS_LEADER = "SuppressLeaderBlock"
    DROP_VOTES = "DropValidatorVotes"
    DROP_LOW_STAKE = "DropLowStakeValidatorVotes"
    DROP_RANDOM = "DropRandomValidatorVotes"
    SPLIT_HASHES = "SplitVoteHashes"
    INCREASE_TX = "IncreaseNonVoteTransactions"
    DELAY_LANDING = "DelayVoteLanding"
    VOTE_LATENCY_SHIFT = "VoteLatencyShift"
    LEADER_FAILURE = "LeaderFailure"
    SMALL_VALIDATOR_SHUTDOWN = "SmallValidatorShutdown"


class OperationTarget(Enum):
    """Valid mutation targets for operations."""
    VOTE_SLOTS = "vote_slots"
    LATENCY_MS = "latency_ms"
    BLOCKHASH = "blockhash"
    IS_EMPTY = "is_empty"
    VOTE_TXS = "vote_txs"
    VOTE_HASH = "vote_hash"
    TX_COUNT = "tx_count"


# ---------------------------------------------------------------------------
# Typed Configuration Models (replace Dict[str, Any])
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SeverityProfile:
    """Typed severity profile configuration.

    Fix #4: Now actually used by ScenarioConfig instead of raw string.
    """
    intensity_range: Tuple[float, float] = (0.0, 1.0)
    coverage_range: Tuple[float, float] = (0.0, 1.0)
    duration_slots: int = 100

    def __post_init__(self):
        """Validate range tuples contain exactly 2 numeric values."""
        for name, rng in [("intensity_range", self.intensity_range),
                          ("coverage_range", self.coverage_range)]:
            if len(rng) != 2:
                raise ValueError(f"{name} must have exactly 2 values, got {len(rng)}")
            if not all(isinstance(v, (int, float)) for v in rng):
                raise ValueError(f"{name} values must be numeric")
            if rng[0] > rng[1]:
                raise ValueError(f"{name}: min ({rng[0]}) > max ({rng[1]})")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SeverityProfile:
        """Parse from dictionary with validation."""
        ir = data.get("intensity_range", [0.0, 1.0])
        cr = data.get("coverage_range", [0.0, 1.0])
        return cls(
            intensity_range=tuple(ir) if isinstance(ir, list) else ir,
            coverage_range=tuple(cr) if isinstance(cr, list) else cr,
            duration_slots=data.get("duration_slots", 100),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "intensity_range": list(self.intensity_range),
            "coverage_range": list(self.coverage_range),
            "duration_slots": self.duration_slots,
        }


@dataclass(frozen=True, slots=True)
class OperationConfig:
    """Typed operation configuration.

    Fix #3: Strongly typed operation parameters instead of Dict[str, Any].
    """
    name: OperationType
    target: OperationTarget
    params: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> OperationConfig:
        """Parse from dictionary."""
        name_str = data["name"]
        # Handle both enum and string for flexibility
        try:
            name = OperationType(name_str) if isinstance(name_str, str) else name_str
        except ValueError:
            raise ValueError(f"Unknown operation type: {name_str!r}")

        target_str = data.get("target", "")
        try:
            target = OperationTarget(target_str) if isinstance(target_str, str) else target_str
        except ValueError:
            raise ValueError(f"Unknown operation target: {target_str!r}")

        return cls(
            name=name,
            target=target,
            params=data.get("params", {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "name": self.name.value,
            "target": self.target.value,
            "params": dict(self.params),
        }


@dataclass(frozen=True, slots=True)
class InvariantConfig:
    """Typed invariant configuration."""
    must_change: Tuple[str, ...] = field(default_factory=tuple)
    must_not_change: Tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> InvariantConfig:
        return cls(
            must_change=tuple(data.get("must_change", [])),
            must_not_change=tuple(data.get("must_not_change", [])),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "must_change": list(self.must_change),
            "must_not_change": list(self.must_not_change),
        }


@dataclass(frozen=True, slots=True)
class SuccessCriteria:
    """Typed success criteria configuration."""
    primary_feature: str = ""
    expected_direction: ExpectedDirection = ExpectedDirection.CHANGE
    threshold: float = 0.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SuccessCriteria:
        direction_str = data.get("expected_direction", "change")
        try:
            direction = ExpectedDirection(direction_str) if isinstance(direction_str, str) else direction_str
        except ValueError:
            direction = ExpectedDirection.CHANGE

        return cls(
            primary_feature=data.get("primary_feature", ""),
            expected_direction=direction,
            threshold=data.get("threshold", 0.0),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary_feature": self.primary_feature,
            "expected_direction": self.expected_direction.value,
            "threshold": self.threshold,
        }


@dataclass(frozen=True, slots=True)
class DocumentationConfig:
    """Typed documentation configuration."""
    limitations: Tuple[str, ...] = field(default_factory=tuple)
    honest_label: str = ""
    notes: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DocumentationConfig:
        return cls(
            limitations=tuple(data.get("limitations", [])),
            honest_label=data.get("honest_label", ""),
            notes=data.get("notes", ""),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "limitations": list(self.limitations),
            "honest_label": self.honest_label,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Fully typed scenario configuration.

    Replaces raw Dict[str, Any] from YAML loader.
    Fix #4: SeverityProfile is now a first-class field, not a raw string.
    """
    scenario_id: str
    family: str
    version: str = "1.3.0"
    schema_version: str = SCHEMA_VERSION
    requires: Tuple[str, ...] = field(default_factory=tuple)
    invariants: InvariantConfig = field(default_factory=InvariantConfig)
    protocol_operations: Tuple[OperationConfig, ...] = field(default_factory=tuple)
    severity_profile: SeverityProfile = field(default_factory=SeverityProfile)
    success_criteria: SuccessCriteria = field(default_factory=SuccessCriteria)
    documentation: DocumentationConfig = field(default_factory=DocumentationConfig)
    assumptions: Tuple[Dict[str, Any], ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ScenarioConfig:
        """Parse raw YAML dict into typed ScenarioConfig."""
        # Parse severity_profile: can be string (legacy) or dict (new)
        severity_data = data.get("severity_profile", {})
        if isinstance(severity_data, str):
            # Legacy: severity_profile was a string like "moderate"
            severity_profile = SeverityProfile()  # default
        else:
            severity_profile = SeverityProfile.from_dict(severity_data)

        ops = tuple(
            OperationConfig.from_dict(o)
            for o in data.get("protocol_operations", [])
        )

        return cls(
            scenario_id=data.get("scenario_id", ""),
            family=data.get("family", ""),
            version=data.get("version", "1.3.0"),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            requires=tuple(data.get("requires", [])),
            invariants=InvariantConfig.from_dict(data.get("invariants", {})),
            protocol_operations=ops,
            severity_profile=severity_profile,
            success_criteria=SuccessCriteria.from_dict(data.get("success_criteria", {})),
            documentation=DocumentationConfig.from_dict(data.get("documentation", {})),
            assumptions=tuple(data.get("assumptions", [])),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "scenario_id": self.scenario_id,
            "family": self.family,
            "version": self.version,
            "schema_version": self.schema_version,
            "requires": list(self.requires),
            "invariants": self.invariants.to_dict(),
            "protocol_operations": [o.to_dict() for o in self.protocol_operations],
            "severity_profile": self.severity_profile.to_dict(),
            "success_criteria": self.success_criteria.to_dict(),
            "documentation": self.documentation.to_dict(),
            "assumptions": list(self.assumptions),
        }


# ---------------------------------------------------------------------------
# Validation Plugin Protocol (Fix #9: plugin-based architecture)
# ---------------------------------------------------------------------------

class ValidationPlugin(Protocol):
    """Protocol for validation plugins.

    Each plugin validates one aspect of a scenario config.
    The ScenarioValidator orchestrates all plugins.
    """

    def validate(
        self,
        config: ScenarioConfig,
        catalog_entry: CatalogEntry,
    ) -> List[Tuple[ValidationSeverity, str]]:
        """Validate one aspect and return findings.

        Returns:
            List of (severity, message) tuples
        """
        ...


# ---------------------------------------------------------------------------
# Built-in Validation Plugins
# ---------------------------------------------------------------------------

class PrimitiveValidator:
    """Validates that required primitives are documented."""

    def validate(
        self,
        config: ScenarioConfig,
        catalog_entry: CatalogEntry,
    ) -> List[Tuple[ValidationSeverity, str]]:
        findings: List[Tuple[ValidationSeverity, str]] = []
        config_primitives = set(config.requires)
        catalog_primitives = set(catalog_entry.primitives)

        missing = catalog_primitives - config_primitives
        if missing:
            findings.append((
                ValidationSeverity.ERROR,
                f"Missing required primitives: {sorted(missing)}"
            ))

        extra = config_primitives - catalog_primitives
        if extra:
            findings.append((
                ValidationSeverity.WARNING,
                f"Extra primitives not in catalog: {sorted(extra)}"
            ))

        return findings


class OperationValidator:
    """Validates that operations are well-formed."""

    def validate(
        self,
        config: ScenarioConfig,
        catalog_entry: CatalogEntry,
    ) -> List[Tuple[ValidationSeverity, str]]:
        findings: List[Tuple[ValidationSeverity, str]] = []

        if not config.protocol_operations:
            findings.append((
                ValidationSeverity.WARNING,
                "No protocol_operations defined"
            ))
            return findings

        for i, op in enumerate(config.protocol_operations):
            if not op.name:
                findings.append((
                    ValidationSeverity.ERROR,
                    f"Operation {i}: missing name"
                ))
            if not op.target:
                findings.append((
                    ValidationSeverity.WARNING,
                    f"Operation {i} ({op.name.value}): missing target"
                ))

        return findings


class InvariantValidator:
    """Validates invariant definitions."""

    def validate(
        self,
        config: ScenarioConfig,
        catalog_entry: CatalogEntry,
    ) -> List[Tuple[ValidationSeverity, str]]:
        findings: List[Tuple[ValidationSeverity, str]] = []

        must_change = set(config.invariants.must_change)
        must_not_change = set(config.invariants.must_not_change)

        overlap = must_change & must_not_change
        if overlap:
            findings.append((
                ValidationSeverity.CRITICAL,
                f"Invariant conflict: features in both must_change and "
                f"must_not_change: {sorted(overlap)}"
            ))

        invalid_must_change = must_change - set(catalog_entry.expected_features)
        if invalid_must_change:
            findings.append((
                ValidationSeverity.WARNING,
                f"must_change features not in expected_features: "
                f"{sorted(invalid_must_change)}"
            ))

        return findings


class SuccessCriteriaValidator:
    """Validates success criteria."""

    def validate(
        self,
        config: ScenarioConfig,
        catalog_entry: CatalogEntry,
    ) -> List[Tuple[ValidationSeverity, str]]:
        findings: List[Tuple[ValidationSeverity, str]] = []

        criteria = config.success_criteria

        if not criteria.primary_feature:
            findings.append((
                ValidationSeverity.ERROR,
                "success_criteria missing primary_feature"
            ))
        elif not catalog_entry.supports_feature(criteria.primary_feature):
            findings.append((
                ValidationSeverity.WARNING,
                f"primary_feature {criteria.primary_feature!r} not in "
                f"expected_features for this family"
            ))

        if criteria.expected_direction not in ExpectedDirection:
            findings.append((
                ValidationSeverity.ERROR,
                f"Invalid expected_direction: {criteria.expected_direction.value!r}"
            ))

        return findings


class DocumentationValidator:
    """Validates documentation completeness."""

    def validate(
        self,
        config: ScenarioConfig,
        catalog_entry: CatalogEntry,
    ) -> List[Tuple[ValidationSeverity, str]]:
        findings: List[Tuple[ValidationSeverity, str]] = []

        doc = config.documentation

        if not doc.limitations:
            findings.append((
                ValidationSeverity.INFO,
                "No limitations documented"
            ))

        if not doc.honest_label:
            findings.append((
                ValidationSeverity.INFO,
                "No honest_label documented"
            ))

        return findings


# ---------------------------------------------------------------------------
# ValidationReport (derived properties, no redundant state)
# ---------------------------------------------------------------------------

@dataclass
class ValidationReport:
    """Standardized validation report.

    errors, warnings, passed, score are DERIVED from findings.
    This prevents state inconsistency.

    Attributes:
        validator_name: Name of the validator
        findings: List of (severity, message) tuples
        metrics: Key-value metrics
        timestamp: ISO 8601 timestamp
        schema_version: Frozen schema version
    """
    validator_name: str
    findings: List[Tuple[ValidationSeverity, str]] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    schema_version: str = VALIDATION_VERSION

    @property
    def errors(self) -> List[str]:
        """Derived: error and critical messages."""
        return [
            msg for sev, msg in self.findings
            if sev in (ValidationSeverity.ERROR, ValidationSeverity.CRITICAL)
        ]

    @property
    def warnings(self) -> List[str]:
        """Derived: warning messages."""
        return [
            msg for sev, msg in self.findings
            if sev == ValidationSeverity.WARNING
        ]

    @property
    def passed(self) -> bool:
        """Derived: True if no errors or critical findings."""
        return len(self.errors) == 0

    @property
    def score(self) -> float:
        """Derived: configurable scoring.

        CRITICAL: automatic 0.0
        ERROR: -0.25 each
        WARNING: -0.05 each (capped at -0.5)
        INFO: no penalty
        """
        if any(sev == ValidationSeverity.CRITICAL for sev, _ in self.findings):
            return 0.0

        score = 1.0
        error_count = sum(1 for sev, _ in self.findings if sev == ValidationSeverity.ERROR)
        warning_count = sum(1 for sev, _ in self.findings if sev == ValidationSeverity.WARNING)

        score -= error_count * 0.25
        score -= min(warning_count * 0.05, 0.5)

        return max(0.0, score)

    def add_finding(
        self,
        severity: ValidationSeverity,
        message: str,
    ) -> None:
        """Add a finding to this report."""
        self.findings.append((severity, message))

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "schema_version": self.schema_version,
            "validator_name": self.validator_name,
            "passed": self.passed,
            "score": self.score,
            "findings": [
                {"severity": sev.value, "message": msg}
                for sev, msg in self.findings
            ],
            "errors": self.errors,
            "warnings": self.warnings,
            "metrics": self.metrics,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ValidationReport:
        """Deserialize from dictionary."""
        findings = [
            (ValidationSeverity(f["severity"]), f["message"])
            for f in data.get("findings", [])
        ]
        return cls(
            validator_name=data["validator_name"],
            findings=findings,
            metrics=data.get("metrics", {}),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )


# ---------------------------------------------------------------------------
# ScenarioValidator (orchestrates plugins — Fix #9)
# ---------------------------------------------------------------------------

class ScenarioValidator:
    """Validates typed ScenarioConfig objects against catalog entries.

    Plugin-based architecture: each aspect is validated by a separate plugin.
    New validators can be registered without modifying existing code.

    Fix #1: Validator owns catalog lookup — caller passes config only.
    """

    def __init__(self, catalog: Optional[ScenarioCatalog] = None):
        """Initialize validator with optional catalog.

        Args:
            catalog: ScenarioCatalog instance (creates default if None)
        """
        self.catalog = catalog or ScenarioCatalog()
        self._plugins: List[ValidationPlugin] = []

        # Register built-in plugins
        self.register_plugin(PrimitiveValidator())
        self.register_plugin(OperationValidator())
        self.register_plugin(InvariantValidator())
        self.register_plugin(SuccessCriteriaValidator())
        self.register_plugin(DocumentationValidator())

    def register_plugin(self, plugin: ValidationPlugin) -> None:
        """Register a validation plugin.

        Args:
            plugin: Plugin implementing ValidationPlugin protocol
        """
        self._plugins.append(plugin)

    def validate(
        self,
        config: ScenarioConfig,
        catalog_entry: Optional[CatalogEntry] = None,
    ) -> ValidationReport:
        """Validate a scenario config.

        Fix #1: If catalog_entry not provided, looks up from config.family.
        This eliminates the possibility of family/entry mismatch.

        Args:
            config: Typed scenario configuration
            catalog_entry: Optional catalog entry (looked up if None)

        Returns:
            ValidationReport with all findings
        """
        # Fix #1: Auto-lookup catalog entry from config.family
        if catalog_entry is None:
            catalog_entry = self.catalog.get(config.family)

        # Check family match (defense in depth)
        report = ValidationReport(validator_name="ScenarioValidator")
        if config.family != catalog_entry.family:
            report.add_finding(
                ValidationSeverity.ERROR,
                f"Family mismatch: config={config.family!r}, "
                f"catalog={catalog_entry.family!r}"
            )
            return report  # Early exit — can't validate against wrong family

        # Check schema version
        if config.schema_version != SCHEMA_VERSION:
            report.add_finding(
                ValidationSeverity.WARNING,
                f"Schema version mismatch: config={config.schema_version}, "
                f"engine={SCHEMA_VERSION}"
            )

        # Run all plugins
        for plugin in self._plugins:
            findings = plugin.validate(config, catalog_entry)
            for severity, message in findings:
                report.add_finding(severity, message)

        report.metrics["checks_run"] = len(self._plugins) + 2  # + family + schema
        report.metrics["findings_count"] = len(report.findings)
        report.metrics["plugins_used"] = len(self._plugins)

        logger.info(
            f"Validation complete for {catalog_entry.family}: "
            f"passed={report.passed}, score={report.score:.2f}, "
            f"findings={len(report.findings)}"
        )

        return report