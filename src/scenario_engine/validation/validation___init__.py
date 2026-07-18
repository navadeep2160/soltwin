"""
SOLTWIN v9.1 — Scenario Engine Validation Layer
Publication-grade validation framework for Solana consensus anomaly detection.

Five-stage validation pipeline:
    1. Structural    — Data integrity, graph validity
    2. Behavioral    — Cross-feature correlation plausibility
    3. Scientific    — Success criteria, believability envelope
    4. Protocol      — Solana-specific consensus constraints
    5. Replay        — Reconstruction correctness, feature consistency

All validators share common Severity/Enum definitions via shared_enums.
Confidence uses geometric mean over executed stages with skipped penalty.
"""

from .shared_enums import (
    Severity,
    Direction,
    TemporalShape,
    DriftMethod,
    ErrorSeverity,
    Recommendation,
    HashAlgorithm,
    CorrelationMethod,
)

from .validation_orchestrator import (
    ValidationOrchestrator,
    ValidationResult,
    ValidationConfig,
    StageResult,
    ThresholdRegistry,
)

from .structural_validator import (
    StructuralValidator,
    StructuralReport,
    StructuralFinding,
)

from .behavioral_validator import (
    BehavioralValidator,
    BehavioralReport,
    BehavioralFinding,
)

from .scientific_validator import (
    ScientificValidator,
    ScientificReport,
    ScientificFinding,
    AttackFingerprint,
    BelievabilityEnvelope,
    SuccessCriteria,
)

from .protocol_validator import (
    ProtocolConstraintValidator,
    ProtocolReport,
    ProtocolFinding,
    ConsensusRule,
)

from .replay_validator import (
    ReplayValidator,
    ReplayReport,
    ReplayFinding,
)

__version__ = "1.3.1"
__all__ = [
    # Shared Enums
    "Severity",
    "Direction",
    "TemporalShape",
    "DriftMethod",
    "ErrorSeverity",
    "Recommendation",
    "HashAlgorithm",
    "CorrelationMethod",
    # Orchestrator
    "ValidationOrchestrator",
    "ValidationResult",
    "ValidationConfig",
    "StageResult",
    "ThresholdRegistry",
    # Structural
    "StructuralValidator",
    "StructuralReport",
    "StructuralFinding",
    # Behavioral
    "BehavioralValidator",
    "BehavioralReport",
    "BehavioralFinding",
    # Scientific
    "ScientificValidator",
    "ScientificReport",
    "ScientificFinding",
    "AttackFingerprint",
    "BelievabilityEnvelope",
    "SuccessCriteria",
    # Protocol
    "ProtocolConstraintValidator",
    "ProtocolReport",
    "ProtocolFinding",
    "ConsensusRule",
    # Replay
    "ReplayValidator",
    "ReplayReport",
    "ReplayFinding",
]