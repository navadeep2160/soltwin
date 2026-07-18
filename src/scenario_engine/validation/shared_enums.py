"""
Shared enums and types for the validation layer.
All validators use these common definitions to ensure consistency.
"""

from enum import Enum, auto


class Severity(Enum):
    """Shared severity levels across all validators."""
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Direction(Enum):
    INCREASE = "increase"
    DECREASE = "decrease"
    STABLE = "stable"
    CHANGE = "change"


class TemporalShape(Enum):
    SPIKE = "spike"
    PLATEAU = "plateau"
    OSCILLATE = "oscillate"
    GRADUAL = "gradual"
    RECOVERY = "recovery"
    CHANGE = "change"


class DriftMethod(Enum):
    LEDOIT_WOLF = "ledoit_wolf"
    DIAGONAL = "diagonal"
    ROBUST_ZSCORE = "robust_zscore"
    MAD = "mad"


class ErrorSeverity(Enum):
    FATAL = "fatal"
    RECOVERABLE = "recoverable"


class Recommendation(Enum):
    EXPORT = "export"
    REVIEW = "review"
    REJECT = "reject"
    STRUCTURAL_ONLY = "structural_only"


class HashAlgorithm(Enum):
    SHA256 = "sha256"
    BLAKE2B = "blake2b"


class CorrelationMethod(Enum):
    SPEARMAN = "spearman"
    PEARSON = "pearson"
    KENDALL = "kendall"