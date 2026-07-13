"""
SolTwin v8.1.1 — Custom Exceptions
Hierarchical error types for precise handling.
"""

class SolTwinError(Exception):
    """Base exception. All SolTwin errors inherit from this."""
    pass


class ConfigError(SolTwinError):
    """Configuration loading or validation failed."""
    pass


class DataError(SolTwinError):
    """Raw data extraction, reading, or integrity failure."""
    pass


class L0ExtractionError(DataError):
    """L0 extractor failed."""
    pass


class L1Error(SolTwinError):
    """L1 engine computation failed."""
    pass


class GraphBuildError(SolTwinError):
    """L2 graph construction failed."""
    pass


class ValidationError(SolTwinError):
    """Data or model validation failed."""
    pass


class ReproducibilityError(SolTwinError):
    """Manifest, provenance, or versioning failure."""
    pass