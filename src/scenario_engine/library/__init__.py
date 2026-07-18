"""Scenario Engine library layer.

Provides metadata registry, YAML loading, and schema validation.
Pure metadata and parsing — no execution logic.

Modules:
    scenario_catalog: Hardcoded registry of 6 scenario families
    scenario_loader: Pure YAML parser, no validation
    scenario_validator: Validates typed configs against catalog
"""

from .scenario_catalog import (
    CatalogEntry,
    Reference,
    ReferenceType,
    ScenarioCatalog,
)
from .scenario_loader import (
    ScenarioLoader,
    ScenarioLoaderError,
    ScenarioFileNotFoundError,
    ScenarioParseError,
    ScenarioDirectoryError,
)
from .scenario_validator import (
    ScenarioValidator,
    ValidationReport,
    ValidationSeverity,
    ScenarioConfig,
    SeverityProfile,
    OperationConfig,
    OperationType,
    OperationTarget,
    InvariantConfig,
    SuccessCriteria,
    DocumentationConfig,
    ExpectedDirection,
)

__all__ = [
    # scenario_catalog
    "CatalogEntry",
    "Reference",
    "ReferenceType",
    "ScenarioCatalog",
    # scenario_loader
    "ScenarioLoader",
    "ScenarioLoaderError",
    "ScenarioFileNotFoundError",
    "ScenarioParseError",
    "ScenarioDirectoryError",
    # scenario_validator
    "ScenarioValidator",
    "ValidationReport",
    "ValidationSeverity",
    "ScenarioConfig",
    "SeverityProfile",
    "OperationConfig",
    "OperationType",
    "OperationTarget",
    "InvariantConfig",
    "SuccessCriteria",
    "DocumentationConfig",
    "ExpectedDirection",
]