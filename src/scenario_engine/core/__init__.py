"""Scenario Engine core layer.

Provides the foundational dataclasses and context objects that serve as the
backbone for all Scenario Engine operations.
"""

import types  # ADD THIS LINE

from .scenario_context import (
    DocumentedAssumption,
    EngineConfig,
    ExportOptions,
    ScenarioArtifacts,
    ScenarioContext,
    Severity,
    ExecutionMode,
    ValidationLevel,
    canonical_hash,
)
from .scenario_timeline import (
    ScenarioTimeline,
    TimelineEvent,
    TimelinePhase,
)
from .overlay_log import (
    L0Overlay,
    OverlayLog,
    OverlayMutation,
    OperationId,
    OperationIdFactory,
)
from .causal_trace import (
    ArtifactType,
    CausalTrace,
    CausalTraceNode,
)

__all__ = [
    "DocumentedAssumption",
    "EngineConfig",
    "ExportOptions",
    "ScenarioArtifacts",
    "ScenarioContext",
    "Severity",
    "ExecutionMode",
    "ValidationLevel",
    "canonical_hash",
    "ScenarioTimeline",
    "TimelineEvent",
    "TimelinePhase",
    "L0Overlay",
    "OverlayLog",
    "OverlayMutation",
    "OperationId",
    "OperationIdFactory",
    "ArtifactType",
    "CausalTrace",
    "CausalTraceNode",
]