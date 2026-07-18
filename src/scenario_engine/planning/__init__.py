"""Scenario Engine planning layer.

Translates validated scenario configs into executable temporal plans.
The planning layer sits between validation and execution:

    ScenarioConfig (validated)
            ↓
    TemporalProfile (severity curves per phase)
            ↓
    ScenarioPlan (slot-scheduled operations with OperationIds)
            ↓
    ExecutionEngine (applies mutations)

Modules:
    temporal_profile: Severity curves and phase definitions
    scenario_planner: Converts configs into slot-scheduled plans
"""

from .temporal_profile import (
    Phase,
    PhaseCurve,
    SeverityCurve,
    TemporalProfile,
    InterpolationMode,
)
from .scenario_planner import (
    MutationSchedule,
    ScheduledOperation,
    ScenarioPlan,
    ScenarioPlanner,
    PlanType,
    CompositeScenarioPlan,
)

__all__ = [
    # temporal_profile
    "Phase",
    "PhaseCurve",
    "SeverityCurve",
    "TemporalProfile",
    "InterpolationMode",
    # scenario_planner
    "MutationSchedule",
    "ScheduledOperation",
    "ScenarioPlan",
    "ScenarioPlanner",
    "PlanType",
    "CompositeScenarioPlan",
]