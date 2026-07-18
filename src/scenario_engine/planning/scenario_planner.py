"""Scenario Engine scenario planner.

Converts validated scenario configs and temporal profiles into
slot-scheduled execution plans. Each plan contains ScheduledOperations
with deterministic OperationIds.

The planner answers: "At slot X, apply operation Y to validators Z
with severity multiplier M."

Separation of concerns:
    - TemporalProfile: "how intense?"
    - ScenarioPlanner: "when, where, and which operation?"
    - ExecutionEngine: "apply the mutation"

Plan Types:
    SINGLE: One scenario family, one severity
    COMPOSITE: Multiple scenarios combined (v1.4 feature, stubbed)

References:
    - Scenario Engine v1.3 Spec: Section 6 (Temporal Evolution)
    - Scenario Engine v1.3 Spec: Section 11 (Module Structure)
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple, Union

from ..version import SCHEMA_VERSION
from ..core.overlay_log import OperationId, OperationIdFactory
from ..library.scenario_catalog import ScenarioCatalog
from ..library.scenario_validator import ScenarioConfig, OperationConfig
from .temporal_profile import Phase, TemporalProfile

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PlanType Enum
# ---------------------------------------------------------------------------

class PlanType(Enum):
    """Types of scenario plans."""
    SINGLE = "single"           # One scenario family
    COMPOSITE = "composite"     # Multiple scenarios (v1.4)


# ---------------------------------------------------------------------------
# ScheduledOperation (immutable, addressable)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ScheduledOperation:
    """A single operation scheduled at a specific slot.

    Immutable and individually addressable via OperationId.

    Attributes:
        operation_id: Unique identifier for this operation instance
        slot: Absolute slot number where operation applies
        operation: The operation configuration (what to mutate)
        severity_multiplier: Computed severity [0.0, 1.0]
        phase: Current temporal phase
        target_validators: Set of validator IDs to affect
            (None = all validators)
        params_override: Optional parameter overrides from severity profile
    """
    operation_id: OperationId
    slot: int
    operation: OperationConfig
    severity_multiplier: float
    phase: Phase
    target_validators: Optional[Tuple[str, ...]] = None
    params_override: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        """Validate severity multiplier range."""
        if not 0.0 <= self.severity_multiplier <= 1.0:
            raise ValueError(
                f"severity_multiplier must be in [0.0, 1.0], "
                f"got {self.severity_multiplier}"
            )

    @property
    def is_active(self) -> bool:
        """Whether this operation should be applied."""
        return self.severity_multiplier > 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "operation_id": str(self.operation_id),
            "slot": self.slot,
            "operation": self.operation.to_dict(),
            "severity_multiplier": self.severity_multiplier,
            "phase": self.phase.label,
            "target_validators": (
                list(self.target_validators)
                if self.target_validators is not None
                else None
            ),
            "params_override": self.params_override,
        }


# ---------------------------------------------------------------------------
# MutationSchedule (immutable sequence)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class MutationSchedule:
    """A sequence of scheduled operations for a single scenario run.

    Immutable — once created, cannot be modified. This ensures
    reproducibility: same seed + same config = same schedule.

    Supports iteration, indexing, and len() for ergonomic access.

    Attributes:
        scenario_id: Identifier for this scenario
        start_slot: First slot where scenario is active
        end_slot: Last slot where scenario is active
        operations: Ordered tuple of ScheduledOperation
        total_mutations: Derived count of active operations
    """
    scenario_id: str
    start_slot: int
    end_slot: int
    operations: Tuple[ScheduledOperation, ...]

    def __post_init__(self):
        """Validate slot ordering and compute derived properties."""
        if self.end_slot < self.start_slot:
            raise ValueError(
                f"end_slot ({self.end_slot}) must be >= "
                f"start_slot ({self.start_slot})"
            )

    def __len__(self) -> int:
        """Return total number of scheduled operations."""
        return len(self.operations)

    def __iter__(self) -> Iterator[ScheduledOperation]:
        """Iterate over scheduled operations."""
        return iter(self.operations)

    def __getitem__(self, index: Union[int, slice]) -> Union[
        ScheduledOperation, Tuple[ScheduledOperation, ...]
    ]:
        """Get operation(s) by index or slice."""
        return self.operations[index]

    @property
    def total_mutations(self) -> int:
        """Count of active (severity > 0) operations."""
        return sum(1 for op in self.operations if op.is_active)

    @property
    def active_slots(self) -> Set[int]:
        """Set of slots where at least one active operation exists."""
        return {
            op.slot for op in self.operations
            if op.is_active
        }

    def get_operations_at_slot(self, slot: int) -> List[ScheduledOperation]:
        """Get all operations scheduled for a specific slot."""
        return [op for op in self.operations if op.slot == slot]

    def get_phase_distribution(self) -> Dict[str, int]:
        """Count operations by phase."""
        dist: Dict[str, int] = {}
        for op in self.operations:
            label = op.phase.label
            dist[label] = dist.get(label, 0) + 1
        return dist

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "scenario_id": self.scenario_id,
            "start_slot": self.start_slot,
            "end_slot": self.end_slot,
            "total_operations": len(self),
            "total_mutations": self.total_mutations,
            "phase_distribution": self.get_phase_distribution(),
            "operations": [op.to_dict() for op in self.operations],
        }


# ---------------------------------------------------------------------------
# ScenarioPlan (top-level plan)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ScenarioPlan:
    """Complete execution plan for a single scenario.

    Contains the mutation schedule plus metadata for validation
    and export.

    Attributes:
        plan_id: Unique plan identifier
        plan_type: SINGLE or COMPOSITE
        scenario_config: Source scenario configuration
        temporal_profile: Severity curve configuration
        schedule: The mutation schedule
        schema_version: Frozen schema version
    """
    plan_id: str
    plan_type: PlanType
    scenario_config: ScenarioConfig
    temporal_profile: TemporalProfile
    schedule: MutationSchedule
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        """Validate plan consistency."""
        if self.plan_type != PlanType.SINGLE:
            raise ValueError(
                f"Only SINGLE plans supported in v1.3, "
                f"got {self.plan_type.value}"
            )

    @property
    def scenario_id(self) -> str:
        """Convenience accessor for scenario ID."""
        return self.scenario_config.scenario_id

    @property
    def family(self) -> str:
        """Convenience accessor for scenario family."""
        return self.scenario_config.family

    @property
    def duration_slots(self) -> int:
        """Total duration in slots."""
        return self.schedule.end_slot - self.schedule.start_slot + 1

    @property
    def active_operation_count(self) -> int:
        """Count of active operations in the schedule."""
        return self.schedule.total_mutations

    def fingerprint(self) -> str:
        """Deterministic hash of this plan.

        Includes schedule, temporal profile, and scenario config
        to prevent collisions between plans with different
        severity curves or configurations.
        """
        payload = {
            "schedule": self.schedule.to_dict(),
            "temporal_profile": self.temporal_profile.to_dict(),
            "scenario": {
                "scenario_id": self.scenario_id,
                "family": self.family,
            },
        }
        data = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "plan_id": self.plan_id,
            "plan_type": self.plan_type.value,
            "schema_version": self.schema_version,
            "scenario_id": self.scenario_id,
            "family": self.family,
            "duration_slots": self.duration_slots,
            "fingerprint": self.fingerprint(),
            "schedule": self.schedule.to_dict(),
            "temporal_profile": self.temporal_profile.to_dict(),
        }


# ---------------------------------------------------------------------------
# CompositeScenarioPlan (v1.4 stub)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class CompositeScenarioPlan:
    """Plan for combining multiple scenarios (v1.4 feature).

    Stubbed in v1.3 — structure defined but not fully implemented.
    Composition rules:
    - Scenarios must not overlap in target fields
    - Severity multipliers combine multiplicatively
    - Order: A(control) → B(mild) → D(mixed) → C(severe) → E(composition)

    Attributes:
        plans: List of component ScenarioPlans
        composition_rules: How to combine overlapping effects
    """
    plans: Tuple[ScenarioPlan, ...]
    composition_rules: Tuple[str, ...] = ()

    def validate_compatibility(self) -> Tuple[bool, List[str]]:
        """Check if component plans can be combined.

        Returns:
            Tuple of (is_compatible, list_of_conflicts)
        """
        conflicts: List[str] = []
        target_fields: Set[str] = set()

        for plan in self.plans:
            for op in plan.schedule.operations:
                target_key = f"{op.operation.name.value}:{op.operation.target.value}"
                if target_key not in target_fields:
                    target_fields.add(target_key)
                else:
                    conflicts.append(
                        f"Overlapping operation+target: {target_key}"
                    )

        return len(conflicts) == 0, conflicts

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "plans": [p.to_dict() for p in self.plans],
            "composition_rules": list(self.composition_rules),
        }


# ---------------------------------------------------------------------------
# ScenarioPlanner (orchestrates plan creation)
# ---------------------------------------------------------------------------

# Parameters that are safe to scale by severity multiplier.
# Scaling a validator count or port number by 0.4 is nonsensical.
# Scaling delay_ms, drop_probability, or stake_modifier is correct.
_SCALABLE_PARAMS: frozenset[str] = frozenset({
    "delay_ms",
    "drop_probability",
    "packet_loss",
    "stake_modifier",
    "bandwidth_limit",
    "jitter_ms",
    "latency_ms",
    "corruption_rate",
    "reorder_probability",
})


class ScenarioPlanner:
    """Converts scenario configs into executable ScenarioPlans.

    The planner is deterministic: same inputs produce same outputs.
    This is critical for reproducibility in research.

    Uses an injected OperationIdFactory so the planner does not
    need to know how IDs are generated — it simply asks the
    factory for the next ID.

    Usage:
        >>> factory = OperationIdFactory(family="ECLIPSE", execution_uuid="...")
        >>> planner = ScenarioPlanner(factory=factory)
        >>> plan = planner.create_plan(
        ...     config=scenario_config,
        ...     start_slot=430708850,
        ...     severity="moderate"
        ... )
    """

    def __init__(
        self,
        id_factory: OperationIdFactory,
        catalog: Optional[ScenarioCatalog] = None,
        seed: int = 42,
    ):
        """Initialize planner.

        Args:
            id_factory: OperationIdFactory for generating deterministic IDs.
                Must be pre-configured with family and execution_uuid.
            catalog: ScenarioCatalog for validation (creates default if None)
            seed: Random seed for deterministic validator selection
        """
        self.id_factory = id_factory
        self.catalog = catalog or ScenarioCatalog()
        self.seed = seed

    def create_plan(
        self,
        config: ScenarioConfig,
        start_slot: int,
        severity: str,
        target_validators: Optional[List[str]] = None,
    ) -> ScenarioPlan:
        """Create a single scenario plan.

        Args:
            config: Validated scenario configuration
            start_slot: Absolute slot number where scenario begins
            severity: "mild", "moderate", or "severe"
            target_validators: Optional list of validator IDs to target.
                If None, selected based on scenario family rules.

        Returns:
            ScenarioPlan ready for execution

        Raises:
            ValueError: If scenario does not exist in catalog or severity
                is invalid for the family.
        """
        # FIX P0: Verify scenario exists in catalog before planning
        exists, error_msg = self.catalog.validate_family(config.family)
        
        if not exists:
            raise ValueError(
                f"Scenario not found in catalog: {error_msg}"
            )

        # Validate severity against catalog
        is_valid, error_msg = self.catalog.validate_severity(
            config.family, severity
        )
        if not is_valid:
            raise ValueError(
                f"Invalid severity for {config.family}: {error_msg}"
            )

        # Load temporal profile
        temporal_profile = TemporalProfile.from_standard(severity)

        # Build mutation schedule
        schedule = self._build_schedule(
            config=config,
            start_slot=start_slot,
            temporal_profile=temporal_profile,
            target_validators=target_validators,
        )

        # Generate deterministic plan ID
        plan_id = self._generate_plan_id(config, start_slot, severity)

        return ScenarioPlan(
            plan_id=plan_id,
            plan_type=PlanType.SINGLE,
            scenario_config=config,
            temporal_profile=temporal_profile,
            schedule=schedule,
        )

    def _build_schedule(
        self,
        config: ScenarioConfig,
        start_slot: int,
        temporal_profile: TemporalProfile,
        target_validators: Optional[List[str]],
    ) -> MutationSchedule:
        """Build the mutation schedule.

        Args:
            config: Scenario configuration
            start_slot: Starting slot
            temporal_profile: Severity curves
            target_validators: Optional validator targets

        Returns:
            MutationSchedule with all operations
        """
        operations: List[ScheduledOperation] = []
        end_slot = start_slot + temporal_profile.total_duration_slots - 1

        # Resolve target validators
        resolved_targets = self._resolve_targets(
            config, target_validators
        )

        # For each slot in the temporal profile, schedule operations
        for slot_offset in range(temporal_profile.total_duration_slots):
            absolute_slot = start_slot + slot_offset
            curve = temporal_profile.evaluate(slot_offset)

            # Skip inactive slots (warmup, post)
            if not curve.is_active:
                continue

            # Schedule each protocol operation
            for op_config in config.protocol_operations:
                # FIX P0: Use injected OperationIdFactory instead of
                # OperationId.generate() which does not exist.
                op_id = self.id_factory.next()

                # Compute params override from severity
                params_override = self._compute_params_override(
                    config, curve.severity
                )

                scheduled_op = ScheduledOperation(
                    operation_id=op_id,
                    slot=absolute_slot,
                    operation=op_config,
                    severity_multiplier=curve.severity,
                    phase=curve.phase,
                    target_validators=resolved_targets,
                    params_override=params_override,
                )
                operations.append(scheduled_op)

        return MutationSchedule(
            scenario_id=config.scenario_id,
            start_slot=start_slot,
            end_slot=end_slot,
            operations=tuple(operations),
        )

    def _resolve_targets(
        self,
        config: ScenarioConfig,
        target_validators: Optional[List[str]],
    ) -> Optional[Tuple[str, ...]]:
        """Resolve which validators to target.

        Args:
            config: Scenario configuration
            target_validators: Optional explicit targets

        Returns:
            Tuple of validator IDs, or None for all validators
        """
        if target_validators is not None:
            return tuple(target_validators)

        # Default: None means all validators (operation-specific filtering
        # happens at execution time)
        return None

    def _compute_params_override(
        self,
        config: ScenarioConfig,
        severity: float,
    ) -> Optional[Dict[str, Any]]:
        """Compute parameter overrides based on severity multiplier.

        Only scales parameters explicitly marked as scalable
        (e.g., delay_ms, drop_probability). Scaling arbitrary
        numeric values like validator_count or port numbers
        produces nonsensical results.

        Args:
            config: Scenario configuration
            severity: Current severity multiplier [0.0, 1.0]

        Returns:
            Parameter overrides, or None if no override needed
        """
        # Base params from severity profile
        base_params = config.severity_profile.to_dict()

        # FIX P1: Only scale parameters in the allow-list
        scaled: Dict[str, Any] = {}
        for key, value in base_params.items():
            if key not in _SCALABLE_PARAMS:
                scaled[key] = value
                continue

            if isinstance(value, (int, float)):
                scaled[key] = value * severity
            elif isinstance(value, list) and len(value) == 2:
                # Range: scale both bounds
                scaled[key] = [
                    v * severity for v in value
                ]
            else:
                scaled[key] = value

        return scaled if scaled else None

    def _generate_plan_id(
        self,
        config: ScenarioConfig,
        start_slot: int,
        severity: str,
    ) -> str:
        """Generate deterministic plan ID.

        Args:
            config: Scenario configuration
            start_slot: Starting slot
            severity: Severity level

        Returns:
            Deterministic plan identifier prefixed with PLAN-
        """
        data = (
            f"{config.scenario_id}:"
            f"{config.family}:"
            f"{start_slot}:"
            f"{severity}:"
            f"{self.seed}"
        )
        digest = hashlib.sha256(data.encode()).hexdigest()[:16]
        return f"PLAN-{digest}"

    def create_composite_plan(
        self,
        plans: List[ScenarioPlan],
    ) -> CompositeScenarioPlan:
        """Create a composite plan from multiple single plans.

        Args:
            plans: List of component plans

        Returns:
            CompositeScenarioPlan

        Raises:
            ValueError: If plans are incompatible
        """
        composite = CompositeScenarioPlan(plans=tuple(plans))

        is_compatible, conflicts = composite.validate_compatibility()
        if not is_compatible:
            raise ValueError(
                f"Incompatible plans cannot be composed: {conflicts}"
            )

        return composite