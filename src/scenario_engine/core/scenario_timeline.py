"""Scenario Engine timeline tracking.

Tracks the semantic evolution of a scenario across time phases.
Timeline answers "What happened and when?" — distinct from OverlayLog
which answers "What bytes changed?".

References:
    - Scenario Engine v1.3 Spec: Section 6 (Temporal Evolution)
    - SolTwin v9.1 Bible v2.1: FROZEN SCHEMA 2 (TimelineEvent)
"""

from __future__ import annotations
import copy
import hashlib
import json
import logging
import types
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from ..version import SCHEMA_VERSION

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Deep-freeze helper for nested metadata
# ---------------------------------------------------------------------------

def _deep_freeze(obj: Any) -> Any:
    """Recursively freeze a nested structure into immutable types.

    Dicts become MappingProxyType, lists become tuples, nested dicts
    are recursively frozen. Other types pass through unchanged.
    """
    if isinstance(obj, dict):
        return types.MappingProxyType({k: _deep_freeze(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_deep_freeze(v) for v in obj)
    if isinstance(obj, tuple):
        return tuple(_deep_freeze(v) for v in obj)
    return obj


# ---------------------------------------------------------------------------
# TimelinePhase (Enum — type-safe, IDE autocomplete, impossible invalid values)
# ---------------------------------------------------------------------------

class TimelinePhase(Enum):
    """Named phases of scenario temporal evolution."""
    WARMUP = ("warmup", 0.0)
    INJECTION = ("injection", 0.3)
    GROWTH = ("growth", 0.7)
    PEAK = ("peak", 1.0)
    RECOVERY = ("recovery", 0.5)
    COOLDOWN = ("cooldown", 0.1)
    POST = ("post", 0.0)

    def __init__(self, label: str, multiplier: float):
        self.label = label
        self.multiplier = multiplier

    @classmethod
    def from_label(cls, label: str) -> TimelinePhase:
        """Lookup phase by string label."""
        for phase in cls:
            if phase.label == label:
                return phase
        raise ValueError(f"Unknown phase label: {label!r}. Valid: {[p.label for p in cls]}")

    @classmethod
    def all_phases(cls) -> Tuple[TimelinePhase, ...]:
        """Return all phases in chronological order."""
        return tuple(cls)

    @classmethod
    def get_multiplier(cls, phase: TimelinePhase) -> float:
        """Get the default severity multiplier for a phase."""
        return phase.multiplier


# ---------------------------------------------------------------------------
# TimelineEvent
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TimelineEvent:
    """A single event in the scenario timeline."""
    slot: int
    phase: TimelinePhase
    event_type: str
    severity: float
    description: str
    affected_validators: Tuple[str, ...] = field(default_factory=tuple)
    affected_stake: float = 0.0
    operation_id: str = ""
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: Mapping[str, Any] = field(default_factory=lambda: types.MappingProxyType({}))
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        """Validate event invariants + ensure metadata is deeply immutable."""
        if not 0.0 <= self.severity <= 1.0:
            raise ValueError(
                f"Severity must be in [0.0, 1.0], got {self.severity}"
            )
        if isinstance(self.metadata, dict):
            frozen = _deep_freeze(copy.deepcopy(self.metadata))
            object.__setattr__(self, "metadata", frozen)
        elif not isinstance(self.metadata, types.MappingProxyType):
            frozen = _deep_freeze(copy.deepcopy(dict(self.metadata)))
            object.__setattr__(self, "metadata", frozen)

    @property
    def phase_label(self) -> str:
        """Human-readable phase label."""
        return self.phase.label

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for JSON storage."""
        return {
            "schema_version": self.schema_version,
            "slot": self.slot,
            "phase": self.phase.label,
            "event_type": self.event_type,
            "severity": self.severity,
            "description": self.description,
            "affected_validators": list(self.affected_validators),
            "affected_stake": self.affected_stake,
            "operation_id": self.operation_id,
            "timestamp": self.timestamp,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TimelineEvent:
        """Deserialize from dictionary."""
        data = dict(data)
        data.pop("schema_version", None)
        phase_label = data.pop("phase", "warmup")
        data["phase"] = TimelinePhase.from_label(phase_label)
        return cls(**data)


# ---------------------------------------------------------------------------
# TimelineStats
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TimelineStats:
    """Computed statistics for a ScenarioTimeline."""
    total_events: int
    max_severity: float
    affected_validators: int
    phase_durations: Dict[str, int]
    phase_transitions: List[Tuple[int, str, str]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_events": self.total_events,
            "max_severity": self.max_severity,
            "affected_validators": self.affected_validators,
            "phase_durations": self.phase_durations,
            "phase_transitions": self.phase_transitions,
        }


# ---------------------------------------------------------------------------
# ScenarioTimeline
# ---------------------------------------------------------------------------

@dataclass
class ScenarioTimeline:
    """Ordered collection of timeline events for a scenario run.

    Provides methods to query events by slot range, phase, or severity.
    The timeline is append-only — events are added as the scenario progresses.

    Attributes:
        events: Ordered list of TimelineEvent objects
        scenario_id: Identifier linking this timeline to a scenario
        end_slot: End slot of the scenario (for computing final phase duration)
        schema_version: Frozen schema version
    """
    events: List[TimelineEvent] = field(default_factory=list)
    scenario_id: str = ""
    end_slot: Optional[int] = None
    schema_version: str = SCHEMA_VERSION

    # Internal slot index for O(1) lookups — built incrementally
    _slot_index: Dict[int, List[TimelineEvent]] = field(default_factory=dict, repr=False)

    def add_event(self, event: TimelineEvent) -> None:
        """Add an event to the timeline.

        Enforces monotonically increasing slot order.
        """
        if self.events and event.slot < self.events[-1].slot:
            raise ValueError(
                f"Events must be added in monotonic slot order. "
                f"Last slot: {self.events[-1].slot}, got: {event.slot}"
            )
        self.events.append(event)
        self._slot_index.setdefault(event.slot, []).append(event)
        logger.debug(
            "Timeline [%s]: Added event at slot %d (phase=%s, severity=%.2f)",
            self.scenario_id,
            event.slot,
            event.phase.label,
            event.severity,
        )

    def __len__(self) -> int:
        """Number of events in the timeline."""
        return len(self.events)

    def __iter__(self):
        """Iterate over events in the timeline."""
        return iter(self.events)

    def __contains__(self, slot: int) -> bool:
        """Check if any event exists at the given slot (O(1))."""
        return slot in self._slot_index

    def __repr__(self) -> str:
        """Pretty representation of the timeline."""
        duration = 0
        if self.events and self.end_slot is not None:
            duration = self.end_slot - self.events[0].slot
        return (
            f"Timeline("
            f"events={len(self.events)}, "
            f"duration={duration}, "
            f"scenario={self.scenario_id!r}"
            f")"
        )

    def clear(self) -> None:
        """Remove all events. Useful for testing."""
        self.events.clear()
        self._slot_index.clear()

    def copy(self) -> ScenarioTimeline:
        """Return a shallow copy of the timeline."""
        new = ScenarioTimeline(
            events=list(self.events),
            scenario_id=self.scenario_id,
            end_slot=self.end_slot,
            schema_version=self.schema_version,
        )
        new._slot_index = {slot: list(evts) for slot, evts in self._slot_index.items()}
        return new

    def merge(self, other: ScenarioTimeline) -> ScenarioTimeline:
        """Merge two timelines into a new timeline.

        Events are interleaved in monotonic slot order.
        Raises ValueError if slot ordering is violated.
        """
        merged = ScenarioTimeline(
            scenario_id=self.scenario_id or other.scenario_id,
            end_slot=max(
                (self.end_slot or 0),
                (other.end_slot or 0),
                key=lambda x: x or 0,
            ) or None,
            schema_version=self.schema_version,
        )
        all_events = sorted(self.events + other.events, key=lambda e: e.slot)
        for event in all_events:
            merged.add_event(event)
        return merged

    def filter(
        self,
        *,
        phase: Optional[TimelinePhase] = None,
        min_severity: Optional[float] = None,
        max_severity: Optional[float] = None,
        event_type: Optional[str] = None,
    ) -> List[TimelineEvent]:
        """Filter events by criteria.

        All criteria are AND-combined. Returns a new list.
        """
        results = []
        for event in self.events:
            if phase is not None and event.phase != phase:
                continue
            if min_severity is not None and event.severity < min_severity:
                continue
            if max_severity is not None and event.severity > max_severity:
                continue
            if event_type is not None and event.event_type != event_type:
                continue
            results.append(event)
        return results

    @property
    def stats(self) -> TimelineStats:
        """Computed statistics for this timeline."""
        return TimelineStats(
            total_events=len(self.events),
            max_severity=self.get_max_severity(),
            affected_validators=len(self.get_affected_validators()),
            phase_durations=self.get_duration_by_phase(),
            phase_transitions=self.get_phase_transitions(),
        )

    def get_events_in_range(
        self,
        start_slot: int,
        end_slot: int,
    ) -> List[TimelineEvent]:
        """Get all events within a slot range (inclusive)."""
        return [
            e for e in self.events
            if start_slot <= e.slot <= end_slot
        ]

    def get_events_by_phase(self, phase: TimelinePhase) -> List[TimelineEvent]:
        """Get all events for a specific phase."""
        return [e for e in self.events if e.phase == phase]

    def get_phase_at_slot(self, slot: int) -> Optional[TimelinePhase]:
        """Get the phase at a specific slot (O(1) via slot index)."""
        events_at_slot = self._slot_index.get(slot)
        if not events_at_slot:
            return None
        return events_at_slot[-1].phase

    def get_severity_at_slot(self, slot: int) -> Optional[float]:
        """Get the severity at a specific slot (O(1) via slot index)."""
        events_at_slot = self._slot_index.get(slot)
        if not events_at_slot:
            return None
        return events_at_slot[-1].severity

    def get_phase_transitions(self) -> List[Tuple[int, str, str]]:
        """Get all phase transitions in the timeline."""
        transitions = []
        prev_phase: Optional[TimelinePhase] = None
        for event in self.events:
            if prev_phase is not None and event.phase != prev_phase:
                transitions.append((event.slot, prev_phase.label, event.phase.label))
            prev_phase = event.phase
        return transitions

    def get_affected_validators(self) -> Set[str]:
        """Get the union of all affected validators across all events."""
        validators: Set[str] = set()
        for event in self.events:
            validators.update(event.affected_validators)
        return validators

    def get_max_severity(self) -> float:
        """Get the maximum severity across all events."""
        if not self.events:
            return 0.0
        return max(e.severity for e in self.events)

    def get_duration_by_phase(self) -> Dict[str, int]:
        """Get the number of slots spent in each phase.

        Computes actual slot intervals, not just event counts.
        Uses end_slot for the final phase if available.
        """
        durations: Dict[str, int] = {phase.label: 0 for phase in TimelinePhase.all_phases()}
        if not self.events:
            return durations

        # add_event() enforces monotonic order — no need to sort
        sorted_events = self.events

        if len(sorted_events) == 1:
            # Single event: if end_slot known, use it; else count as 1
            event = sorted_events[0]
            if self.end_slot is not None and self.end_slot > event.slot:
                durations[event.phase_label] = self.end_slot - event.slot
            else:
                durations[event.phase_label] = 1
            return durations

        # Multiple events: compute intervals between consecutive events
        for i in range(len(sorted_events) - 1):
            current = sorted_events[i]
            next_event = sorted_events[i + 1]
            slot_span = next_event.slot - current.slot
            durations[current.phase_label] += max(1, slot_span)

        # Last event: use end_slot if available, else count as 1
        last = sorted_events[-1]
        if self.end_slot is not None and self.end_slot > last.slot:
            final_span = self.end_slot - last.slot
        else:
            final_span = 1
        durations[last.phase_label] += final_span

        return durations

    def compute_hash(self) -> str:
        """Return a SHA-256 hash of the timeline for reproducibility."""
        canonical = json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for JSON storage."""
        return {
            "schema_version": self.schema_version,
            "scenario_id": self.scenario_id,
            "end_slot": self.end_slot,
            "events": [e.to_dict() for e in self.events],
            "summary": self.stats.to_dict(),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ScenarioTimeline:
        """Deserialize from dictionary with schema verification."""
        stored_version = data.get("schema_version", "")
        if stored_version and stored_version != SCHEMA_VERSION:
            raise ValueError(
                f"Schema version mismatch: expected {SCHEMA_VERSION!r}, "
                f"got {stored_version!r}"
            )
        events = [
            TimelineEvent.from_dict(e)
            for e in data.get("events", [])
        ]
        timeline = cls(
            events=events,
            scenario_id=data.get("scenario_id", ""),
            end_slot=data.get("end_slot"),
        )
        # Rebuild slot index from loaded events
        for event in events:
            timeline._slot_index.setdefault(event.slot, []).append(event)
        return timeline

    @classmethod
    def from_json(cls, json_str: str) -> ScenarioTimeline:
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(json_str))