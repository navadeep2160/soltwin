"""Scenario Engine overlay log.

Tracks the exact bytes that changed during mutation. OverlayLog answers
"What changed?" — distinct from ScenarioTimeline which answers "What happened?".

Each mutation is individually addressable via OperationId, enabling precise
provenance tracking and reconstruction.

References:
    - Scenario Engine v1.3 Spec: Section 5 (Overlay System & Immutability)
    - SolTwin v9.1 Bible v2.1: FROZEN SCHEMA 2 (L0Overlay, OverlayLog)
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from ..version import SCHEMA_VERSION

logger = logging.getLogger(__name__)

from .scenario_context import canonical_hash


# ---------------------------------------------------------------------------
# OperationId (globally unique via execution_uuid prefix)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OperationId:
    """Globally unique identifier for every scheduled operation.

    Format: {EXEC_UUID_SHORT}-{FAMILY_PREFIX}-{SEQUENCE:06d}
    Example: 51A8-VOT-000154, B2F1-LEA-000023

    The execution_uuid prefix makes OperationId globally unique across
    all scenario runs, even with identical family and sequence.

    Attributes:
        execution_uuid_short: First 4 chars of execution UUID
        family_prefix: 3-letter uppercase family code
        sequence: Monotonically increasing sequence number
        timestamp: ISO 8601 timestamp of operation creation
    """
    execution_uuid_short: str
    family_prefix: str
    sequence: int
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def __post_init__(self):
        """Validate fields."""
        if len(self.execution_uuid_short) != 4:
            raise ValueError(
                f"execution_uuid_short must be 4 chars, got: "
                f"{self.execution_uuid_short!r}"
            )
        if (
            len(self.family_prefix) != 3
            or not self.family_prefix.isalpha()
            or not self.family_prefix.isupper()
        ):
            raise ValueError(
                f"Family prefix must be 3 uppercase letters, got: "
                f"{self.family_prefix!r}"
            )

    def __str__(self) -> str:
        return f"{self.execution_uuid_short}-{self.family_prefix}-{self.sequence:06d}"

    def __repr__(self) -> str:
        return f"OperationId('{str(self)}')"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "execution_uuid_short": self.execution_uuid_short,
            "family_prefix": self.family_prefix,
            "sequence": self.sequence,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> OperationId:
        """Deserialize from dictionary."""
        return cls(
            execution_uuid_short=data["execution_uuid_short"],
            family_prefix=data["family_prefix"],
            sequence=data["sequence"],
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )


# ---------------------------------------------------------------------------
# OperationIdFactory (properly synchronized)
# ---------------------------------------------------------------------------

class OperationIdFactory:
    """Synchronized factory for generating unique OperationIds.

    ONE factory per execution UUID. Multiple factories with the same
    execution_uuid will generate duplicate sequence numbers.

    Thread-safe within a single factory instance. Not safe across
    multiple factory instances sharing the same execution_uuid.
    """
    _FAMILY_PREFIXES: Dict[str, str] = {
        "vote_delay": "VOT",
        "leader_failure": "LEA",
        "validator_availability": "VAL",
        "fork_persistence": "FOR",
        "participation_loss": "PAR",
        "transaction_congestion": "TRA",
    }

    def __init__(self, family: str, execution_uuid: str):
        """Initialize factory for a given scenario family and execution.

        Args:
            family: Scenario family name (e.g., "vote_delay")
            execution_uuid: Full execution UUID (first 4 chars used in OperationId)

        Note:
            Create ONE factory per execution. Reusing the same execution_uuid
            across multiple factory instances will cause duplicate OperationIds.
        """
        self.family_prefix = self._FAMILY_PREFIXES.get(family, "UNK")
        if len(execution_uuid) < 4:
            raise ValueError(
                f"execution_uuid must be at least 4 chars, got: {len(execution_uuid)}"
            )
        self.execution_uuid_short = execution_uuid[:4]
        self._next_sequence = 1
        self._lock = threading.Lock()

    def next(self) -> OperationId:
        """Generate the next unique OperationId (thread-safe)."""
        with self._lock:
            op_id = OperationId(
                execution_uuid_short=self.execution_uuid_short,
                family_prefix=self.family_prefix,
                sequence=self._next_sequence,
            )
            self._next_sequence += 1
            return op_id

    def peek_next(self) -> int:
        """Preview the next sequence number without consuming it (thread-safe)."""
        with self._lock:
            return self._next_sequence

    @classmethod
    def from_family(cls, family: str, execution_uuid: str) -> OperationIdFactory:
        """Create a factory from a scenario family name."""
        return cls(family, execution_uuid)


# ---------------------------------------------------------------------------
# OverlayMutation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OverlayMutation:
    """A single field-level mutation recorded in an overlay."""
    field: str
    old_value: Any
    new_value: Any
    reason: str
    operation_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "field": self.field,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "reason": self.reason,
            "operation_id": self.operation_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> OverlayMutation:
        """Deserialize from dictionary."""
        return cls(
            field=data["field"],
            old_value=data.get("old_value"),
            new_value=data.get("new_value"),
            reason=data.get("reason", ""),
            operation_id=data.get("operation_id", ""),
        )


# ---------------------------------------------------------------------------
# L0Overlay
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class L0Overlay:
    """Immutable record of mutations applied to a single L0Record."""
    slot: int
    operation: str
    operation_id: str
    original_hash: str
    mutations: Tuple[OverlayMutation, ...]
    applied_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    scenario_id: str = ""
    severity_label: str = ""
    severity: float = 0.0
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        """Validate overlay invariants."""
        fields = [m.field for m in self.mutations]
        if len(fields) != len(set(fields)):
            raise ValueError(
                "Duplicate mutation for same field."
            )
        if not self.mutations:
            logger.warning(
                f"L0Overlay at slot {self.slot} has zero mutations"
            )
        if len(self.original_hash) != 64:
            raise ValueError(
                f"original_hash must be 64 hex chars (SHA256), got: {len(self.original_hash)}"
            )

    def get_mutated_fields(self) -> List[str]:
        """Get list of field names that were mutated."""
        return [m.field for m in self.mutations]

    def get_mutation_for_field(self, field: str) -> Optional[OverlayMutation]:
        """Get the mutation for a specific field, if any."""
        for m in self.mutations:
            if m.field == field:
                return m
        return None

    def has_field_mutation(self, field: str) -> bool:
        """Check if a specific field was mutated."""
        return any(m.field == field for m in self.mutations)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for JSON storage."""
        return {
            "schema_version": self.schema_version,
            "slot": self.slot,
            "operation": self.operation,
            "operation_id": self.operation_id,
            "original_hash": self.original_hash,
            "mutations": [m.to_dict() for m in self.mutations],
            "applied_at": self.applied_at,
            "scenario_id": self.scenario_id,
            "severity": self.severity,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> L0Overlay:
        """Deserialize from dictionary."""
        mutations = tuple(
            OverlayMutation.from_dict(m)
            for m in data.get("mutations", [])
        )
        return cls(
            slot=data["slot"],
            operation=data["operation"],
            operation_id=data.get("operation_id", ""),
            original_hash=data["original_hash"],
            mutations=mutations,
            applied_at=data.get("applied_at", datetime.now(timezone.utc).isoformat()),
            scenario_id=data.get("scenario_id", ""),
            severity=data.get("severity", 0.0),
        )


# ---------------------------------------------------------------------------
# OverlayLog (multi-overlay per slot via composite key)
# ---------------------------------------------------------------------------

@dataclass
class OverlayLog:
    """Collection of all overlays for a scenario run.

    Supports multiple overlays per slot (different operations, same slot).
    Overlays are keyed by (slot, operation_id) for uniqueness.
    """
    overlays: List[L0Overlay] = field(default_factory=list)
    scenario_id: str = ""
    dataset_id: str = ""
    seed: int = 42
    generated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    schema_version: str = SCHEMA_VERSION

    def _make_key(self, overlay: L0Overlay) -> Tuple[int, str]:
        """Composite key: (slot, operation_id)."""
        return (overlay.slot, overlay.operation_id)

    def _apply_overlay(self, record: Any, overlay: L0Overlay) -> Any:
        """Apply a single overlay to a record.

        Uses dataclasses.replace() for safe reconstruction with InitVar,
        kw_only, computed fields, and inheritance support.
        """
        import dataclasses

        if dataclasses.is_dataclass(record):
            if hasattr(record, "__dataclass_fields__"):
                replace_kwargs = {}
                for mutation in overlay.mutations:
                    if mutation.field in record.__dataclass_fields__:
                        replace_kwargs[mutation.field] = mutation.new_value
                    else:
                        logger.warning(
                            f"Overlay for slot {overlay.slot}: field "
                            f"'{mutation.field}' not found in record fields"
                        )
                return dataclasses.replace(record, **replace_kwargs)
            else:
                record_dict = dataclasses.asdict(record)
                for mutation in overlay.mutations:
                    if mutation.field in record_dict:
                        record_dict[mutation.field] = mutation.new_value
                return type(record)(**record_dict)
        else:
            record_dict = record.__dict__.copy()
            for mutation in overlay.mutations:
                if mutation.field in record_dict:
                    record_dict[mutation.field] = mutation.new_value
                else:
                    logger.warning(
                        f"Overlay for slot {overlay.slot}: field "
                        f"'{mutation.field}' not found in record"
                    )
            return type(record)(**record_dict)

    def get_overlays_for_slot(self, slot: int) -> List[L0Overlay]:
        """Get ALL overlays for a specific slot (supports multi-overlay)."""
        return [o for o in self.overlays if o.slot == slot]

    def get_overlay_by_key(self, slot: int, operation_id: str) -> Optional[L0Overlay]:
        """Get a specific overlay by (slot, operation_id)."""
        for overlay in self.overlays:
            if overlay.slot == slot and overlay.operation_id == operation_id:
                return overlay
        return None

    def get_slots_with_overlays(self) -> List[int]:
        """Get all slots that have at least one overlay."""
        return sorted(set(o.slot for o in self.overlays))

    def get_total_mutations(self) -> int:
        """Get total number of field-level mutations across all overlays."""
        return sum(len(o.mutations) for o in self.overlays)

    def get_mutated_fields_summary(self) -> Dict[str, int]:
        """Get count of mutations per field name."""
        counts: Dict[str, int] = {}
        for overlay in self.overlays:
            for mutation in overlay.mutations:
                counts[mutation.field] = counts.get(mutation.field, 0) + 1
        return counts

    def get_operation_summary(self) -> Dict[str, int]:
        """Get count of overlays per operation type."""
        counts: Dict[str, int] = {}
        for overlay in self.overlays:
            counts[overlay.operation] = counts.get(overlay.operation, 0) + 1
        return counts

    def reconstruct(
        self,
        original_records: List[Any],
    ) -> List[Any]:
        """Reconstruct mutated records from original records and overlays.

        Applies ALL overlays for each slot in order. Multiple overlays
        on the same slot are applied sequentially.
        """
        # Group overlays by slot
        slot_overlays: Dict[int, List[L0Overlay]] = {}
        for overlay in self.overlays:
            slot_overlays.setdefault(overlay.slot, []).append(overlay)

        # Sort overlays deterministically by operation_id
        for overlays in slot_overlays.values():
            overlays.sort(key=lambda o: o.operation_id)

        mutated_records = []
        for record in original_records:
            overlays = slot_overlays.get(record.slot, [])
            if not overlays:
                mutated_records.append(record)
            else:
                # Apply overlays sequentially
                mutated = record
                for overlay in overlays:
                    mutated = self._apply_overlay(mutated, overlay)
                mutated_records.append(mutated)
        return mutated_records

    def verify_integrity(self, original_records: List[Any]) -> Tuple[bool, List[str]]:
        """Verify that all overlays reference valid original records."""
        import dataclasses

        errors = []
        slot_to_record = {r.slot: r for r in original_records}

        for overlay in self.overlays:
            if overlay.slot not in slot_to_record:
                errors.append(
                    f"Slot {overlay.slot}: no original record found"
                )
                continue

            original = slot_to_record[overlay.slot]

            if dataclasses.is_dataclass(original):
                original_dict = dataclasses.asdict(original)
            else:
                original_dict = original.__dict__

            computed_hash = canonical_hash(original_dict)

            if computed_hash != overlay.original_hash:
                errors.append(
                    f"Slot {overlay.slot}: hash mismatch "
                    f"(expected={overlay.original_hash[:16]}..., "
                    f"computed={computed_hash[:16]}...)"
                )

        return len(errors) == 0, errors

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for JSON storage."""
        return {
            "schema_version": self.schema_version,
            "scenario_id": self.scenario_id,
            "dataset_id": self.dataset_id,
            "seed": self.seed,
            "generated_at": self.generated_at,
            "overlays": [o.to_dict() for o in self.overlays],
            "summary": {
                "total_overlays": len(self.overlays),
                "total_mutations": self.get_total_mutations(),
                "mutated_slots": len(self.get_slots_with_overlays()),
                "mutated_fields": self.get_mutated_fields_summary(),
                "operations": self.get_operation_summary(),
            },
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> OverlayLog:
        """Deserialize from dictionary."""
        overlays = [
            L0Overlay.from_dict(o)
            for o in data.get("overlays", [])
        ]
        return cls(
            overlays=overlays,
            scenario_id=data.get("scenario_id", ""),
            dataset_id=data.get("dataset_id", ""),
            seed=data.get("seed", 42),
            generated_at=data.get("generated_at", datetime.now(timezone.utc).isoformat()),
        )

    @classmethod
    def from_json(cls, json_str: str) -> OverlayLog:
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(json_str))

    def __len__(self) -> int:
        """Number of overlays in the log."""
        return len(self.overlays)

    def __contains__(self, key: Tuple[int, str]) -> bool:
        """Check if an overlay exists for (slot, operation_id)."""
        slot, operation_id = key
        return any(o.slot == slot and o.operation_id == operation_id for o in self.overlays)

    def add_overlay(self, overlay: L0Overlay) -> None:
        """Add a new overlay.

        Prevent duplicate (slot, operation_id) pairs.
        """
        key = (overlay.slot, overlay.operation_id)
        if any(
            (o.slot, o.operation_id) == key
            for o in self.overlays
        ):
            raise ValueError(
                f"Duplicate overlay for slot={overlay.slot}, "
                f"operation_id={overlay.operation_id}"
            )
        self.overlays.append(overlay)

    def get_overlay_count(self) -> int:
        """Return the number of overlays in the log."""
        return len(self.overlays)

    def clear(self) -> None:
        """Clear all overlays (useful for testing)."""
        self.overlays.clear()

    def __iter__(self):
        """Iterate over overlays."""
        return iter(self.overlays)

    def __getitem__(self, idx: int) -> L0Overlay:
        """Get overlay by index."""
        return self.overlays[idx]