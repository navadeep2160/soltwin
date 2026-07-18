"""
SolTwin v9.1 — Scenario Engine v1.3.3
L0 Overlay Engine: Intent-Based Immutable Mutation

Applies protocol operations to L0 records with full audit trail.
Original records are NEVER modified.

FIX v1.3.3 — Issue #1: Sequence validation integrated into apply().
The overlay engine now maintains a mutation buffer and validates sequences
BEFORE accepting mutations, preventing impossible states from entering the pipeline.

FIX v1.3.3 — Issue #6: Statistics use Counter instead of growing lists.
failure_reasons is now a Counter (reason -> count) to prevent memory bloat
at scale (200k+ scenarios).
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.core.models import L0Record

from .protocol_operations import OperationContext, OperationIntent, ProtocolOperation
from .protocol_invariant_checker import ProtocolInvariantChecker, InvariantViolation

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OverlayResult:
    success: bool
    original: L0Record
    mutated: Optional[L0Record]
    intent: Optional[OperationIntent]
    violation: Optional[InvariantViolation]
    operation_name: str
    duration_ms: float
    reason: Optional[str] = None

    def __repr__(self) -> str:
        status = "SUCCESS" if self.success else "FAILED"
        reason_str = f" ({self.reason})" if self.reason else ""
        return f"OverlayResult({status}: {self.operation_name} @ slot {self.original.slot}{reason_str})"


@dataclass
class OperationStats:
    """Per-operation statistics for research and debugging.

    FIX v1.3.3 — Issue #6: failure_reasons is now a Counter (reason -> count)
    instead of a List[str], preventing unbounded memory growth at scale.
    """
    operation_name: str
    success_count: int = 0
    failure_count: int = 0
    violation_count: int = 0
    error_count: int = 0
    total_duration_ms: float = 0.0
    violations_by_rule: Dict[str, int] = field(default_factory=dict)
    failure_reasons: Counter = field(default_factory=Counter)

    @property
    def total_attempts(self) -> int:
        return self.success_count + self.failure_count

    @property
    def success_rate(self) -> float:
        total = self.total_attempts
        return self.success_count / max(1, total)

    @property
    def avg_duration_ms(self) -> float:
        return self.total_duration_ms / max(1, self.total_attempts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operation_name": self.operation_name,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "violation_count": self.violation_count,
            "error_count": self.error_count,
            "total_attempts": self.total_attempts,
            "success_rate": self.success_rate,
            "avg_duration_ms": self.avg_duration_ms,
            "violations_by_rule": dict(self.violations_by_rule),
            "failure_reasons": dict(self.failure_reasons),
        }


class L0OverlayEngine:
    """
    Applies protocol operations to L0 records immutably.

    Key properties:
    - Original records are NEVER modified
    - Every change is logged as OperationIntent
    - Protocol Invariant Checker validates before accepting
    - Sequence validation prevents cross-slot impossible states (FIX v1.3.3 #1)
    - Failed mutations are logged but don't crash the pipeline
    - Per-operation statistics tracked for research (Counter-based, FIX v1.3.3 #6)

    Flow:
        Operation.apply(context, targets, params)
        → (mutated_record, intent)
        → ProtocolInvariantChecker.check(original, mutated)
        → If valid: add to sequence buffer, run sequence check
        → If sequence valid: accept mutation, store intent
        → If invalid: log violation, return failure (original unchanged)
    """

    def __init__(self):
        self.checker = ProtocolInvariantChecker()
        self.intents: List[OperationIntent] = []
        self.results: List[OverlayResult] = []
        self.stats_by_op: Dict[str, OperationStats] = {}
        self._global_success_count = 0
        self._global_failed_count = 0

        # FIX v1.3.3 — Issue #1: Sequence validation buffer
        # Stores (original, mutated) pairs in slot order for cross-slot checks
        self._sequence_buffer: List[Tuple[L0Record, L0Record]] = []
        self._buffer_max_size = 100  # Configurable window size

    def apply(
        self,
        record: L0Record,
        operation: ProtocolOperation,
        targets: List[str],
        params: Dict[str, Any],
        previous_records: Optional[List[L0Record]] = None,
        next_records: Optional[List[L0Record]] = None,
    ) -> OverlayResult:
        """Apply a protocol operation to a single L0Record with window context."""
        op_name = operation.operation_name
        start_time = time.perf_counter()

        # Initialize stats for this operation type
        if op_name not in self.stats_by_op:
            self.stats_by_op[op_name] = OperationStats(operation_name=op_name)
        stats = self.stats_by_op[op_name]

        try:
            # Build operation context
            context = OperationContext(
                current_record=record,
                previous_records=previous_records or [],
                next_records=next_records or [],
            )

            # Step 1: Apply operation (returns NEW record, original unchanged)
            mutated, intent = operation.apply(context, targets, params)

            # Step 2: Check protocol invariants on MUTATED state (single-slot)
            violation = self.checker.check(record, mutated)

            duration_ms = (time.perf_counter() - start_time) * 1000

            if violation:
                self._global_failed_count += 1
                stats.failure_count += 1
                stats.violation_count += 1
                stats.total_duration_ms += duration_ms
                stats.violations_by_rule[violation.rule_name] = (
                    stats.violations_by_rule.get(violation.rule_name, 0) + 1
                )
                stats.failure_reasons[f"invariant_violation:{violation.rule_name}"] += 1

                logger.warning(
                    f"Invariant violation in slot {record.slot}: "
                    f"{violation.rule_name} — {violation.description}"
                )
                result = OverlayResult(
                    success=False,
                    original=record,
                    mutated=None,
                    intent=None,
                    violation=violation,
                    operation_name=op_name,
                    duration_ms=duration_ms,
                    reason=f"invariant_violation:{violation.rule_name}",
                )
                self.results.append(result)
                return result

            # FIX v1.3.3 — Issue #1: Sequence validation BEFORE accepting
            # Step 3: Add to sequence buffer and check cross-slot invariants
            temp_buffer = self._sequence_buffer + [(record, mutated)]
            sequence_violations = self.checker.check_sequence(temp_buffer)

            if sequence_violations:
                # Sequence invalid — reject this mutation
                self._global_failed_count += 1
                stats.failure_count += 1
                stats.violation_count += len(sequence_violations)
                stats.total_duration_ms += duration_ms

                for sv in sequence_violations:
                    stats.violations_by_rule[sv.rule_name] = (
                        stats.violations_by_rule.get(sv.rule_name, 0) + 1
                    )
                    stats.failure_reasons[f"sequence_violation:{sv.rule_name}"] += 1

                logger.warning(
                    f"Sequence violation in slot {record.slot}: "
                    f"{sequence_violations[0].rule_name} — {sequence_violations[0].description}"
                )
                result = OverlayResult(
                    success=False,
                    original=record,
                    mutated=None,
                    intent=None,
                    violation=sequence_violations[0],
                    operation_name=op_name,
                    duration_ms=duration_ms,
                    reason=f"sequence_violation:{sequence_violations[0].rule_name}",
                )
                self.results.append(result)
                return result

            # Step 4: Accept mutation — update buffer and store intent
            self._sequence_buffer = temp_buffer
            # Trim buffer if it exceeds max size
            if len(self._sequence_buffer) > self._buffer_max_size:
                self._sequence_buffer = self._sequence_buffer[-self._buffer_max_size:]

            self.intents.append(intent)
            self._global_success_count += 1
            stats.success_count += 1
            stats.total_duration_ms += duration_ms

            result = OverlayResult(
                success=True,
                original=record,
                mutated=mutated,
                intent=intent,
                violation=None,
                operation_name=op_name,
                duration_ms=duration_ms,
            )
            self.results.append(result)
            return result

        except Exception as e:
            duration_ms = (time.perf_counter() - start_time) * 1000
            self._global_failed_count += 1
            stats.failure_count += 1
            stats.error_count += 1
            stats.total_duration_ms += duration_ms
            stats.failure_reasons[f"exception:{type(e).__name__}"] += 1

            logger.error(f"Operation failed on slot {record.slot}: {e}")
            result = OverlayResult(
                success=False,
                original=record,
                mutated=None,
                intent=None,
                violation=None,
                operation_name=op_name,
                duration_ms=duration_ms,
                reason=f"exception:{type(e).__name__}:{str(e)}",
            )
            self.results.append(result)
            return result

    def apply_to_sequence(
        self,
        records: List[L0Record],
        operation: ProtocolOperation,
        targets: List[str],
        params: Dict[str, Any],
        target_slots: Optional[List[int]] = None,
    ) -> List[OverlayResult]:
        """
        Apply operation to a sequence of records with window context.

        For each record, provides previous/next records as context
        for window-aware operations.
        """
        results = []
        target_set = set(target_slots) if target_slots else None

        for i, record in enumerate(records):
            if target_set is not None and record.slot not in target_set:
                results.append(OverlayResult(
                    success=True,
                    original=record,
                    mutated=record,
                    intent=None,
                    violation=None,
                    operation_name="noop",
                    duration_ms=0.0,
                    reason="slot_not_in_target_set",
                ))
                continue

            # Build window context
            prev_records = records[max(0, i - 5):i]  # Previous 5 records
            next_records = records[i + 1:min(len(records), i + 6)]  # Next 5 records

            result = self.apply(
                record=record,
                operation=operation,
                targets=targets,
                params=params,
                previous_records=prev_records,
                next_records=next_records,
            )
            results.append(result)

        return results

    def get_intent_log(self) -> List[OperationIntent]:
        """Return all successfully applied intents."""
        return list(self.intents)

    def get_stats(self) -> Dict[str, Any]:
        """Return application statistics."""
        total = self._global_success_count + self._global_failed_count
        return {
            "success_count": self._global_success_count,
            "failed_count": self._global_failed_count,
            "total_attempts": total,
            "success_rate": self._global_success_count / max(1, total),
            "sequence_buffer_size": len(self._sequence_buffer),
            "per_operation": {
                name: stats.to_dict()
                for name, stats in self.stats_by_op.items()
            },
        }

    def get_results(self) -> List[OverlayResult]:
        """Return all overlay results for audit."""
        return list(self.results)

    def get_sequence_buffer(self) -> List[Tuple[L0Record, L0Record]]:
        """Return current sequence buffer for debugging."""
        return list(self._sequence_buffer)

    def reset(self):
        """Reset engine state for new scenario run."""
        self.intents = []
        self.results = []
        self.stats_by_op = {}
        self._global_success_count = 0
        self._global_failed_count = 0
        self._sequence_buffer = []