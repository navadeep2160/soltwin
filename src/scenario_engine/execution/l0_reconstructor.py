"""
SolTwin v9.1 — Scenario Engine v1.3.3
L0 Reconstructor: Build Mutated L0 from Intent-Based Overlays

Reconstructs mutated L0 records by re-executing stored intents on original records.
Original records are NEVER modified — copies are created via dataclasses.replace().

Key principle: Reconstruction is deterministic.
Same original + same intents = same mutated output.

FIX v1.3.3 — Issue #9: Added verify_determinism() method.
After reconstruction, compares replay output with stored result to catch
accidental nondeterminism in operations.

FIX v1.3.3 — Issue #3: Uses versioned operation creation for reproducible replay.
Old intents with older operation_version still reconstruct correctly.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

from src.core.models import L0Record

from .protocol_operations import OperationContext, OperationIntent, create_operation

logger = logging.getLogger(__name__)


class L0Reconstructor:
    """
    Rebuilds mutated L0 records from original records + intent log.

    Key properties:
    - Original records are NEVER modified
    - Intents are re-executed to produce identical results
    - Reconstruction is deterministic (verified via verify_determinism)
    - Full provenance chain preserved
    - Window context supported for future multi-slot operations
    - Versioned operations for backward compatibility (FIX v1.3.3 #3)

    How it works:
        Instead of storing field-level patches (old→new), we store:
        - slot, operation_name, operation_version, engine_version, params, targets, seed
        Then we re-create the operation (with correct version) and re-execute it.
        This means: if operation logic changes, old intents still work
        because they contain the full specification of what to do.
    """

    def __init__(self):
        self.reconstruction_log: List[Dict[str, Any]] = []
        self.error_log: List[Dict[str, Any]] = []
        self._determinism_failures: List[Dict[str, Any]] = []

    def reconstruct(
        self,
        original_records: List[L0Record],
        intents: List[OperationIntent],
    ) -> List[L0Record]:
        """
        Reconstruct mutated L0 records by re-executing intents.

        Args:
            original_records: List of original L0Records
            intents: List of OperationIntents to re-execute

        Returns:
            List of mutated L0Records (same length as original_records)
        """
        # Build slot -> intents mapping
        slot_intents: Dict[int, List[OperationIntent]] = {}
        for intent in intents:
            slot = intent.slot
            slot_intents.setdefault(slot, []).append(intent)

        # Build slot -> index mapping for window context
        slot_to_index: Dict[int, int] = {
            record.slot: i for i, record in enumerate(original_records)
        }

        mutated_records = []

        for record in original_records:
            slot = record.slot

            if slot in slot_intents:
                # Re-execute all intents for this slot with window context
                mutated = self._apply_intents(
                    record, slot_intents[slot], original_records, slot_to_index
                )
                mutated_records.append(mutated)
            else:
                # No intents — return original (unchanged)
                mutated_records.append(record)

        return mutated_records

    def _apply_intents(
        self,
        record: L0Record,
        intents: List[OperationIntent],
        all_records: List[L0Record],
        slot_to_index: Dict[int, int],
    ) -> L0Record:
        """Re-execute all intents for a single slot with window context."""
        current = record
        current_slot = record.slot
        current_idx = slot_to_index.get(current_slot, 0)

        for intent in intents:
            try:
                # FIX v1.3.3 — Issue #3: Use versioned operation creation
                # This ensures old intents replay with the correct operation version
                operation = create_operation(
                    operation_name=intent.operation_name,
                    scenario_id="reconstruction",
                    severity="reconstruction",
                    operation_version=intent.operation_version,
                )

                # Build window context for future multi-slot operations
                prev_records = all_records[max(0, current_idx - 5):current_idx]
                next_records = all_records[
                    current_idx + 1:min(len(all_records), current_idx + 6)
                ]

                context = OperationContext(
                    current_record=current,
                    previous_records=prev_records,
                    next_records=next_records,
                    slot_index=current_idx,
                )

                # Re-execute with same parameters
                current, _ = operation.apply(
                    context=context,
                    targets=intent.targets,
                    params=intent.params,
                )

                self.reconstruction_log.append({
                    "slot": current.slot,
                    "operation": intent.operation_name,
                    "operation_version": intent.operation_version,
                    "engine_version": intent.engine_version,
                    "targets_count": len(intent.targets),
                    "success": True,
                })

            except Exception as e:
                logger.error(
                    f"Reconstruction failed for slot {current_slot}, "
                    f"operation {intent.operation_name} v{intent.operation_version}: {e}"
                )
                self.error_log.append({
                    "slot": current_slot,
                    "operation": intent.operation_name,
                    "operation_version": intent.operation_version,
                    "engine_version": intent.engine_version,
                    "error": str(e),
                    "error_type": type(e).__name__,
                })
                # On error, keep current state (don't crash)
                self.reconstruction_log.append({
                    "slot": current.slot,
                    "operation": intent.operation_name,
                    "operation_version": intent.operation_version,
                    "engine_version": intent.engine_version,
                    "targets_count": len(intent.targets),
                    "success": False,
                    "error": str(e),
                })

        return current

    # FIX v1.3.3 — Issue #9: Determinism verification
    def verify_determinism(
        self,
        original_records: List[L0Record],
        expected_mutated: List[L0Record],
        intents: List[OperationIntent],
        tolerance: float = 0.0,
    ) -> Tuple[bool, List[Dict[str, Any]]]:
        """
        Verify that reconstruction produces identical output.

        Args:
            original_records: Original L0Records
            expected_mutated: Expected mutated L0Records (from first run)
            intents: OperationIntents to replay
            tolerance: Allowed difference for float fields (default 0.0 = exact)

        Returns:
            (is_deterministic, list_of_differences)

        This catches accidental nondeterminism in operations.
        Call this after every scenario generation for research-grade verification.
        """
        reconstructed = self.reconstruct(original_records, intents)
        differences = []

        if len(reconstructed) != len(expected_mutated):
            return False, [{
                "type": "length_mismatch",
                "expected": len(expected_mutated),
                "got": len(reconstructed),
            }]

        for i, (expected, actual) in enumerate(zip(expected_mutated, reconstructed)):
            slot_diffs = self._compare_records(expected, actual, tolerance)
            if slot_diffs:
                differences.append({
                    "slot": expected.slot,
                    "index": i,
                    "differences": slot_diffs,
                })

        is_deterministic = len(differences) == 0
        if not is_deterministic:
            self._determinism_failures.extend(differences)
            logger.error(
                f"Determinism check FAILED: {len(differences)} slots differ"
            )

        return is_deterministic, differences

    def _compare_records(
        self,
        expected: L0Record,
        actual: L0Record,
        tolerance: float,
    ) -> List[Dict[str, Any]]:
        """Compare two L0Records field by field."""
        diffs = []

        # Scalar fields
        scalar_fields = ["slot", "blockhash", "parent_slot", "block_time",
                         "leader", "tx_count", "is_empty", "block_known"]
        for field_name in scalar_fields:
            expected_val = getattr(expected, field_name)
            actual_val = getattr(actual, field_name)
            if expected_val != actual_val:
                diffs.append({
                    "field": field_name,
                    "expected": expected_val,
                    "actual": actual_val,
                })

        # Vote transactions
        if len(expected.vote_txs) != len(actual.vote_txs):
            diffs.append({
                "field": "vote_txs_count",
                "expected": len(expected.vote_txs),
                "actual": len(actual.vote_txs),
            })
        else:
            for j, (exp_vt, act_vt) in enumerate(zip(expected.vote_txs, actual.vote_txs)):
                vote_fields = ["voter_identity", "vote_account", "vote_slots",
                               "vote_hash", "stake", "latency_ms", "confirmation_status"]
                for vf in vote_fields:
                    exp_val = getattr(exp_vt, vf)
                    act_val = getattr(act_vt, vf)
                    if isinstance(exp_val, float) and tolerance > 0:
                        if abs(exp_val - act_val) > tolerance:
                            diffs.append({
                                "field": f"vote_txs[{j}].{vf}",
                                "expected": exp_val,
                                "actual": act_val,
                                "tolerance": tolerance,
                            })
                    elif exp_val != act_val:
                        diffs.append({
                            "field": f"vote_txs[{j}].{vf}",
                            "expected": exp_val,
                            "actual": act_val,
                        })

        return diffs

    def get_reconstruction_log(self) -> List[Dict[str, Any]]:
        """Return reconstruction log for audit."""
        return list(self.reconstruction_log)

    def get_error_log(self) -> List[Dict[str, Any]]:
        """Return error log for debugging."""
        return list(self.error_log)

    def get_determinism_failures(self) -> List[Dict[str, Any]]:
        """Return all determinism check failures."""
        return list(self._determinism_failures)

    def get_stats(self) -> Dict[str, Any]:
        """Return reconstruction statistics."""
        total = len(self.reconstruction_log)
        successful = sum(1 for entry in self.reconstruction_log if entry.get("success"))
        failed = total - successful
        return {
            "total_intents": total,
            "successful": successful,
            "failed": failed,
            "success_rate": successful / max(1, total),
            "errors": len(self.error_log),
            "determinism_failures": len(self._determinism_failures),
        }

    def reset(self):
        """Reset reconstructor state."""
        self.reconstruction_log = []
        self.error_log = []
        self._determinism_failures = []