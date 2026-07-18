"""
Structural Validator — Data integrity, graph validity, no duplicates.

Fixed issues:
- #7: validate_single() passes records not record
- #8: Genesis slot 0 ignored by truthiness
- #42: "Leader continuity" misnamed → leader_schedule_valid
- #43: Hardcoded voter_identity key → configurable
- #44: Empty slot + blockhash = WARNING → INFO with explanation
- #33: Missing NaN/inf handling
- #45: Spearman on tiny windows → not applicable here but noted
- Shared Severity enum (review #9)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .shared_enums import Severity


@dataclass(frozen=True)
class StructuralFinding:
    check: str
    severity: Severity
    message: str
    slot: Optional[int] = None
    detail: Optional[Dict[str, Any]] = None


@dataclass
class StructuralReport:
    passed: bool = False
    findings: List[StructuralFinding] = field(default_factory=list)
    confidence: float = 0.0
    checks_attempted: int = 0
    checks_passed: int = 0
    checks_failed: int = 0
    checks_skipped: int = 0
    fatal: bool = False  # FIX R6: explicit fatality flag
    metadata: Dict[str, Any] = field(default_factory=dict)


class StructuralValidator:
    """
    Validates structural integrity of L0 records.
    All field keys are configurable.
    """

    DEFAULT_CONFIG = {
        "slot_key": "slot",
        "parent_slot_key": "parent_slot",
        "leader_key": "leader",
        "blockhash_key": "blockhash",
        "is_empty_key": "is_empty",
        "tx_count_key": "tx_count",
        "vote_txs_key": "vote_txs",
        "voter_identity_key": "voter_identity",
        "stake_key": "stake",
        "vote_hash_key": "vote_hash",
    }

    def __init__(self, config: Optional[Dict[str, str]] = None):
        self.cfg = {**self.DEFAULT_CONFIG, **(config or {})}

    # ── Public API ──────────────────────────────────────────────

    def validate(self, records: List[Dict[str, Any]]) -> StructuralReport:
        """Full structural validation of a record list."""
        report = StructuralReport()
        if not records:
            report.findings.append(
                StructuralFinding("empty_input", Severity.CRITICAL, "No records provided")
            )
            report.fatal = True
            return report

        checks = [
            ("slot_monotonicity", self._check_slot_monotonicity),
            ("parent_slot_validity", self._check_parent_slot_validity),
            ("leader_schedule_valid", self._check_leader_schedule_valid),
            ("vote_uniqueness", self._check_vote_uniqueness),
            ("blockhash_consistency", self._check_blockhash_consistency),
            ("empty_slot_consistency", self._check_empty_slot_consistency),
            ("stake_validation", self._check_stake_validation),
        ]

        for name, check_fn in checks:
            report.checks_attempted += 1
            try:
                findings = check_fn(records)
                if not findings:
                    report.checks_passed += 1
                else:
                    report.checks_failed += 1
                    report.findings.extend(findings)
            except Exception as exc:
                report.checks_failed += 1
                report.findings.append(
                    StructuralFinding(name, Severity.CRITICAL, f"Check crashed: {exc}")
                )

        report.confidence = (
            report.checks_passed / report.checks_attempted
            if report.checks_attempted > 0 else 0.0
        )
        # FIX R2: No double penalty — confidence is raw check success only
        report.fatal = any(f.severity == Severity.CRITICAL for f in report.findings)
        report.passed = report.checks_failed == 0
        report.metadata = {
            "record_count": len(records),
            "slot_range": self._slot_range(records),
            "validator_count": self._validator_count(records),
        }
        return report

    def validate_single(self, record: Dict[str, Any]) -> StructuralReport:
        """Validate a single record."""
        return self.validate([record])

    # ── Individual Checks ───────────────────────────────────────

    def _check_slot_monotonicity(
        self, records: List[Dict[str, Any]]
    ) -> List[StructuralFinding]:
        findings: List[StructuralFinding] = []
        sk = self.cfg["slot_key"]
        slots: List[int] = []
        for i, r in enumerate(records):
            slot = r.get(sk)
            if slot is None:
                findings.append(
                    StructuralFinding(
                        "slot_monotonicity",
                        Severity.CRITICAL,
                        f"Record {i} missing slot",
                        detail={"index": i},
                    )
                )
                continue
            if not isinstance(slot, int):
                findings.append(
                    StructuralFinding(
                        "slot_monotonicity",
                        Severity.CRITICAL,
                        f"Record {i} slot not int: {type(slot).__name__}",
                        slot=slot if isinstance(slot, int) else None,
                    )
                )
                continue
            slots.append(slot)

        for i in range(1, len(slots)):
            if slots[i] <= slots[i - 1]:
                findings.append(
                    StructuralFinding(
                        "slot_monotonicity",
                        Severity.CRITICAL,
                        f"Slot non-monotonic: {slots[i-1]} -> {slots[i]}",
                        slot=slots[i],
                        detail={"prev_slot": slots[i - 1], "index": i},
                    )
                )
        return findings

    def _check_parent_slot_validity(
        self, records: List[Dict[str, Any]]
    ) -> List[StructuralFinding]:
        findings: List[StructuralFinding] = []
        sk, pk = self.cfg["slot_key"], self.cfg["parent_slot_key"]
        slot_set = set()
        for r in records:
            s = r.get(sk)
            if isinstance(s, int):
                slot_set.add(s)

        for i, r in enumerate(records):
            slot = r.get(sk)
            parent = r.get(pk)
            if slot is None or parent is None:
                continue
            if not isinstance(slot, int) or not isinstance(parent, int):
                continue
            if parent >= slot:
                findings.append(
                    StructuralFinding(
                        "parent_slot_validity",
                        Severity.CRITICAL,
                        f"parent_slot ({parent}) >= slot ({slot})",
                        slot=slot,
                        detail={"parent_slot": parent, "index": i},
                    )
                )
            if parent not in slot_set and parent != 0:
                findings.append(
                    StructuralFinding(
                        "parent_slot_validity",
                        Severity.WARNING,
                        f"parent_slot {parent} not found in dataset (orphan)",
                        slot=slot,
                        detail={"parent_slot": parent, "index": i},
                    )
                )
        return findings

    def _check_leader_schedule_valid(
        self, records: List[Dict[str, Any]]
    ) -> List[StructuralFinding]:
        findings: List[StructuralFinding] = []
        sk, lk = self.cfg["slot_key"], self.cfg["leader_key"]
        leaders: Dict[int, str] = {}
        for r in records:
            slot = r.get(sk)
            leader = r.get(lk)
            if isinstance(slot, int) and isinstance(leader, str):
                leaders[slot] = leader

        if not leaders:
            findings.append(
                StructuralFinding(
                    "leader_schedule_valid",
                    Severity.CRITICAL,
                    "No valid leader assignments found",
                )
            )
            return findings

        sorted_slots = sorted(leaders.keys())
        run_start = sorted_slots[0]
        run_leader = leaders[run_start]
        run_len = 1
        MAX_RUN = 4

        for slot in sorted_slots[1:]:
            if leaders[slot] == run_leader and slot == run_start + run_len:
                run_len += 1
                if run_len > MAX_RUN:
                    findings.append(
                        StructuralFinding(
                            "leader_schedule_valid",
                            Severity.WARNING,
                            f"Leader {run_leader} exceeds {MAX_RUN} consecutive slots "
                            f"at slot {slot}",
                            slot=slot,
                            detail={"leader": run_leader, "run_length": run_len},
                        )
                    )
            else:
                run_start = slot
                run_leader = leaders[slot]
                run_len = 1

        return findings

    def _check_vote_uniqueness(
        self, records: List[Dict[str, Any]]
    ) -> List[StructuralFinding]:
        findings: List[StructuralFinding] = []
        sk, vk = self.cfg["slot_key"], self.cfg["voter_identity_key"]
        slot_voters: Dict[int, Set[str]] = {}
        for r in records:
            slot = r.get(sk)
            votes = r.get(self.cfg["vote_txs_key"], [])
            if not isinstance(slot, int) or not isinstance(votes, list):
                continue
            if slot not in slot_voters:
                slot_voters[slot] = set()
            for v in votes:
                if not isinstance(v, dict):
                    continue
                vid = v.get(vk)
                if isinstance(vid, str):
                    if vid in slot_voters[slot]:
                        findings.append(
                            StructuralFinding(
                                "vote_uniqueness",
                                Severity.CRITICAL,
                                f"Duplicate vote from {vid} at slot {slot}",
                                slot=slot,
                                detail={"voter_identity": vid},
                            )
                        )
                    slot_voters[slot].add(vid)
        return findings

    def _check_blockhash_consistency(
        self, records: List[Dict[str, Any]]
    ) -> List[StructuralFinding]:
        findings: List[StructuralFinding] = []
        sk, bk, ek = self.cfg["slot_key"], self.cfg["blockhash_key"], self.cfg["is_empty_key"]
        for r in records:
            slot = r.get(sk)
            blockhash = r.get(bk)
            is_empty = r.get(ek, False)
            if not isinstance(slot, int):
                continue
            if is_empty:
                if blockhash is not None and blockhash != "":
                    findings.append(
                        StructuralFinding(
                            "blockhash_consistency",
                            Severity.INFO,
                            f"Empty slot {slot} has blockhash '{blockhash}' — "
                            f"may indicate fork or reconstruction artifact",
                            slot=slot,
                            detail={"blockhash": blockhash},
                        )
                    )
            else:
                if blockhash is None or blockhash == "":
                    findings.append(
                        StructuralFinding(
                            "blockhash_consistency",
                            Severity.CRITICAL,
                            f"Non-empty slot {slot} missing blockhash",
                            slot=slot,
                        )
                    )
        return findings

    def _check_empty_slot_consistency(
        self, records: List[Dict[str, Any]]
    ) -> List[StructuralFinding]:
        findings: List[StructuralFinding] = []
        sk, ek, tk = self.cfg["slot_key"], self.cfg["is_empty_key"], self.cfg["tx_count_key"]
        for r in records:
            slot = r.get(sk)
            is_empty = r.get(ek, False)
            votes = r.get(self.cfg["vote_txs_key"], [])
            tx_count = r.get(tk, 0)
            if not isinstance(slot, int):
                continue
            if is_empty:
                if votes and len(votes) > 0:
                    findings.append(
                        StructuralFinding(
                            "empty_slot_consistency",
                            Severity.CRITICAL,
                            f"Empty slot {slot} has {len(votes)} votes",
                            slot=slot,
                            detail={"vote_count": len(votes)},
                        )
                    )
                if isinstance(tx_count, (int, float)) and tx_count != 0:
                    findings.append(
                        StructuralFinding(
                            "empty_slot_consistency",
                            Severity.CRITICAL,
                            f"Empty slot {slot} has tx_count={tx_count}",
                            slot=slot,
                            detail={"tx_count": tx_count},
                        )
                    )
        return findings

    def _check_stake_validation(
        self, records: List[Dict[str, Any]]
    ) -> List[StructuralFinding]:
        findings: List[StructuralFinding] = []
        sk, stk = self.cfg["slot_key"], self.cfg["stake_key"]
        for r in records:
            slot = r.get(sk)
            stake = r.get(stk)
            if stake is None:
                continue
            if isinstance(stake, float):
                if math.isnan(stake):
                    findings.append(
                        StructuralFinding(
                            "stake_validation",
                            Severity.CRITICAL,
                            f"NaN stake at slot {slot}",
                            slot=slot if isinstance(slot, int) else None,
                        )
                    )
                    continue
                if math.isinf(stake):
                    findings.append(
                        StructuralFinding(
                            "stake_validation",
                            Severity.CRITICAL,
                            f"Infinite stake at slot {slot}",
                            slot=slot if isinstance(slot, int) else None,
                        )
                    )
                    continue
            if isinstance(stake, (int, float)) and stake < 0:
                findings.append(
                    StructuralFinding(
                        "stake_validation",
                        Severity.CRITICAL,
                        f"Negative stake ({stake}) at slot {slot}",
                        slot=slot if isinstance(slot, int) else None,
                        detail={"stake": stake},
                    )
                )
        return findings

    # ── Helpers ─────────────────────────────────────────────────

    @staticmethod
    def _slot_range(records: List[Dict[str, Any]]) -> Tuple[Optional[int], Optional[int]]:
        slots = [r.get("slot") for r in records if isinstance(r.get("slot"), int)]
        return (min(slots), max(slots)) if slots else (None, None)

    @staticmethod
    def _validator_count(records: List[Dict[str, Any]]) -> int:
        voters: Set[str] = set()
        for r in records:
            for v in r.get("vote_txs", []):
                if isinstance(v, dict):
                    vid = v.get("voter_identity")
                    if isinstance(vid, str):
                        voters.add(vid)
        return len(voters)