"""
Protocol Constraint Validator — Solana-specific consensus rules.

NEW: Addresses review issues:
- #5: Vote lockout progression (Tower BFT: 2,4,8,16,...)
- Slot monotonicity
- Parent hash continuity
- Duplicate vote detection
- Stake activation consistency
- True stake conservation (sum before == sum after)
- #17: Bandwidth from config not magic number
- #18: Leader schedule epoch-level validation
- #19: Vote propagation limits
- #20: Resource conservation placeholder → real implementation
- Shared enums (review #9)
- No double penalty (review #2)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Set, Tuple

from .shared_enums import Severity


class ConsensusRule(Enum):
    BANDWIDTH = "bandwidth"
    PROPAGATION = "propagation"
    LEADER_SCHEDULE = "leader_schedule"
    STAKE_CONSERVATION = "stake_conservation"
    VOTE_LOCKOUT = "vote_lockout"
    SLOT_MONOTONICITY = "slot_monotonicity"
    PARENT_HASH_CONTINUITY = "parent_hash_continuity"
    DUPLICATE_VOTE = "duplicate_vote"
    STAKE_ACTIVATION = "stake_activation"


@dataclass(frozen=True)
class ProtocolFinding:
    check: str
    severity: Severity
    message: str
    rule: ConsensusRule
    slot: Optional[int] = None
    detail: Optional[Dict[str, Any]] = None


@dataclass
class ProtocolReport:
    passed: bool = False
    findings: List[ProtocolFinding] = field(default_factory=list)
    confidence: float = 0.0
    checks_attempted: int = 0
    checks_passed: int = 0
    checks_failed: int = 0
    checks_skipped: int = 0
    fatal: bool = False  # FIX R6: explicit fatality flag
    metadata: Dict[str, Any] = field(default_factory=dict)


class ProtocolConstraintValidator:
    """
    Validates Solana protocol-specific constraints.
    All limits loaded from config, no magic numbers.
    """

    DEFAULT_CONFIG = {
        "tx_count_ceiling": 50000,
        "max_propagation_ms": 2000,
        "leader_consecutive_slots": 4,
        "epoch_slots": 432000,
        "vote_lockout_base": 2,
        "vote_lockout_max_depth": 32,
        "supermajority_stake": 0.67,
        "switch_threshold": 0.38,
        "slot_duration_ms": 400,
        "stake_epsilon": 1e-6,
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.cfg = {**self.DEFAULT_CONFIG, **(config or {})}

    # ── Public API ──────────────────────────────────────────────

    def validate(
        self,
        original_records: List[Dict[str, Any]],
        mutated_records: List[Dict[str, Any]],
    ) -> ProtocolReport:
        report = ProtocolReport()
        if not original_records or not mutated_records:
            report.findings.append(
                ProtocolFinding(
                    "empty_input",
                    Severity.CRITICAL,
                    "Missing original or mutated records",
                    rule=ConsensusRule.BANDWIDTH,
                )
            )
            report.fatal = True
            return report

        checks = [
            ("bandwidth_conservation", self._check_bandwidth),
            ("propagation_limits", self._check_propagation),
            ("leader_schedule_enforcement", self._check_leader_schedule),
            ("stake_conservation", self._check_stake_conservation),
            ("vote_lockout_progression", self._check_vote_lockout),
            ("slot_monotonicity", self._check_slot_monotonicity),
            ("parent_hash_continuity", self._check_parent_hash),
            ("duplicate_vote_detection", self._check_duplicate_votes),
            ("stake_activation", self._check_stake_activation),
        ]

        for name, check_fn in checks:
            report.checks_attempted += 1
            try:
                findings = check_fn(original_records, mutated_records)
                if not findings:
                    report.checks_passed += 1
                else:
                    report.checks_failed += 1
                    report.findings.extend(findings)
            except Exception as exc:
                report.checks_failed += 1
                report.findings.append(
                    ProtocolFinding(
                        name, Severity.CRITICAL, f"Check crashed: {exc}",
                        rule=ConsensusRule.BANDWIDTH,
                    )
                )

        report.confidence = (
            report.checks_passed / report.checks_attempted
            if report.checks_attempted > 0 else 0.0
        )
        # FIX R2: No double penalty — confidence is raw check success only
        report.fatal = any(f.severity == Severity.CRITICAL for f in report.findings)
        report.passed = report.checks_failed == 0
        report.metadata = {
            "original_count": len(original_records),
            "mutated_count": len(mutated_records),
        }
        return report

    # ── Individual Checks ───────────────────────────────────────

    def _check_bandwidth(
        self, original: List[Dict[str, Any]], mutated: List[Dict[str, Any]]
    ) -> List[ProtocolFinding]:
        findings: List[ProtocolFinding] = []
        ceiling = self.cfg["tx_count_ceiling"]
        for r in mutated:
            slot = r.get("slot")
            tx_count = r.get("tx_count", 0)
            if isinstance(tx_count, (int, float)) and tx_count > ceiling:
                findings.append(
                    ProtocolFinding(
                        "bandwidth_conservation",
                        Severity.CRITICAL,
                        f"tx_count {tx_count} exceeds ceiling {ceiling} at slot {slot}",
                        rule=ConsensusRule.BANDWIDTH,
                        slot=slot if isinstance(slot, int) else None,
                        detail={"tx_count": tx_count, "ceiling": ceiling},
                    )
                )
        return findings

    def _check_propagation(
        self, original: List[Dict[str, Any]], mutated: List[Dict[str, Any]]
    ) -> List[ProtocolFinding]:
        findings: List[ProtocolFinding] = []
        max_ms = self.cfg["max_propagation_ms"]
        for r in mutated:
            slot = r.get("slot")
            for v in r.get("vote_txs", []):
                if not isinstance(v, dict):
                    continue
                latency = v.get("latency_ms")
                if isinstance(latency, (int, float)) and latency > max_ms:
                    findings.append(
                        ProtocolFinding(
                            "propagation_limits",
                            Severity.WARNING,
                            f"Vote latency {latency}ms exceeds max {max_ms}ms "
                            f"at slot {slot}",
                            rule=ConsensusRule.PROPAGATION,
                            slot=slot if isinstance(slot, int) else None,
                            detail={"latency_ms": latency, "max_ms": max_ms},
                        )
                    )
        return findings

    def _check_leader_schedule(
        self, original: List[Dict[str, Any]], mutated: List[Dict[str, Any]]
    ) -> List[ProtocolFinding]:
        findings: List[ProtocolFinding] = []
        max_run = self.cfg["leader_consecutive_slots"]
        epoch_slots = self.cfg["epoch_slots"]
        leaders: Dict[int, str] = {}
        for r in mutated:
            slot = r.get("slot")
            leader = r.get("leader")
            if isinstance(slot, int) and isinstance(leader, str):
                leaders[slot] = leader

        if leaders:
            sorted_slots = sorted(leaders.keys())
            run_start = sorted_slots[0]
            run_leader = leaders[run_start]
            run_len = 1
            for slot in sorted_slots[1:]:
                if leaders[slot] == run_leader and slot == run_start + run_len:
                    run_len += 1
                    if run_len > max_run:
                        findings.append(
                            ProtocolFinding(
                                "leader_schedule_enforcement",
                                Severity.CRITICAL,
                                f"Leader {run_leader} exceeds {max_run} consecutive slots",
                                rule=ConsensusRule.LEADER_SCHEDULE,
                                slot=slot,
                                detail={"leader": run_leader, "run_length": run_len},
                            )
                        )
                else:
                    run_start = slot
                    run_leader = leaders[slot]
                    run_len = 1

            for slot in sorted(leaders.keys()):
                if slot % epoch_slots == 0:
                    prev_slot = slot - 1
                    if prev_slot in leaders and leaders[prev_slot] == leaders[slot]:
                        findings.append(
                            ProtocolFinding(
                                "leader_schedule_enforcement",
                                Severity.INFO,
                                f"Same leader across epoch boundary at slot {slot}",
                                rule=ConsensusRule.LEADER_SCHEDULE,
                                slot=slot,
                                detail={"leader": leaders[slot]},
                            )
                        )
        return findings

    def _check_stake_conservation(
        self, original: List[Dict[str, Any]], mutated: List[Dict[str, Any]]
    ) -> List[ProtocolFinding]:
        findings: List[ProtocolFinding] = []
        epsilon = self.cfg["stake_epsilon"]

        def total_stake(records: List[Dict[str, Any]]) -> float:
            total = 0.0
            for r in records:
                for v in r.get("vote_txs", []):
                    if isinstance(v, dict):
                        stake = v.get("stake", 0)
                        if isinstance(stake, (int, float)) and not math.isnan(stake) and not math.isinf(stake):
                            total += stake
            return total

        orig_total = total_stake(original)
        mut_total = total_stake(mutated)
        if abs(orig_total - mut_total) > epsilon:
            findings.append(
                ProtocolFinding(
                    "stake_conservation",
                    Severity.CRITICAL,
                    f"Stake not conserved: original={orig_total:.6f}, "
                    f"mutated={mut_total:.6f}, delta={abs(orig_total - mut_total):.6f}",
                    rule=ConsensusRule.STAKE_CONSERVATION,
                    detail={"original": orig_total, "mutated": mut_total},
                )
            )
        return findings

    def _check_vote_lockout(
        self, original: List[Dict[str, Any]], mutated: List[Dict[str, Any]]
    ) -> List[ProtocolFinding]:
        findings: List[ProtocolFinding] = []
        base = self.cfg["vote_lockout_base"]
        max_depth = self.cfg["vote_lockout_max_depth"]

        for r in mutated:
            slot = r.get("slot")
            votes = r.get("vote_txs", [])
            if not isinstance(votes, list) or len(votes) < 2:
                continue
            validator_votes: Dict[str, List[int]] = {}
            for v in votes:
                if not isinstance(v, dict):
                    continue
                vid = v.get("voter_identity")
                vote_slots = v.get("vote_slots", [])
                if isinstance(vid, str) and isinstance(vote_slots, list):
                    validator_votes.setdefault(vid, []).extend(vote_slots)

            for vid, vslots in validator_votes.items():
                vslots = sorted(set(vslots))
                if len(vslots) < 2:
                    continue
                for i in range(1, min(len(vslots), max_depth)):
                    expected_lockout = base * (2 ** (i - 1))
                    actual_gap = vslots[i] - vslots[i - 1]
                    if actual_gap < expected_lockout:
                        findings.append(
                            ProtocolFinding(
                                "vote_lockout_progression",
                                Severity.WARNING,
                                f"Validator {vid} vote gap {actual_gap} < "
                                f"expected lockout {expected_lockout}",
                                rule=ConsensusRule.VOTE_LOCKOUT,
                                slot=slot if isinstance(slot, int) else None,
                                detail={
                                    "validator": vid,
                                    "gap": actual_gap,
                                    "expected_lockout": expected_lockout,
                                },
                            )
                        )
        return findings

    def _check_slot_monotonicity(
        self, original: List[Dict[str, Any]], mutated: List[Dict[str, Any]]
    ) -> List[ProtocolFinding]:
        findings: List[ProtocolFinding] = []
        slots = []
        for r in mutated:
            s = r.get("slot")
            if isinstance(s, int):
                slots.append(s)
        for i in range(1, len(slots)):
            if slots[i] <= slots[i - 1]:
                findings.append(
                    ProtocolFinding(
                        "slot_monotonicity",
                        Severity.CRITICAL,
                        f"Slot {slots[i]} <= previous {slots[i-1]}",
                        rule=ConsensusRule.SLOT_MONOTONICITY,
                        slot=slots[i],
                        detail={"prev": slots[i - 1]},
                    )
                )
        return findings

    def _check_parent_hash(
        self, original: List[Dict[str, Any]], mutated: List[Dict[str, Any]]
    ) -> List[ProtocolFinding]:
        findings: List[ProtocolFinding] = []
        slot_to_hash: Dict[int, str] = {}
        for r in mutated:
            slot = r.get("slot")
            blockhash = r.get("blockhash")
            if isinstance(slot, int) and isinstance(blockhash, str) and blockhash:
                slot_to_hash[slot] = blockhash

        for r in mutated:
            slot = r.get("slot")
            parent_slot = r.get("parent_slot")
            if not isinstance(slot, int) or not isinstance(parent_slot, int):
                continue
            if parent_slot == 0:
                continue
            if parent_slot not in slot_to_hash:
                findings.append(
                    ProtocolFinding(
                        "parent_hash_continuity",
                        Severity.WARNING,
                        f"Slot {slot} parent {parent_slot} not in chain",
                        rule=ConsensusRule.PARENT_HASH_CONTINUITY,
                        slot=slot,
                        detail={"parent_slot": parent_slot},
                    )
                )
        return findings

    def _check_duplicate_votes(
        self, original: List[Dict[str, Any]], mutated: List[Dict[str, Any]]
    ) -> List[ProtocolFinding]:
        findings: List[ProtocolFinding] = []
        for r in mutated:
            slot = r.get("slot")
            votes = r.get("vote_txs", [])
            if not isinstance(votes, list):
                continue
            seen: Dict[str, str] = {}
            for v in votes:
                if not isinstance(v, dict):
                    continue
                vid = v.get("voter_identity")
                vhash = v.get("vote_hash")
                if isinstance(vid, str) and isinstance(vhash, str):
                    if vid in seen and seen[vid] != vhash:
                        findings.append(
                            ProtocolFinding(
                                "duplicate_vote_detection",
                                Severity.CRITICAL,
                                f"Duplicate vote from {vid} at slot {slot}: "
                                f"{seen[vid]} vs {vhash}",
                                rule=ConsensusRule.DUPLICATE_VOTE,
                                slot=slot if isinstance(slot, int) else None,
                                detail={"voter": vid, "hash1": seen[vid], "hash2": vhash},
                            )
                        )
                    seen[vid] = vhash
        return findings

    def _check_stake_activation(
        self, original: List[Dict[str, Any]], mutated: List[Dict[str, Any]]
    ) -> List[ProtocolFinding]:
        findings: List[ProtocolFinding] = []
        for r in mutated:
            slot = r.get("slot")
            for v in r.get("vote_txs", []):
                if not isinstance(v, dict):
                    continue
                activated = v.get("activated_stake", 0)
                deactivating = v.get("deactivating_stake", 0)
                effective = v.get("stake", 0)
                if None in (activated, deactivating, effective):
                    continue
                if not all(isinstance(x, (int, float)) for x in [activated, deactivating, effective]):
                    continue
                expected = activated - deactivating
                if abs(expected - effective) > self.cfg["stake_epsilon"]:
                    findings.append(
                        ProtocolFinding(
                            "stake_activation",
                            Severity.WARNING,
                            f"Stake inconsistency: activated={activated}, "
                            f"deactivating={deactivating}, effective={effective}",
                            rule=ConsensusRule.STAKE_ACTIVATION,
                            slot=slot if isinstance(slot, int) else None,
                            detail={
                                "activated": activated,
                                "deactivating": deactivating,
                                "effective": effective,
                            },
                        )
                    )
        return findings