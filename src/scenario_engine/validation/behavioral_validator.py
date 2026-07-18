"""
Behavioral Validator — Cross-feature correlation plausibility.

Fixed issues:
- #45: Spearman on tiny windows → min_samples gate (default 20)
- #46: Participation threshold 33% → 66% warning, 33% critical
- #33: Missing NaN handling
- #37: Feature interaction checks added
- Shared Severity enum (review #9)
- No double penalty — confidence is raw check success (review #2)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .shared_enums import Severity, CorrelationMethod


@dataclass(frozen=True)
class BehavioralFinding:
    check: str
    severity: Severity
    message: str
    slot: Optional[int] = None
    detail: Optional[Dict[str, Any]] = None


@dataclass
class BehavioralReport:
    passed: bool = False
    findings: List[BehavioralFinding] = field(default_factory=list)
    confidence: float = 0.0
    checks_attempted: int = 0
    checks_passed: int = 0
    checks_failed: int = 0
    checks_skipped: int = 0
    fatal: bool = False  # FIX R6: explicit fatality flag
    metadata: Dict[str, Any] = field(default_factory=dict)


class BehavioralValidator:
    """
    Validates cross-feature behavioral plausibility.
    All thresholds configurable.
    """

    DEFAULT_CONFIG = {
        "vote_count_tolerance": 0.05,
        "spearman_min_samples": 20,
        "spearman_min_correlation": 0.3,
        "participation_warning_threshold": 0.66,
        "participation_critical_threshold": 0.33,
        "leader_miss_threshold": 0.10,
        "fork_entropy_min": 0.3,
        "fork_entropy_max": 0.9,
        "latency_slot_threshold": 2,
        "correlation_method": CorrelationMethod.SPEARMAN,
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.cfg = {**self.DEFAULT_CONFIG, **(config or {})}

    # ── Public API ──────────────────────────────────────────────

    def validate(
        self,
        records: List[Dict[str, Any]],
        baseline_records: Optional[List[Dict[str, Any]]] = None,
    ) -> BehavioralReport:
        """FIX R4: baseline_records now accepted and used where applicable."""
        report = BehavioralReport()
        if not records:
            report.findings.append(
                BehavioralFinding("empty_input", Severity.CRITICAL, "No records provided")
            )
            report.fatal = True
            return report

        checks = [
            ("vote_count_vs_participation", self._check_vote_count_participation),
            ("empty_slots_vote_count", self._check_empty_slots_vote_count),
            ("fork_count_vs_share", self._check_fork_count_vs_share),
            ("stake_concentration_vs_participation", self._check_stake_concentration),
            ("leader_failure_vs_empty", self._check_leader_failure_empty),
            ("tx_congestion_vs_ratio", self._check_tx_congestion_ratio),
            ("vote_landing_latency", self._check_vote_landing_latency),
            ("stake_weighted_participation", self._check_stake_weighted_participation),
            ("leader_miss_rate", self._check_leader_miss_rate),
            ("fork_entropy", self._check_fork_entropy),
            ("feature_interactions", self._check_feature_interactions),
        ]

        for name, check_fn in checks:
            report.checks_attempted += 1
            try:
                findings = check_fn(records, baseline_records)
                if not findings:
                    report.checks_passed += 1
                else:
                    report.checks_failed += 1
                    report.findings.extend(findings)
            except Exception as exc:
                report.checks_failed += 1
                report.findings.append(
                    BehavioralFinding(name, Severity.CRITICAL, f"Check crashed: {exc}")
                )

        report.confidence = (
            report.checks_passed / report.checks_attempted
            if report.checks_attempted > 0 else 0.0
        )
        # FIX R2: No double penalty — confidence is raw check success only
        report.fatal = any(f.severity == Severity.CRITICAL for f in report.findings)
        report.passed = report.checks_failed == 0
        report.metadata = {"record_count": len(records)}
        return report

    # ── Individual Checks ───────────────────────────────────────

    def _check_vote_count_participation(
        self, records: List[Dict[str, Any]], _baseline: Any
    ) -> List[BehavioralFinding]:
        findings: List[BehavioralFinding] = []
        tolerance = self.cfg["vote_count_tolerance"]
        for r in records:
            slot = r.get("slot")
            vote_count = self._safe_len(r.get("vote_txs", []))
            participation = r.get("validator_participation")
            total_validators = r.get("total_validators")
            if participation is None or total_validators is None:
                continue
            expected = participation * total_validators
            if expected > 0 and abs(vote_count - expected) / expected > tolerance:
                findings.append(
                    BehavioralFinding(
                        "vote_count_vs_participation",
                        Severity.WARNING,
                        f"Vote count ({vote_count}) deviates from "
                        f"expected ({expected:.1f}) at slot {slot}",
                        slot=slot if isinstance(slot, int) else None,
                        detail={"vote_count": vote_count, "expected": expected},
                    )
                )
        return findings

    def _check_empty_slots_vote_count(
        self, records: List[Dict[str, Any]], _baseline: Any
    ) -> List[BehavioralFinding]:
        findings: List[BehavioralFinding] = []
        for r in records:
            slot = r.get("slot")
            is_empty = r.get("is_empty", False)
            vote_count = self._safe_len(r.get("vote_txs", []))
            if is_empty and vote_count != 0:
                findings.append(
                    BehavioralFinding(
                        "empty_slots_vote_count",
                        Severity.CRITICAL,
                        f"Empty slot {slot} has {vote_count} votes (must be 0)",
                        slot=slot if isinstance(slot, int) else None,
                        detail={"vote_count": vote_count},
                    )
                )
        return findings

    def _check_fork_count_vs_share(
        self, records: List[Dict[str, Any]], _baseline: Any
    ) -> List[BehavioralFinding]:
        findings: List[BehavioralFinding] = []
        for r in records:
            slot = r.get("slot")
            fork_count = r.get("fork_count", 1)
            largest_share = r.get("largest_fork_stake_share", 1.0)
            if isinstance(fork_count, int) and fork_count > 1:
                if largest_share >= 1.0:
                    findings.append(
                        BehavioralFinding(
                            "fork_count_vs_share",
                            Severity.CRITICAL,
                            f"Fork count={fork_count} but largest_share={largest_share} "
                            f"(must be <1.0) at slot {slot}",
                            slot=slot if isinstance(slot, int) else None,
                            detail={"fork_count": fork_count, "largest_share": largest_share},
                        )
                    )
        return findings

    def _check_stake_concentration(
        self, records: List[Dict[str, Any]], _baseline: Any
    ) -> List[BehavioralFinding]:
        findings: List[BehavioralFinding] = []
        min_samples = self.cfg["spearman_min_samples"]
        participation_vals = []
        concentration_vals = []
        for r in records:
            p = r.get("validator_participation")
            c = r.get("stake_concentration")
            if p is not None and c is not None and not (math.isnan(p) or math.isnan(c)):
                participation_vals.append(p)
                concentration_vals.append(c)

        if len(participation_vals) < min_samples:
            findings.append(
                BehavioralFinding(
                    "stake_concentration_vs_participation",
                    Severity.INFO,
                    f"Insufficient samples for Spearman ({len(participation_vals)} < {min_samples})",
                    detail={"samples": len(participation_vals)},
                )
            )
            return findings

        corr = self._spearman_correlation(participation_vals, concentration_vals)
        if corr is not None and corr > -0.1:
            findings.append(
                BehavioralFinding(
                    "stake_concentration_vs_participation",
                    Severity.WARNING,
                    f"Participation↔Concentration correlation={corr:.3f} "
                    f"(expected negative, got weak/positive)",
                    detail={"correlation": corr, "samples": len(participation_vals)},
                )
            )
        return findings

    def _check_leader_failure_empty(
        self, records: List[Dict[str, Any]], _baseline: Any
    ) -> List[BehavioralFinding]:
        findings: List[BehavioralFinding] = []
        min_samples = self.cfg["spearman_min_samples"]
        leader_failures = []
        consecutive_empty = []
        for r in records:
            lf = r.get("leader_failure_count", 0)
            ce = r.get("consecutive_empty", 0)
            if not (math.isnan(lf) if isinstance(lf, float) else False):
                leader_failures.append(lf)
                consecutive_empty.append(ce)

        if len(leader_failures) < min_samples:
            findings.append(
                BehavioralFinding(
                    "leader_failure_vs_consecutive_empty",
                    Severity.INFO,
                    f"Insufficient samples ({len(leader_failures)} < {min_samples})",
                )
            )
            return findings

        corr = self._spearman_correlation(leader_failures, consecutive_empty)
        if corr is not None and corr < 0.1:
            findings.append(
                BehavioralFinding(
                    "leader_failure_vs_consecutive_empty",
                    Severity.WARNING,
                    f"Leader failure↔Empty correlation={corr:.3f} (expected positive)",
                    detail={"correlation": corr},
                )
            )
        return findings

    def _check_tx_congestion_ratio(
        self, records: List[Dict[str, Any]], _baseline: Any
    ) -> List[BehavioralFinding]:
        findings: List[BehavioralFinding] = []
        min_samples = self.cfg["spearman_min_samples"]
        tx_counts = []
        ratios = []
        for r in records:
            tx = r.get("tx_count")
            ratio = r.get("vote_to_tx_ratio")
            if tx is not None and ratio is not None and not math.isnan(ratio):
                tx_counts.append(tx)
                ratios.append(ratio)

        if len(tx_counts) < min_samples:
            findings.append(
                BehavioralFinding(
                    "tx_congestion_vs_ratio",
                    Severity.INFO,
                    f"Insufficient samples ({len(tx_counts)} < {min_samples})",
                )
            )
            return findings

        corr = self._spearman_correlation(tx_counts, ratios)
        if corr is not None and corr > -0.1:
            findings.append(
                BehavioralFinding(
                    "tx_congestion_vs_ratio",
                    Severity.WARNING,
                    f"TX count↔Vote/TX ratio correlation={corr:.3f} (expected negative)",
                    detail={"correlation": corr},
                )
            )
        return findings

    def _check_vote_landing_latency(
        self, records: List[Dict[str, Any]], _baseline: Any
    ) -> List[BehavioralFinding]:
        findings: List[BehavioralFinding] = []
        threshold = self.cfg["latency_slot_threshold"]
        for r in records:
            slot = r.get("slot")
            votes = r.get("vote_txs", [])
            if not isinstance(votes, list):
                continue
            for v in votes:
                if not isinstance(v, dict):
                    continue
                latency = v.get("latency_ms")
                vote_slots = v.get("vote_slots", [])
                if latency is not None and isinstance(latency, (int, float)):
                    slot_latency_ms = threshold * 400
                    if latency > slot_latency_ms:
                        findings.append(
                            BehavioralFinding(
                                "vote_landing_latency",
                                Severity.WARNING,
                                f"Vote latency {latency}ms exceeds {threshold} slots "
                                f"({slot_latency_ms}ms) at slot {slot}",
                                slot=slot if isinstance(slot, int) else None,
                                detail={"latency_ms": latency, "threshold_ms": slot_latency_ms},
                            )
                        )
        return findings

    def _check_stake_weighted_participation(
        self, records: List[Dict[str, Any]], _baseline: Any
    ) -> List[BehavioralFinding]:
        findings: List[BehavioralFinding] = []
        warn_thresh = self.cfg["participation_warning_threshold"]
        crit_thresh = self.cfg["participation_critical_threshold"]
        for r in records:
            slot = r.get("slot")
            participation = r.get("validator_participation")
            if participation is None or not isinstance(participation, (int, float)):
                continue
            if math.isnan(participation):
                continue
            if participation < crit_thresh:
                findings.append(
                    BehavioralFinding(
                        "stake_weighted_participation",
                        Severity.CRITICAL,
                        f"Participation {participation:.1%} below critical threshold "
                        f"({crit_thresh:.1%}) at slot {slot}",
                        slot=slot if isinstance(slot, int) else None,
                        detail={"participation": participation, "threshold": crit_thresh},
                    )
                )
            elif participation < warn_thresh:
                findings.append(
                    BehavioralFinding(
                        "stake_weighted_participation",
                        Severity.WARNING,
                        f"Participation {participation:.1%} below warning threshold "
                        f"({warn_thresh:.1%}) at slot {slot}",
                        slot=slot if isinstance(slot, int) else None,
                        detail={"participation": participation, "threshold": warn_thresh},
                    )
                )
        return findings

    def _check_leader_miss_rate(
        self, records: List[Dict[str, Any]], _baseline: Any
    ) -> List[BehavioralFinding]:
        findings: List[BehavioralFinding] = []
        threshold = self.cfg["leader_miss_threshold"]
        total = len(records)
        if total == 0:
            return findings
        empty_count = sum(1 for r in records if r.get("is_empty", False))
        miss_rate = empty_count / total
        if miss_rate > threshold:
            findings.append(
                BehavioralFinding(
                    "leader_miss_rate",
                    Severity.WARNING,
                    f"Leader miss rate {miss_rate:.1%} exceeds threshold {threshold:.1%}",
                    detail={"miss_rate": miss_rate, "threshold": threshold, "total_slots": total},
                )
            )
        return findings

    def _check_fork_entropy(
        self, records: List[Dict[str, Any]], _baseline: Any
    ) -> List[BehavioralFinding]:
        findings: List[BehavioralFinding] = []
        min_e = self.cfg["fork_entropy_min"]
        max_e = self.cfg["fork_entropy_max"]
        for r in records:
            slot = r.get("slot")
            entropy = r.get("fork_entropy")
            if entropy is None:
                continue
            if not isinstance(entropy, (int, float)) or math.isnan(entropy):
                continue
            if entropy < min_e or entropy > max_e:
                findings.append(
                    BehavioralFinding(
                        "fork_entropy",
                        Severity.WARNING,
                        f"Fork entropy {entropy:.3f} outside range [{min_e}, {max_e}] "
                        f"at slot {slot}",
                        slot=slot if isinstance(slot, int) else None,
                        detail={"entropy": entropy, "range": (min_e, max_e)},
                    )
                )
        return findings

    def _check_feature_interactions(
        self, records: List[Dict[str, Any]], _baseline: Any
    ) -> List[BehavioralFinding]:
        findings: List[BehavioralFinding] = []
        for r in records:
            slot = r.get("slot")
            participation = r.get("validator_participation")
            concentration = r.get("stake_concentration")
            if (
                participation is not None
                and concentration is not None
                and not (math.isnan(participation) or math.isnan(concentration))
            ):
                if participation < 0.5 and concentration < 0.5:
                    findings.append(
                        BehavioralFinding(
                            "feature_interactions",
                            Severity.INFO,
                            f"Low participation ({participation:.2f}) with low "
                            f"concentration ({concentration:.2f}) at slot {slot} — "
                            f"may indicate uniform mass dropout",
                            slot=slot if isinstance(slot, int) else None,
                            detail={
                                "participation": participation,
                                "concentration": concentration,
                            },
                        )
                    )
        return findings

    # ── Statistical Helpers ─────────────────────────────────────

    @staticmethod
    def _spearman_correlation(x: List[float], y: List[float]) -> Optional[float]:
        if len(x) != len(y) or len(x) < 2:
            return None
        try:
            from scipy import stats
            if len(set(x)) == 1 or len(set(y)) == 1:
                return 0.0
            corr, _ = stats.spearmanr(x, y)
            return float(corr) if not math.isnan(corr) else None
        except ImportError:
            return BehavioralValidator._pearson_on_ranks(x, y)

    @staticmethod
    def _pearson_on_ranks(x: List[float], y: List[float]) -> Optional[float]:
        def rank(data: List[float]) -> List[float]:
            sorted_idx = sorted(range(len(data)), key=lambda i: data[i])
            ranks = [0.0] * len(data)
            for rank_pos, idx in enumerate(sorted_idx):
                ranks[idx] = rank_pos + 1
            return ranks
        rx, ry = rank(x), rank(y)
        n = len(rx)
        mean_rx = sum(rx) / n
        mean_ry = sum(ry) / n
        num = sum((rx[i] - mean_rx) * (ry[i] - mean_ry) for i in range(n))
        den_x = sum((v - mean_rx) ** 2 for v in rx) ** 0.5
        den_y = sum((v - mean_ry) ** 2 for v in ry) ** 0.5
        if den_x == 0 or den_y == 0:
            return 0.0
        return num / (den_x * den_y)

    @staticmethod
    def _safe_len(val: Any) -> int:
        if isinstance(val, list):
            return len(val)
        if isinstance(val, int):
            return val
        return 0