"""
Replay Validator — Reconstruction correctness, feature consistency.

Fixed issues:
- #6: Replay missing feature extraction consistency
- #8: Verify reconstructed == mutated
- #41: JSON hashing → canonical serialization
- #10 (review): Feature consistency checks expected deltas per feature
- Shared enums (review #9)
- No double penalty (review #2)
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .shared_enums import Severity, HashAlgorithm


@dataclass(frozen=True)
class ReplayFinding:
    check: str
    severity: Severity
    message: str
    detail: Optional[Dict[str, Any]] = None


@dataclass
class ReplayReport:
    passed: bool = False
    findings: List[ReplayFinding] = field(default_factory=list)
    confidence: float = 0.0
    checks_attempted: int = 0
    checks_passed: int = 0
    checks_failed: int = 0
    checks_skipped: int = 0
    fatal: bool = False  # FIX R6: explicit fatality flag
    metadata: Dict[str, Any] = field(default_factory=dict)


class ReplayValidator:
    """
    Validates overlay reconstruction and feature extraction consistency.
    Uses canonical serialization for hash verification.
    """

    DEFAULT_CONFIG = {
        "hash_algorithm": HashAlgorithm.SHA256,
        "feature_tolerance": 1e-6,
        "expected_delta_tolerance": 0.05,
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.cfg = {**self.DEFAULT_CONFIG, **(config or {})}

    # ── Public API ──────────────────────────────────────────────

    def validate(
        self,
        original_records: List[Dict[str, Any]],
        mutated_records: List[Dict[str, Any]],
        overlays: List[Dict[str, Any]],
        reconstructed_records: Optional[List[Dict[str, Any]]] = None,
        baseline_features: Optional[Dict[str, List[float]]] = None,
        mutated_features: Optional[Dict[str, List[float]]] = None,
        replayed_features: Optional[Dict[str, List[float]]] = None,
    ) -> ReplayReport:
        report = ReplayReport()

        checks = [
            ("overlay_hash_verification", lambda: self._check_overlay_hashes(
                original_records, overlays
            )),
            ("reconstruction_correctness", lambda: self._check_reconstruction(
                original_records, overlays, mutated_records, reconstructed_records
            )),
            ("feature_extraction_consistency", lambda: self._check_feature_consistency(
                baseline_features, mutated_features, replayed_features
            )),
        ]

        for name, check_fn in checks:
            report.checks_attempted += 1
            try:
                findings = check_fn()
                if not findings:
                    report.checks_passed += 1
                else:
                    report.checks_failed += 1
                    report.findings.extend(findings)
            except Exception as exc:
                report.checks_failed += 1
                report.findings.append(
                    ReplayFinding(name, Severity.CRITICAL, f"Check crashed: {exc}")
                )

        report.confidence = (
            report.checks_passed / report.checks_attempted
            if report.checks_attempted > 0 else 0.0
        )
        # FIX R2: No double penalty — confidence is raw check success only
        report.fatal = any(f.severity == Severity.CRITICAL for f in report.findings)
        report.passed = report.checks_failed == 0
        return report

    # ── Individual Checks ───────────────────────────────────────

    def _check_overlay_hashes(
        self,
        original_records: List[Dict[str, Any]],
        overlays: List[Dict[str, Any]],
    ) -> List[ReplayFinding]:
        findings: List[ReplayFinding] = []
        slot_to_record: Dict[int, Dict[str, Any]] = {}
        for r in original_records:
            s = r.get("slot")
            if isinstance(s, int):
                slot_to_record[s] = r

        for overlay in overlays:
            slot = overlay.get("slot")
            original_hash = overlay.get("original_hash")
            if slot not in slot_to_record:
                findings.append(
                    ReplayFinding(
                        "overlay_hash_verification",
                        Severity.CRITICAL,
                        f"Overlay slot {slot} not found in original records",
                        detail={"slot": slot},
                    )
                )
                continue
            computed_hash = self._canonical_hash(slot_to_record[slot])
            if original_hash != computed_hash:
                findings.append(
                    ReplayFinding(
                        "overlay_hash_verification",
                        Severity.CRITICAL,
                        f"Hash mismatch at slot {slot}: "
                        f"stored={original_hash}, computed={computed_hash}",
                        detail={"slot": slot, "stored": original_hash, "computed": computed_hash},
                    )
                )
        return findings

    def _check_reconstruction(
        self,
        original_records: List[Dict[str, Any]],
        overlays: List[Dict[str, Any]],
        mutated_records: List[Dict[str, Any]],
        reconstructed_records: Optional[List[Dict[str, Any]]],
    ) -> List[ReplayFinding]:
        findings: List[ReplayFinding] = []
        if reconstructed_records is None:
            findings.append(
                ReplayFinding(
                    "reconstruction_correctness",
                    Severity.INFO,
                    "No reconstructed records provided — skipping reconstruction check",
                )
            )
            return findings

        if len(reconstructed_records) != len(mutated_records):
            findings.append(
                ReplayFinding(
                    "reconstruction_correctness",
                    Severity.CRITICAL,
                    f"Record count mismatch: reconstructed={len(reconstructed_records)}, "
                    f"mutated={len(mutated_records)}",
                    detail={
                        "reconstructed_count": len(reconstructed_records),
                        "mutated_count": len(mutated_records),
                    },
                )
            )
            return findings

        key_fields = ["slot", "blockhash", "tx_count", "is_empty", "leader"]
        for i, (rec, mut) in enumerate(zip(reconstructed_records, mutated_records)):
            for field in key_fields:
                r_val = rec.get(field)
                m_val = mut.get(field)
                if r_val != m_val:
                    findings.append(
                        ReplayFinding(
                            "reconstruction_correctness",
                            Severity.CRITICAL,
                            f"Reconstruction mismatch at index {i}, field '{field}': "
                            f"reconstructed={r_val}, mutated={m_val}",
                            detail={"index": i, "field": field, "reconstructed": r_val, "mutated": m_val},
                        )
                    )
        return findings

    def _check_feature_consistency(
        self,
        baseline_features: Optional[Dict[str, List[float]]],
        mutated_features: Optional[Dict[str, List[float]]],
        replayed_features: Optional[Dict[str, List[float]]],
    ) -> List[ReplayFinding]:
        findings: List[ReplayFinding] = []
        if any(f is None for f in [baseline_features, mutated_features, replayed_features]):
            findings.append(
                ReplayFinding(
                    "feature_extraction_consistency",
                    Severity.INFO,
                    "Missing feature data — skipping consistency check",
                )
            )
            return findings

        tolerance = self.cfg["feature_tolerance"]
        delta_tolerance = self.cfg["expected_delta_tolerance"]
        common = set(baseline_features.keys()) & set(mutated_features.keys()) & set(replayed_features.keys())

        for feature in common:
            base = baseline_features[feature]
            mut = mutated_features[feature]
            replay = replayed_features[feature]

            if len(mut) != len(replay):
                findings.append(
                    ReplayFinding(
                        "feature_extraction_consistency",
                        Severity.CRITICAL,
                        f"Feature '{feature}' length mismatch: mutated={len(mut)}, "
                        f"replayed={len(replay)}",
                        detail={"feature": feature, "mutated_len": len(mut), "replayed_len": len(replay)},
                    )
                )
                continue

            mismatches = 0
            for i, (m, r) in enumerate(zip(mut, replay)):
                if isinstance(m, (int, float)) and isinstance(r, (int, float)):
                    if abs(m - r) > tolerance:
                        mismatches += 1

            if mismatches > 0:
                findings.append(
                    ReplayFinding(
                        "feature_extraction_consistency",
                        Severity.CRITICAL,
                        f"Feature '{feature}': {mismatches}/{len(mut)} values mismatch "
                        f"between mutated and replayed",
                        detail={"feature": feature, "mismatches": mismatches, "total": len(mut)},
                    )
                )

            if len(base) == len(mut) and len(base) > 0:
                expected_deltas = [mut[i] - base[i] for i in range(len(base))]
                observed_deltas = [replay[i] - base[i] for i in range(len(base))]
                delta_mismatches = 0
                for i in range(len(expected_deltas)):
                    e = expected_deltas[i]
                    o = observed_deltas[i]
                    if abs(e) > tolerance:
                        rel_err = abs(o - e) / max(abs(e), tolerance)
                        if rel_err > delta_tolerance:
                            delta_mismatches += 1

                if delta_mismatches > 0:
                    findings.append(
                        ReplayFinding(
                            "feature_extraction_consistency",
                            Severity.WARNING,
                            f"Feature '{feature}': {delta_mismatches}/{len(base)} delta mismatches "
                            f"between expected and observed",
                            detail={
                                "feature": feature,
                                "delta_mismatches": delta_mismatches,
                                "total": len(base),
                            },
                        )
                    )

        return findings

    # ── Helpers ─────────────────────────────────────────────────

    def _canonical_hash(self, record: Dict[str, Any]) -> str:
        canonical = self._canonicalize(record)
        data = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        algo = self.cfg["hash_algorithm"]
        if algo == HashAlgorithm.SHA256:
            return hashlib.sha256(data.encode("utf-8")).hexdigest()
        elif algo == HashAlgorithm.BLAKE2B:
            return hashlib.blake2b(data.encode("utf-8")).hexdigest()
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    @staticmethod
    def _canonicalize(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: ReplayValidator._canonicalize(v) for k, v in sorted(obj.items())}
        elif isinstance(obj, list):
            return [ReplayValidator._canonicalize(v) for v in obj]
        elif isinstance(obj, float):
            if math.isnan(obj):
                return "__NaN__"
            if math.isinf(obj):
                return "__Inf__" if obj > 0 else "__-Inf__"
            return round(obj, 12)
        return obj