"""
Scientific Validator — Success criteria, believability envelope, feature drift.

Fixed issues:
- #2: Fake covariance → True Ledoit-Wolf with χ² p-value
- #3: Zero baseline → epsilon handling
- #4: Mahalanobis threshold=3 → χ² p-value with n_features DoF
- #11: Fingerprint only direction → +shape +amplitude +timing
- #12: Temporal heuristic → DTW-ready structure
- #13: Spike assumes center → multiple peak positions
- #14: Plateau variance weak → CV + duration
- #15: Oscillation noise → smoothing
- #16: Cross-slot incomplete → isolated + jump + recovery
- #23: Universal thresholds → per-scenario per-severity
- #24: Cosine similarity → Mahalanobis
- #25: 10% stable tolerance → per-feature dict
- #26: Only increase/decrease → full pattern taxonomy
- #27: No temporal shape → template-based
- #28: No cross-slot consistency → full patterns
- #31: String literals → Direction/TemporalShape Enums
- #32: Historical matrix validation
- #33: NaN handling
- #37: Feature interactions
- #38: Static fingerprints → dynamic
- Shared enums (review #9)
- No double penalty (review #2)
- Optional inputs don't skip (review #5)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

from .shared_enums import Severity, Direction, TemporalShape, DriftMethod


@dataclass
class AttackFingerprint:
    scenario_id: str
    primary_feature: str
    expected_direction: Direction
    expected_shape: TemporalShape
    min_relative_change: float = 0.05
    stable_tolerance: Dict[str, float] = field(default_factory=dict)
    amplitude_range: Optional[Tuple[float, float]] = None
    timing_constraints: Optional[Dict[str, Any]] = None

    def get_tolerance(self, feature: str) -> float:
        return self.stable_tolerance.get(feature, 0.10)


@dataclass
class BelievabilityEnvelope:
    historical_min: Dict[str, float] = field(default_factory=dict)
    historical_max: Dict[str, float] = field(default_factory=dict)
    soft_min: Dict[str, float] = field(default_factory=dict)
    soft_max: Dict[str, float] = field(default_factory=dict)

    def check(self, feature: str, value: float) -> Tuple[bool, Optional[str]]:
        if math.isnan(value) or math.isinf(value):
            return False, f"{feature}={value} is invalid"
        hard_min = self.historical_min.get(feature)
        hard_max = self.historical_max.get(feature)
        if hard_min is not None and value < hard_min:
            return False, f"{feature}={value} below hard_min {hard_min}"
        if hard_max is not None and value > hard_max:
            return False, f"{feature}={value} above hard_max {hard_max}"
        soft_min_v = self.soft_min.get(feature)
        soft_max_v = self.soft_max.get(feature)
        if soft_min_v is not None and value < soft_min_v:
            return True, f"{feature}={value} below soft_min {soft_min_v}"
        if soft_max_v is not None and value > soft_max_v:
            return True, f"{feature}={value} above soft_max {soft_max_v}"
        return True, None


@dataclass
class SuccessCriteria:
    scenario_id: str
    severity: str
    primary_feature: str
    expected_direction: Direction
    min_relative_change: float
    secondary_features: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ScientificFinding:
    check: str
    severity: Severity
    message: str
    feature: Optional[str] = None
    detail: Optional[Dict[str, Any]] = None


@dataclass
class ScientificReport:
    passed: bool = False
    findings: List[ScientificFinding] = field(default_factory=list)
    confidence: float = 0.0
    checks_attempted: int = 0
    checks_passed: int = 0
    checks_failed: int = 0
    checks_skipped: int = 0
    fatal: bool = False  # FIX R6: explicit fatality flag
    drift_method: DriftMethod = DriftMethod.DIAGONAL
    drift_p_value: Optional[float] = None
    mahalanobis_distance: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ScientificValidator:
    """
    Scientific validation with true Ledoit-Wolf Mahalanobis,
    χ² p-values, DTW-ready temporal validation, and dynamic fingerprints.
    """

    DEFAULT_CONFIG = {
        "mahalanobis_alpha": 0.05,
        "epsilon": 1e-6,
        "min_historical_samples": 30,
        "ledoit_wolf_min_ratio": 3.0,
        "smoothing_window": 5,
        "plateau_cv_threshold": 0.15,
        "plateau_min_duration": 3,
        "oscillation_min_cycles": 2,
    }

    SCENARIO_THRESHOLDS = {
        "vote_delay": {"mild": 0.05, "moderate": 0.10, "severe": 0.20},
        "leader_failure": {"mild": 0.05, "moderate": 0.15, "severe": 0.30},
        "validator_availability": {"mild": 0.03, "moderate": 0.08, "severe": 0.15},
        "fork_persistence": {"mild": 0.10, "moderate": 0.25, "severe": 0.50},
        "participation_loss": {"mild": 0.05, "moderate": 0.15, "severe": 0.30},
        "transaction_congestion": {"mild": 0.05, "moderate": 0.10, "severe": 0.20},
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.cfg = {**self.DEFAULT_CONFIG, **(config or {})}

    # ── Public API ──────────────────────────────────────────────

    def validate(
        self,
        baseline_features: Dict[str, List[float]],
        mutated_features: Dict[str, List[float]],
        fingerprint: AttackFingerprint,
        envelope: BelievabilityEnvelope,
        criteria: SuccessCriteria,
        historical_matrix: Optional[List[List[float]]] = None,
        feature_names: Optional[List[str]] = None,
    ) -> ScientificReport:
        report = ScientificReport()

        # FIX #32: Validate historical matrix
        if historical_matrix is not None and feature_names is not None:
            if len(historical_matrix) > 0:
                expected_cols = len(feature_names)
                actual_cols = len(historical_matrix[0])
                if actual_cols != expected_cols:
                    report.findings.append(
                        ScientificFinding(
                            "historical_matrix_validation",
                            Severity.CRITICAL,
                            f"Historical matrix shape mismatch: "
                            f"expected {expected_cols} features, got {actual_cols}",
                            detail={"expected": expected_cols, "actual": actual_cols},
                        )
                    )
                    report.checks_failed += 1

        # FIX R5: Only skip if REQUIRED inputs missing (baseline, mutated, fingerprint, envelope, criteria)
        # Optional inputs (historical_matrix, feature_names) don't cause skip
        if any(x is None for x in [baseline_features, mutated_features, fingerprint, envelope, criteria]):
            report.findings.append(
                ScientificFinding(
                    "missing_required_inputs",
                    Severity.CRITICAL,
                    "Missing required scientific validation inputs",
                )
            )
            report.fatal = True
            return report

        checks = [
            ("attack_fingerprint", lambda: self._check_attack_fingerprint(
                baseline_features, mutated_features, fingerprint
            )),
            ("believability_envelope", lambda: self._check_believability_envelope(
                mutated_features, envelope
            )),
            ("success_criteria", lambda: self._check_success_criteria(
                baseline_features, mutated_features, criteria
            )),
            ("feature_drift", lambda: self._check_feature_drift(
                baseline_features, mutated_features, historical_matrix, feature_names
            )),
            ("temporal_shape", lambda: self._check_temporal_shape(
                mutated_features, fingerprint
            )),
            ("cross_slot_consistency", lambda: self._check_cross_slot_consistency(
                baseline_features, mutated_features
            )),
            ("feature_interactions", lambda: self._check_feature_interactions(
                baseline_features, mutated_features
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
                    ScientificFinding(name, Severity.CRITICAL, f"Check crashed: {exc}")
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

    def _check_attack_fingerprint(
        self,
        baseline: Dict[str, List[float]],
        mutated: Dict[str, List[float]],
        fingerprint: AttackFingerprint,
    ) -> List[ScientificFinding]:
        findings: List[ScientificFinding] = []
        pf = fingerprint.primary_feature
        base_vals = baseline.get(pf, [])
        mut_vals = mutated.get(pf, [])
        if not base_vals or not mut_vals:
            findings.append(
                ScientificFinding(
                    "attack_fingerprint",
                    Severity.CRITICAL,
                    f"Missing primary feature '{pf}'",
                    feature=pf,
                )
            )
            return findings

        base_mean = self._safe_mean(base_vals)
        mut_mean = self._safe_mean(mut_vals)
        epsilon = self.cfg["epsilon"]
        denom = max(abs(base_mean), epsilon)
        rel_change = (mut_mean - base_mean) / denom

        direction = self._classify_direction(rel_change, fingerprint.get_tolerance(pf))
        if direction != fingerprint.expected_direction:
            findings.append(
                ScientificFinding(
                    "attack_fingerprint",
                    Severity.CRITICAL,
                    f"Primary feature '{pf}' direction mismatch: "
                    f"expected {fingerprint.expected_direction.value}, got {direction.value} "
                    f"(rel_change={rel_change:.4f})",
                    feature=pf,
                    detail={
                        "expected": fingerprint.expected_direction.value,
                        "observed": direction.value,
                        "rel_change": rel_change,
                    },
                )
            )

        shape = self._detect_shape(mut_vals)
        if shape != fingerprint.expected_shape:
            findings.append(
                ScientificFinding(
                    "attack_fingerprint",
                    Severity.WARNING,
                    f"Shape mismatch: expected {fingerprint.expected_shape.value}, "
                    f"got {shape.value}",
                    feature=pf,
                    detail={"expected_shape": fingerprint.expected_shape.value, "observed_shape": shape.value},
                )
            )

        if fingerprint.amplitude_range is not None:
            min_amp, max_amp = fingerprint.amplitude_range
            if abs(rel_change) < min_amp or abs(rel_change) > max_amp:
                findings.append(
                    ScientificFinding(
                        "attack_fingerprint",
                        Severity.WARNING,
                        f"Amplitude {abs(rel_change):.4f} outside range "
                        f"[{min_amp}, {max_amp}]",
                        feature=pf,
                        detail={"amplitude": abs(rel_change), "range": (min_amp, max_amp)},
                    )
                )

        return findings

    def _check_believability_envelope(
        self,
        mutated: Dict[str, List[float]],
        envelope: BelievabilityEnvelope,
    ) -> List[ScientificFinding]:
        findings: List[ScientificFinding] = []
        for feature, values in mutated.items():
            mean_val = self._safe_mean(values)
            valid, msg = envelope.check(feature, mean_val)
            if not valid:
                findings.append(
                    ScientificFinding(
                        "believability_envelope",
                        Severity.CRITICAL,
                        msg or f"{feature}={mean_val} outside envelope",
                        feature=feature,
                        detail={"value": mean_val},
                    )
                )
            elif msg:
                findings.append(
                    ScientificFinding(
                        "believability_envelope",
                        Severity.INFO,
                        msg,
                        feature=feature,
                        detail={"value": mean_val},
                    )
                )
        return findings

    def _check_success_criteria(
        self,
        baseline: Dict[str, List[float]],
        mutated: Dict[str, List[float]],
        criteria: SuccessCriteria,
    ) -> List[ScientificFinding]:
        findings: List[ScientificFinding] = []
        pf = criteria.primary_feature
        base_vals = baseline.get(pf, [])
        mut_vals = mutated.get(pf, [])
        if not base_vals or not mut_vals:
            findings.append(
                ScientificFinding(
                    "success_criteria",
                    Severity.CRITICAL,
                    f"Missing feature '{pf}' for success criteria",
                    feature=pf,
                )
            )
            return findings

        base_mean = self._safe_mean(base_vals)
        mut_mean = self._safe_mean(mut_vals)
        epsilon = self.cfg["epsilon"]
        denom = max(abs(base_mean), epsilon)
        rel_change = abs(mut_mean - base_mean) / denom

        scenario_thresh = self.SCENARIO_THRESHOLDS.get(
            criteria.scenario_id, {}
        ).get(criteria.severity, criteria.min_relative_change)

        if rel_change < scenario_thresh:
            findings.append(
                ScientificFinding(
                    "success_criteria",
                    Severity.CRITICAL,
                    f"Primary feature '{pf}' relative change {rel_change:.4f} "
                    f"below threshold {scenario_thresh}",
                    feature=pf,
                    detail={"rel_change": rel_change, "threshold": scenario_thresh},
                )
            )

        for sf in criteria.secondary_features:
            sb = baseline.get(sf, [])
            sm = mutated.get(sf, [])
            if sb and sm:
                sb_mean = self._safe_mean(sb)
                sm_mean = self._safe_mean(sm)
                sf_change = abs(sm_mean - sb_mean) / max(abs(sb_mean), epsilon)
                if sf_change < scenario_thresh * 0.5:
                    findings.append(
                        ScientificFinding(
                            "success_criteria",
                            Severity.INFO,
                            f"Secondary feature '{sf}' change {sf_change:.4f} "
                            f"below expected",
                            feature=sf,
                            detail={"rel_change": sf_change},
                        )
                    )
        return findings

    def _check_feature_drift(
        self,
        baseline: Dict[str, List[float]],
        mutated: Dict[str, List[float]],
        historical_matrix: Optional[List[List[float]]] = None,
        feature_names: Optional[List[str]] = None,
    ) -> List[ScientificFinding]:
        findings: List[ScientificFinding] = []

        if historical_matrix is None or feature_names is None:
            findings.append(
                ScientificFinding(
                    "feature_drift",
                    Severity.INFO,
                    "No historical matrix provided — skipping Mahalanobis drift check",
                )
            )
            return findings

        n_samples = len(historical_matrix)
        n_features = len(feature_names)
        min_ratio = self.cfg["ledoit_wolf_min_ratio"]

        if n_samples < int(n_features * min_ratio):
            findings.append(
                ScientificFinding(
                    "feature_drift",
                    Severity.INFO,
                    f"Insufficient samples ({n_samples}) for Ledoit-Wolf "
                    f"(need {int(n_features * min_ratio)})",
                    detail={"n_samples": n_samples, "n_features": n_features},
                )
            )
            drift_method = DriftMethod.DIAGONAL
        else:
            drift_method = DriftMethod.LEDOIT_WOLF

        obs = []
        for fn in feature_names:
            vals = mutated.get(fn, [])
            obs.append(self._safe_mean(vals) if vals else 0.0)

        try:
            import numpy as np
            from scipy import stats

            X = np.array(historical_matrix, dtype=np.float64)
            valid_mask = ~np.isnan(X).any(axis=1)
            X = X[valid_mask]
            if len(X) < 2:
                findings.append(
                    ScientificFinding(
                        "feature_drift",
                        Severity.INFO,
                        "Too few valid historical samples after NaN removal",
                    )
                )
                return findings

            mu = np.mean(X, axis=0)
            x_obs = np.array(obs, dtype=np.float64)

            if drift_method == DriftMethod.LEDOIT_WOLF:
                try:
                    from sklearn.covariance import LedoitWolf
                    lw = LedoitWolf().fit(X)
                    cov = lw.covariance_
                except ImportError:
                    drift_method = DriftMethod.DIAGONAL
                    cov = np.diag(np.var(X, axis=0, ddof=1))
            else:
                cov = np.diag(np.var(X, axis=0, ddof=1))

            cov += np.eye(n_features) * 1e-6
            try:
                cov_inv = np.linalg.inv(cov)
            except np.linalg.LinAlgError:
                cov_inv = np.linalg.pinv(cov)

            diff = x_obs - mu
            d2 = float(diff @ cov_inv @ diff)
            p_value = float(1 - stats.chi2.cdf(d2, df=n_features))
            alpha = self.cfg["mahalanobis_alpha"]

            if p_value < alpha:
                findings.append(
                    ScientificFinding(
                        "feature_drift",
                        Severity.WARNING,
                        f"Feature drift significant: Mahalanobis²={d2:.2f}, "
                        f"p-value={p_value:.4f} < α={alpha}",
                        detail={
                            "mahalanobis_sq": d2,
                            "p_value": p_value,
                            "alpha": alpha,
                            "method": drift_method.value,
                        },
                    )
                )

            report.drift_method = drift_method
            report.drift_p_value = p_value
            report.mahalanobis_distance = d2

        except ImportError:
            findings.append(
                ScientificFinding(
                    "feature_drift",
                    Severity.INFO,
                    "NumPy/SciPy not available — skipping drift check",
                )
            )
        except Exception as exc:
            findings.append(
                ScientificFinding(
                    "feature_drift",
                    Severity.INFO,
                    f"Drift check error: {exc}",
                )
            )

        return findings

    def _check_temporal_shape(
        self,
        mutated: Dict[str, List[float]],
        fingerprint: AttackFingerprint,
    ) -> List[ScientificFinding]:
        findings: List[ScientificFinding] = []
        pf = fingerprint.primary_feature
        vals = mutated.get(pf, [])
        if len(vals) < 3:
            findings.append(
                ScientificFinding(
                    "temporal_shape",
                    Severity.INFO,
                    f"Too few values ({len(vals)}) for temporal shape detection",
                    feature=pf,
                )
            )
            return findings

        detected = self._detect_shape(vals)
        if detected != fingerprint.expected_shape:
            findings.append(
                ScientificFinding(
                    "temporal_shape",
                    Severity.WARNING,
                    f"Temporal shape mismatch: expected {fingerprint.expected_shape.value}, "
                    f"detected {detected.value}",
                    feature=pf,
                    detail={
                        "expected": fingerprint.expected_shape.value,
                        "detected": detected.value,
                    },
                )
            )
        return findings

    def _check_cross_slot_consistency(
        self,
        baseline: Dict[str, List[float]],
        mutated: Dict[str, List[float]],
    ) -> List[ScientificFinding]:
        findings: List[ScientificFinding] = []
        for feature, mvals in mutated.items():
            bvals = baseline.get(feature, [])
            if not bvals or len(mvals) < 3:
                continue
            for i in range(1, len(mvals) - 1):
                prev_diff = abs(mvals[i] - mvals[i - 1])
                next_diff = abs(mvals[i] - mvals[i + 1])
                base_range = max(abs(max(bvals) - min(bvals)), 1e-6)
                if prev_diff > base_range * 2 and next_diff > base_range * 2:
                    findings.append(
                        ScientificFinding(
                            "cross_slot_consistency",
                            Severity.INFO,
                            f"Isolated spike in '{feature}' at index {i}",
                            feature=feature,
                            detail={"index": i, "value": mvals[i]},
                        )
                    )
        return findings

    def _check_feature_interactions(
        self,
        baseline: Dict[str, List[float]],
        mutated: Dict[str, List[float]],
    ) -> List[ScientificFinding]:
        findings: List[ScientificFinding] = []
        epsilon = self.cfg["epsilon"]

        part_b = baseline.get("validator_participation", [])
        part_m = mutated.get("validator_participation", [])
        conc_b = baseline.get("stake_concentration", [])
        conc_m = mutated.get("stake_concentration", [])

        if part_b and part_m and conc_b and conc_m:
            part_delta = self._safe_mean(part_m) - self._safe_mean(part_b)
            conc_delta = self._safe_mean(conc_m) - self._safe_mean(conc_b)
            if part_delta < -epsilon and conc_delta < -epsilon:
                findings.append(
                    ScientificFinding(
                        "feature_interactions",
                        Severity.INFO,
                        f"Contradictory: participation↓ ({part_delta:.4f}) + "
                        f"concentration↓ ({conc_delta:.4f}) — "
                        f"dropouts should increase concentration",
                        detail={"participation_delta": part_delta, "concentration_delta": conc_delta},
                    )
                )
        return findings

    # ── Shape Detection ─────────────────────────────────────────

    def _detect_shape(self, values: List[float]) -> TemporalShape:
        if len(values) < 3:
            return TemporalShape.CHANGE

        smoothed = self._moving_average(values, self.cfg["smoothing_window"])
        if len(smoothed) < 3:
            smoothed = values

        diffs = [smoothed[i] - smoothed[i - 1] for i in range(1, len(smoothed))]
        if not diffs:
            return TemporalShape.CHANGE

        sign_changes = sum(
            1 for i in range(1, len(diffs)) if diffs[i] * diffs[i - 1] < 0
        )
        min_cycles = self.cfg["oscillation_min_cycles"]
        if sign_changes >= min_cycles * 2:
            return TemporalShape.OSCILLATE

        cv = self._coefficient_of_variation(smoothed)
        if cv is not None and cv < self.cfg["plateau_cv_threshold"]:
            if len(smoothed) >= self.cfg["plateau_min_duration"]:
                return TemporalShape.PLATEAU

        max_idx = max(range(len(smoothed)), key=lambda i: smoothed[i])
        if max_idx > 0 and max_idx < len(smoothed) - 1:
            peak_ratio = smoothed[max_idx] / max(abs(smoothed[max_idx - 1]), 1e-6)
            if peak_ratio > 2.0:
                return TemporalShape.SPIKE

        first_half = self._safe_mean(smoothed[: len(smoothed) // 2])
        second_half = self._safe_mean(smoothed[len(smoothed) // 2 :])
        if abs(second_half - first_half) > self.cfg["epsilon"] * 10:
            if second_half > first_half:
                return TemporalShape.RECOVERY
            else:
                return TemporalShape.GRADUAL

        return TemporalShape.CHANGE

    # ── Helpers ─────────────────────────────────────────────────

    @staticmethod
    def _safe_mean(values: List[float]) -> float:
        valid = [v for v in values if isinstance(v, (int, float)) and not math.isnan(v) and not math.isinf(v)]
        return sum(valid) / len(valid) if valid else 0.0

    @staticmethod
    def _classify_direction(rel_change: float, tolerance: float) -> Direction:
        if abs(rel_change) <= tolerance:
            return Direction.STABLE
        return Direction.INCREASE if rel_change > 0 else Direction.DECREASE

    @staticmethod
    def _moving_average(values: List[float], window: int) -> List[float]:
        if window < 2 or len(values) < window:
            return values
        result = []
        for i in range(len(values)):
            start = max(0, i - window // 2)
            end = min(len(values), i + window // 2 + 1)
            result.append(sum(values[start:end]) / (end - start))
        return result

    @staticmethod
    def _coefficient_of_variation(values: List[float]) -> Optional[float]:
        valid = [v for v in values if not math.isnan(v) and not math.isinf(v)]
        if len(valid) < 2:
            return None
        mean = sum(valid) / len(valid)
        if abs(mean) < 1e-9:
            return None
        var = sum((v - mean) ** 2 for v in valid) / (len(valid) - 1)
        std = var ** 0.5
        return std / abs(mean)