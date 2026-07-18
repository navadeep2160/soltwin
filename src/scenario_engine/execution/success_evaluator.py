"""
SolTwin v9.1 — Scenario Engine v1.3.3
Success Evaluator: Expected vs Observed Comparison

BUG FIX v1.3.3-applied: EXPECTED_CHANGES is no longer hardcoded as the only
source of expected changes. The evaluate() method now accepts an optional
expected_changes parameter. If provided, it overrides the hardcoded defaults.
This allows:
  - Per-scenario customization of expected effects
  - YAML-driven expected changes (from scenario config files)
  - Adding new scenario families without modifying this file

The hardcoded EXPECTED_CHANGES dict is kept as FALLBACK DEFAULTS for
backward compatibility.

BUG FIX v1.3.3-applied: evaluate_distribution_shift() now imports scipy at
module level with graceful fallback. If scipy is not available, the method
returns an empty dict with a warning instead of crashing at call time.

CRITICAL: This module does NOT know about detector stages (S0-S4).
Detector stages belong to the Rule Engine, not the Scenario Engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from datetime import datetime

import numpy as np


# BUG FIX v1.3.3: scipy import with graceful fallback
try:
    from scipy import stats
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False
    stats = None  # type: ignore


# =============================================================================
# Scenario Metadata (FIX v1.3.3 — Issue #10)
# =============================================================================

@dataclass
class ScenarioMetadata:
    """
    Full provenance metadata for generated datasets.

    Makes datasets self-describing and reproducible.
    """
    scenario_id: str
    family: str
    severity: str
    engine_version: str
    schema_version: str
    start_slot: int
    end_slot: int
    seed: int
    expected_changes: Dict[str, str] = field(default_factory=dict)
    creation_timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    dataset_identifier: str = ""
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "family": self.family,
            "severity": self.severity,
            "engine_version": self.engine_version,
            "schema_version": self.schema_version,
            "start_slot": self.start_slot,
            "end_slot": self.end_slot,
            "seed": self.seed,
            "expected_changes": self.expected_changes,
            "creation_timestamp": self.creation_timestamp,
            "dataset_identifier": self.dataset_identifier,
            "notes": self.notes,
        }


class SuccessEvaluator:
    """
    Evaluates how well a scenario produced its expected L1 effects.

    BUG FIX v1.3.3: evaluate() now accepts optional expected_changes parameter.
    This allows YAML-driven expected effects instead of hardcoded defaults.

    Input:
        - baseline_l1: L1 features from healthy data
        - mutated_l1: L1 features from mutated data
        - expected_changes: Dict of feature_name → expected_direction (optional)

    Output:
        - per_feature: observed delta, expected delta, match score,
                       variance change, percentile shifts
        - overall: direction_match_pct, cosine_similarity, rmse,
                   correlation, mean_effect_size
    """

    def __init__(self):
        self.results: List[Dict[str, Any]] = []

    def evaluate(
        self,
        baseline_l1: Dict[str, List[float]],
        mutated_l1: Dict[str, List[float]],
        expected_changes: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Compare expected vs observed L1 feature changes.

        BUG FIX v1.3.3: expected_changes is now optional. If not provided,
        falls back to hardcoded EXPECTED_CHANGES defaults.
        If provided, uses the caller's dict (enables YAML-driven configs).

        Args:
            baseline_l1: Dict of feature_name → list of values (healthy)
            mutated_l1: Dict of feature_name → list of values (mutated)
            expected_changes: Which features should change and in what direction.
                            Values: "increase" or "decrease". Optional.

        Returns:
            Evaluation report with distance metrics and distribution analysis
        """
        # BUG FIX v1.3.3: Use provided expected_changes or fall back to defaults
        changes = expected_changes if expected_changes is not None else EXPECTED_CHANGES

        feature_results = {}

        for feature, direction in changes.items():
            if feature not in baseline_l1 or feature not in mutated_l1:
                continue

            baseline_values = np.array(baseline_l1[feature], dtype=float)
            mutated_values = np.array(mutated_l1[feature], dtype=float)

            # Filter NaN values
            valid_mask = ~(np.isnan(baseline_values) | np.isnan(mutated_values))
            if not np.any(valid_mask):
                continue

            baseline_valid = baseline_values[valid_mask]
            mutated_valid = mutated_values[valid_mask]

            # --- Central tendency ---
            baseline_mean = float(np.mean(baseline_valid))
            mutated_mean = float(np.mean(mutated_valid))
            observed_delta = mutated_mean - baseline_mean
            expected_sign = 1.0 if direction == "increase" else -1.0
            direction_match = (observed_delta * expected_sign) > 0

            if baseline_mean != 0 and not np.isnan(baseline_mean):
                relative_change = observed_delta / abs(baseline_mean)
            else:
                relative_change = 0.0

            # --- Variance analysis (FIX v1.3.3 — Issue #5) ---
            baseline_var = float(np.var(baseline_valid))
            mutated_var = float(np.var(mutated_valid))
            variance_delta = mutated_var - baseline_var
            variance_ratio = mutated_var / max(baseline_var, 1e-10)

            baseline_std = float(np.std(baseline_valid))
            if baseline_std > 0:
                effect_size = abs(observed_delta) / baseline_std
            else:
                effect_size = 0.0

            # --- Percentile shifts (FIX v1.3.3 — Issue #5) ---
            percentiles = [10, 25, 50, 75, 90]
            baseline_pcts = {p: float(np.percentile(baseline_valid, p)) for p in percentiles}
            mutated_pcts = {p: float(np.percentile(mutated_valid, p)) for p in percentiles}
            pct_shifts = {p: mutated_pcts[p] - baseline_pcts[p] for p in percentiles}

            # Detect oscillation: high variance change with small mean change
            oscillation_detected = (
                abs(variance_delta) > baseline_var * 0.5
                and abs(relative_change) < 0.1
            )

            feature_results[feature] = {
                "baseline_mean": baseline_mean,
                "mutated_mean": mutated_mean,
                "observed_delta": float(observed_delta),
                "expected_direction": direction,
                "direction_match": bool(direction_match),
                "relative_change": float(relative_change),
                "effect_size": float(effect_size),
                "baseline_variance": baseline_var,
                "mutated_variance": mutated_var,
                "variance_delta": float(variance_delta),
                "variance_ratio": float(variance_ratio),
                "oscillation_detected": bool(oscillation_detected),
                "baseline_percentiles": baseline_pcts,
                "mutated_percentiles": mutated_pcts,
                "percentile_shifts": pct_shifts,
            }

        # Overall metrics
        observed_deltas = [r["observed_delta"] for r in feature_results.values()]
        expected_signs = [
            1.0 if changes[f] == "increase" else -1.0
            for f in feature_results.keys()
        ]

        if observed_deltas and expected_signs:
            obs_vector = np.array(observed_deltas)
            exp_vector = np.array(expected_signs)

            direction_matches = [
                r["direction_match"] for r in feature_results.values()
            ]
            direction_match_pct = float(np.mean(direction_matches) * 100.0)

            obs_norm = np.linalg.norm(obs_vector)
            exp_norm = np.linalg.norm(exp_vector)
            if obs_norm > 0 and exp_norm > 0:
                cosine_sim = float(np.dot(obs_vector, exp_vector) / (obs_norm * exp_norm))
            else:
                cosine_sim = 0.0

            if obs_norm > 0:
                obs_normalized = obs_vector / obs_norm
                exp_normalized = exp_vector / exp_norm
                rmse = float(np.sqrt(np.mean((obs_normalized - exp_normalized) ** 2)))
            else:
                rmse = float('inf')

            if len(observed_deltas) >= 2:
                try:
                    pearson_corr = float(np.corrcoef(obs_vector, exp_vector)[0, 1])
                    if np.isnan(pearson_corr):
                        pearson_corr = 0.0
                except Exception:
                    pearson_corr = 0.0
            else:
                pearson_corr = 0.0

            effect_sizes = [r["effect_size"] for r in feature_results.values()]
            mean_effect_size = float(np.mean(effect_sizes)) if effect_sizes else 0.0

            variance_increases = [
                r["variance_delta"] > 0 for r in feature_results.values()
            ]
            variance_agreement_pct = float(np.mean(variance_increases) * 100.0) if variance_increases else 0.0

            oscillation_count = sum(
                1 for r in feature_results.values() if r["oscillation_detected"]
            )

        else:
            direction_match_pct = 0.0
            cosine_sim = 0.0
            rmse = float('inf')
            pearson_corr = 0.0
            mean_effect_size = 0.0
            variance_agreement_pct = 0.0
            oscillation_count = 0

        report = {
            "feature_results": feature_results,
            "overall": {
                "direction_match_pct": direction_match_pct,
                "cosine_similarity": cosine_sim,
                "rmse": rmse,
                "pearson_correlation": pearson_corr,
                "mean_effect_size": mean_effect_size,
                "variance_agreement_pct": variance_agreement_pct,
                "oscillation_count": oscillation_count,
                "features_evaluated": len(feature_results),
            },
        }

        self.results.append(report)
        return report

    def evaluate_distribution_shift(
        self,
        baseline_l1: Dict[str, List[float]],
        mutated_l1: Dict[str, List[float]],
        features: List[str],
    ) -> Dict[str, Any]:
        """
        Evaluate distribution shift between baseline and mutated data.

        BUG FIX v1.3.3: scipy is imported at module level with graceful fallback.
        If scipy is not available, returns empty dict with warning.

        Computes KS test, Wasserstein distance, and standardized shift
        for each feature.
        """
        # BUG FIX v1.3.3: Check scipy availability
        if not _SCIPY_AVAILABLE:
            import logging
            logging.getLogger(__name__).warning(
                "scipy not available. Distribution shift metrics skipped. "
                "Install scipy for full functionality."
            )
            return {}

        shift_results = {}
        for feature in features:
            if feature not in baseline_l1 or feature not in mutated_l1:
                continue

            baseline = np.array(baseline_l1[feature])
            mutated = np.array(mutated_l1[feature])

            baseline = baseline[~np.isnan(baseline)]
            mutated = mutated[~np.isnan(mutated)]

            if len(baseline) == 0 or len(mutated) == 0:
                continue

            ks_stat, ks_pvalue = stats.ks_2samp(baseline, mutated)
            wasserstein = stats.wasserstein_distance(baseline, mutated)
            mean_shift = float(np.mean(mutated) - np.mean(baseline))
            std_baseline = float(np.std(baseline))
            if std_baseline > 0:
                standardized_shift = mean_shift / std_baseline
            else:
                standardized_shift = 0.0

            shift_results[feature] = {
                "ks_statistic": float(ks_stat),
                "ks_pvalue": float(ks_pvalue),
                "wasserstein_distance": float(wasserstein),
                "mean_shift": mean_shift,
                "standardized_shift": float(standardized_shift),
                "significant": ks_pvalue < 0.05,
            }

        return shift_results

    def get_results(self) -> List[Dict[str, Any]]:
        """Return all evaluation results."""
        return list(self.results)

    def reset(self):
        """Reset evaluator state."""
        self.results = []


# Expected changes per scenario family (FALLBACK DEFAULTS)
# BUG FIX v1.3.3: These are now FALLBACK defaults, not hardcoded requirements.
# Callers can override by passing expected_changes to evaluate().
EXPECTED_CHANGES = {
    "vote_delay": {
        "vote_latency": "increase",
        "vote_delay_variance": "increase",
    },
    "leader_failure": {
        "consecutive_empty": "increase",
        "empty_slot_rate": "increase",
        "vote_count": "decrease",
        "validator_participation": "decrease",
    },
    "validator_availability": {
        "validator_participation": "decrease",
        "stake_concentration": "increase",
        "vote_count": "decrease",
    },
    "fork_persistence": {
        "vote_hash_diversity": "increase",
        "largest_fork_stake_share": "decrease",
        "vote_count": "decrease",
    },
    "participation_loss": {
        "validator_participation": "decrease",
        "vote_count": "decrease",
        "stake_concentration": "increase",
    },
    "transaction_congestion": {
        "vote_to_tx_ratio": "decrease",
        "vote_latency": "increase",
        "vote_count": "decrease",
    },
}