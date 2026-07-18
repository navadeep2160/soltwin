"""SolTwin v9.1 — L1 Delta
Pure statistics computation. NO thresholds. NO anomaly detection.

Per Bible:
- Computes mean, std, z-score, percentile ONLY
- Uses leave-one-out baseline (current sample NOT in baseline)
- Returns BaselineState for provenance
- All configuration from FeatureRegistry
"""

import logging
import math
from collections import deque
from typing import Dict, List, Optional

from src.core.models import L1Record, DeltaMetrics, BaselineState
from src.feature_store.registry import FeatureRegistry

logger = logging.getLogger(__name__)


class L1Delta:
    """Computes rolling baselines and z-scores for L1 features.

    ARCHITECTURE (per Bible §Stage 4):
    HIERARCHY:
        1. HISTORICAL baseline (from Baseline Builder) — preferred
        2. ROLLING baseline (computed from previous samples) — fallback
        3. WARMUP — insufficient samples, no statistics

    STATISTICAL CORRECTNESS (LEAVE-ONE-OUT):
        For each feature at each slot:
            1. Window contains ONLY previous samples (not current)
            2. Compute baseline from window
            3. Compute z-score: (current_value - baseline_mean) / baseline_std
            4. Append current sample to window for FUTURE baselines
        
        This ensures the current observation NEVER contaminates its own baseline.
    """

    def __init__(self, registry: Optional[FeatureRegistry] = None):
        self._registry = registry or FeatureRegistry()
        
        # Initialize per-feature windows from registry
        self._windows: Dict[str, deque] = {}
        for feature_name in self._registry.get_feature_names():
            window_size = self._registry.get_window_size(feature_name)
            self._windows[feature_name] = deque(maxlen=window_size)
            logger.debug("L1Delta: %s window=%s", feature_name, window_size)
        
        # Historical baselines from Baseline Builder (Bible Stage 5)
        self._baselines: Dict[str, Dict] = {}

    def load_baseline(self, feature_name: str, baseline: Dict) -> None:
        """Load pre-computed baseline from Baseline Builder."""
        self._baselines[feature_name] = baseline
        logger.info("Loaded HISTORICAL baseline for %s: mean=%.6f, std=%.6f, n=%s",
                    feature_name,
                    baseline.get("mean", 0),
                    baseline.get("std", 0),
                    baseline.get("sample_count", "unknown"))

    def compute(self, l1: L1Record) -> Dict[str, DeltaMetrics]:
        """Compute delta metrics for all L1 features."""
        return {
            "vote_count": self._compute_delta("vote_count", l1.vote_count, l1.slot),
            "vote_hash_diversity": self._compute_delta("vote_hash_diversity", l1.vote_hash_diversity, l1.slot),
            "largest_fork_stake_share": self._compute_delta("largest_fork_stake_share", l1.largest_fork_stake_share, l1.slot),
            "empty_slot_rate": self._compute_delta("empty_slot_rate", l1.empty_slot_rate, l1.slot),
            "vote_to_tx_ratio": self._compute_delta("vote_to_tx_ratio", l1.vote_to_tx_ratio, l1.slot),
            "consecutive_empty": self._compute_delta("consecutive_empty", l1.consecutive_empty, l1.slot),
            "vote_delay_variance": self._compute_delta("vote_delay_variance", l1.vote_delay_variance, l1.slot),
            "validator_participation": self._compute_delta("validator_participation", l1.validator_participation, l1.slot),
            "stake_concentration": self._compute_delta("stake_concentration", l1.stake_concentration, l1.slot),
            "leader_diversity": self._compute_delta("leader_diversity", l1.leader_diversity, l1.slot),
            "leader_failure_rate": self._compute_delta("leader_failure_rate", l1.leader_failure_rate, l1.slot),
        }

    def _compute_delta(self, feature: str, value: float, slot: int) -> DeltaMetrics:
        """Compute z-score with LEAVE-ONE-OUT baseline.
        
        CRITICAL: The current observation is NEVER in its own baseline.
        
        Procedure:
            1. Capture previous samples: window currently has ONLY past values
            2. Compute baseline from previous samples
            3. Compute z-score against that baseline
            4. AFTER all computation, append current to window for future slots
        """
        window = self._windows[feature]
        
        # CASE 1: Historical baseline available (preferred per Bible)
        if feature in self._baselines:
            # Historical baselines are pre-computed from reference data
            # Current sample never enters historical baseline
            result = self._compute_historical(feature, value, list(window), slot)
            window.append(value)  # Append for future rolling fallback
            return result
        
        # Get warmup requirement from registry
        warmup_needed = self._registry.get_warmup(feature)
        
        # Capture previous samples BEFORE any mutation
        previous_values = list(window)
        n = len(previous_values)
        if n == 0:
            return self._warmup_delta(feature, value, 0, self._registry.get_warmup(feature))
        
        # CASE 2: Not enough previous samples for reliable statistics
        if n == 0 or n < warmup_needed:
            # Append current sample for future baselines, but don't use it now
            window.append(value)
            return self._warmup_delta(feature, value, n, warmup_needed)
        
        # CASE 3: Rolling baseline — compute from PREVIOUS samples only
        # previous_values contains ONLY past samples (not current)
        result = self._rolling_delta(feature, value, previous_values, slot)
        
        # NOW append current sample for future baselines
        window.append(value)
        
        return result

    def _compute_historical(self, feature: str, value: float, 
                            previous_values: List[float], slot: int) -> DeltaMetrics:
        """Compute delta using historical baseline."""
        baseline = self._baselines[feature]
        mean = baseline.get("mean", 0)
        std = baseline.get("std", 1)
        std = max(std, 1e-10)
        z_score = (value - mean) / std
        
        return DeltaMetrics(
            feature_name=feature,
            value=value,
            z_score=z_score,
            percentile=self._percentile(previous_values, value),
            baseline_mean=mean,
            baseline_std=std,
            baseline=BaselineState(
                source="HISTORICAL",
                ready=True,
                sample_count=baseline.get("sample_count", 0),
                required_samples=0,
                variance_stable=True,
            ),
        )

    def _rolling_delta(self, feature: str, value: float, 
                       previous_values: List[float], slot: int) -> DeltaMetrics:
        """Compute delta using rolling window statistics from PREVIOUS samples.
        
        VERIFIED: previous_values does NOT contain current value.
        """
        n = len(previous_values)
        if n == 0:
            return self._warmup_delta(feature, value, 0, self._registry.get_warmup(feature))
        mean = sum(previous_values) / n
        std = self._std(previous_values) if n > 1 else 0.0
        if std < 1e-6:
            z_score = None  # Zero variance = no meaningful z-score
        else:
            z_score = (value - mean) / std
        
        # Structured logging for research reproducibility
        logger.debug(
            "Delta computed",
            extra={
                "feature": feature,
                "slot": slot,
                "value": value,
                "baseline_mean": mean,
                "baseline_std": std,
                "z_score": z_score,
                "baseline_source": "ROLLING",
                "window_size": n,
            }
        )
        
            
        
        
        return DeltaMetrics(
            feature_name=feature,
            value=value,
            z_score=z_score,
            percentile=self._percentile(previous_values, value),
            baseline_mean=mean,
            baseline_std=std,
            baseline=BaselineState(
                source="ROLLING",
                ready=True,
                sample_count=n,
                required_samples=self._registry.get_warmup(feature),
                variance_stable=True,  # TODO: CV stability check
            ),
        )

    def _warmup_delta(self, feature: str, value: float, 
                      current_n: int, required: int) -> DeltaMetrics:
        """Return warmup state — no statistics computed."""
        return DeltaMetrics(
            feature_name=feature,
            value=value,
            z_score=None,  # HONEST: no z-score during warmup
            percentile=None,  # HONEST: no percentile during warmup
            baseline_mean=None,  # HONEST: no baseline during warmup
            baseline_std=None,  # HONEST: no baseline during warmup
            baseline=BaselineState(
                source="WARMUP",
                ready=False,
                sample_count=current_n,
                required_samples=required,
                variance_stable=False,
            ),
        )

    @staticmethod
    def _std(values: List[float]) -> float:
        """Sample standard deviation (Bessel's correction)."""
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        return math.sqrt(variance)

    @staticmethod
    def _percentile(values: List[float], value: float) -> Optional[float]:
        """Percentile of value within sorted previous values."""
        if not values:
            return None
        sorted_vals = sorted(values)
        count = sum(1 for v in sorted_vals if v <= value)
        return (count / len(sorted_vals)) * 100.0

    def get_diagnostics(self) -> Dict[str, Dict]:
        """Get baseline status for all features."""
        result = {}
        for feature, window in self._windows.items():
            values = list(window)
            n = len(values)
            has_historical = feature in self._baselines
            warmup_needed = self._registry.get_warmup(feature)
            window_size = self._registry.get_window_size(feature)
            
            # Compute effective statistics if available
            effective_mean = None
            effective_std = None
            if n >= 2:
                effective_mean = sum(values) / n
                effective_std = self._std(values)
            
            result[feature] = {
                "samples": n,
                "window_size": window_size,
                "window_fill_pct": round(n / window_size * 100, 1) if window_size > 0 else 0,
                "has_historical": has_historical,
                "baseline_source": "HISTORICAL" if has_historical else (
                    "ROLLING" if n >= warmup_needed else "WARMUP"
                ),
                "ready": has_historical or n >= warmup_needed,
                "warmup_progress": round(min(n / warmup_needed, 1.0) * 100, 1) if (not has_historical and warmup_needed > 0) else 100,

                "effective_mean": round(effective_mean, 6) if effective_mean is not None else None,
                "effective_std": round(effective_std, 6) if effective_std is not None else None,
            }
        return result

    def reset(self) -> None:
        """Clear rolling windows. Historical baselines persist."""
        for window in self._windows.values():
            window.clear()
        logger.info("L1Delta reset complete (historical baselines retained)")