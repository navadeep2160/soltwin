"""SolTwin v9.1 — Baseline Statistics
Pure NumPy. NO SciPy. NO fake ADF.
All fixes applied: NaN mask, CV guard, honest naming, drift delta.
"""

import logging
import numpy as np
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class BaselineStatistics:
    """Compute statistical summaries from feature arrays using NumPy only."""

    @staticmethod
    def compute_all(arr: np.ndarray) -> Optional[Dict[str, any]]:
        """Compute all core statistics for a feature array.

        Returns None if feature is invalid (constant, NaN, insufficient data).
        Logs reason for skipping.
        """
        arr = arr[np.isfinite(arr)]
        n = len(arr)

        if n < 100:
            logger.warning(f"Skipped: insufficient samples ({n} < 100)")
            return None

        # Check for constant feature
        if np.all(arr == arr[0]):
            logger.warning(f"Skipped: constant feature (all values = {arr[0]})")
            return None

        # Check for near-zero variance
        std = np.std(arr, ddof=1)
        if std < 1e-12:
            logger.warning(f"Skipped: near-zero variance (std = {std})")
            return None

        # Core statistics
        mean = float(np.mean(arr))
        median = float(np.median(arr))
        variance = float(np.var(arr, ddof=1))
        min_val = float(np.min(arr))
        max_val = float(np.max(arr))

        # Percentiles
        percentiles = np.percentile(arr, [1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9])
        p01, p05, p10, p25, p50, p75, p90, p95, p99, p999 = map(float, percentiles)

        # Robust statistics
        mad = BaselineStatistics._median_abs_deviation(arr)
        iqr = p75 - p25

        # Distribution shape
        skewness = BaselineStatistics._skewness(arr)
        kurtosis = BaselineStatistics._kurtosis(arr)

        # Feature stability — FIX 4: Guard against near-zero mean
        if abs(mean) < 1e-9:
            cv = None
        else:
            cv = std / abs(mean)

        # Outlier counts — FIX 9
        z_scores = (arr - mean) / std if std > 0 else np.zeros_like(arr)
        outliers_z2 = int(np.sum(np.abs(z_scores) > 2.0))
        outliers_z3 = int(np.sum(np.abs(z_scores) > 3.0))
        outliers_z4 = int(np.sum(np.abs(z_scores) > 4.0))

        # Distribution classification
        dist_shape = BaselineStatistics._classify_distribution(skewness, kurtosis)

        return {
            "mean": mean, "median": median, "std": std, "variance": variance,
            "min": min_val, "max": max_val,
            "p01": p01, "p05": p05, "p10": p10, "p25": p25, "p50": p50,
            "p75": p75, "p90": p90, "p95": p95, "p99": p99, "p999": p999,
            "mad": mad, "iqr": iqr,
            "skewness": skewness, "kurtosis": kurtosis,
            "cv": cv,
            "outliers_z2": outliers_z2,
            "outliers_z3": outliers_z3,
            "outliers_z4": outliers_z4,
            "distribution_shape": dist_shape,
            "sample_count": n,
        }
    def _format_feature_status(feature_name, samples, window_size, variance):
        """Format feature status for human-readable output."""
        fill_pct = (samples / window_size * 100) if window_size > 0 else 0
        
        if samples == 0:
            # Check if this is an L2 feature mistakenly in L1 extractors
            L2_FEATURES = {'vote_concentration', 'fork_entropy', 'vote_entropy', 
                        'chain_depth', 'influence_gini'}
            if feature_name in L2_FEATURES:
                return f"{feature_name:30s} L2_ONLY    samples={samples:4d}/{window_size:5d}  (graph-derived, use L2BaselineBuilder)"
            return f"{feature_name:30s} WARMUP     samples={samples:4d}/{window_size:5d}  fill={fill_pct:.1f}%"
        
        if samples >= window_size and variance < 1e-12:
            return f"{feature_name:30s} STATIC     samples={samples:4d}/{window_size:5d}  fill={fill_pct:.1f}%  variance=0 (expected for healthy data)"
        
        if samples >= window_size:
            return f"{feature_name:30s} READY      samples={samples:4d}/{window_size:5d}  fill={fill_pct:.1f}%"
        
        return f"{feature_name:30s} WARMUP     samples={samples:4d}/{window_size:5d}  fill={fill_pct:.1f}%"

    @staticmethod
    def _median_abs_deviation(arr: np.ndarray) -> float:
        """Median Absolute Deviation — NumPy only."""
        median = np.median(arr)
        abs_deviations = np.abs(arr - median)
        mad = np.median(abs_deviations)
        return float(mad * 1.4826)

    @staticmethod
    def _skewness(arr: np.ndarray) -> float:
        """Sample skewness — NumPy only."""
        n = len(arr)
        mean = np.mean(arr)
        std = np.std(arr, ddof=1)
        if std == 0:
            return 0.0
        return float((np.sum((arr - mean) ** 3) / n) / (std ** 3))

    @staticmethod
    def _kurtosis(arr: np.ndarray) -> float:
        """Excess kurtosis — NumPy only."""
        n = len(arr)
        mean = np.mean(arr)
        std = np.std(arr, ddof=1)
        if std == 0:
            return 0.0
        return float((np.sum((arr - mean) ** 4) / n) / (std ** 4) - 3.0)

    @staticmethod
    def _classify_distribution(skewness: float, kurtosis: float) -> str:
        """Classify distribution shape based on skewness and kurtosis."""
        if abs(skewness) < 0.5 and abs(kurtosis) < 3:
            return "normal"
        elif abs(skewness) >= 1.0:
            return "left_skewed" if skewness < 0 else "right_skewed"
        elif kurtosis > 3:
            return "heavy_tailed"
        elif kurtosis < -1:
            return "light_tailed"
        else:
            return "moderately_skewed"

    @staticmethod
    def compute_rolling_windows(arr: np.ndarray, window_sizes: List[int]) -> Dict[str, Dict[str, float]]:
        """Compute robust statistics for configurable rolling window sizes."""
        arr = arr[np.isfinite(arr)]
        result = {}

        for window in window_sizes:
            window_str = str(window)
            if len(arr) >= window:
                window_data = arr[-window:]

                median = float(np.median(window_data))
                mad = BaselineStatistics._median_abs_deviation(window_data)
                iqr = float(np.percentile(window_data, 75) - np.percentile(window_data, 25))

                result[window_str] = {
                    "mean": round(float(np.mean(window_data)), 6),
                    "std": round(float(np.std(window_data, ddof=1)), 6),
                    "median": round(median, 6),
                    "mad": round(mad, 6),
                    "iqr": round(iqr, 6),
                    "p95": round(float(np.percentile(window_data, 95)), 6),
                }

        return result

    @staticmethod
    def compute_lag1_autocorrelation(arr: np.ndarray) -> Tuple[Optional[float], Optional[str]]:
        """Lag-1 autocorrelation as a stationarity proxy.

        NOT an ADF test. Honest naming.
        Returns (correlation, interpretation).
        """
        arr = arr[np.isfinite(arr)]
        n = len(arr)

        if n < 100:
            return None, None

        y = arr[1:]
        y_lag = arr[:-1]

        corr = float(np.corrcoef(y, y_lag)[0, 1])

        if abs(corr) < 0.1:
            interp = "weak_autocorrelation"
        elif abs(corr) < 0.5:
            interp = "moderate_persistence"
        else:
            interp = "strong_persistence"

        return corr, interp

    @staticmethod
    def compute_drift(arr: np.ndarray) -> Dict[str, Optional[float]]:
        """Compare first 25% vs last 25% of data to detect drift.
        FIX 3: Added drift_delta (mean_last - mean_first).
        """
        arr = arr[np.isfinite(arr)]
        n = len(arr)

        if n < 100:
            return {"mean_first_quartile": None, "mean_last_quartile": None, 
                    "drift_ratio": None, "drift_delta": None}

        q1_end = n // 4
        q3_start = 3 * n // 4

        first_quartile = arr[:q1_end]
        last_quartile = arr[q3_start:]

        mean_first = float(np.mean(first_quartile))
        mean_last = float(np.mean(last_quartile))

        drift_ratio = mean_last / mean_first if mean_first != 0 else None
        drift_delta = mean_last - mean_first  # FIX 3

        return {
            "mean_first_quartile": mean_first,
            "mean_last_quartile": mean_last,
            "drift_ratio": drift_ratio,
            "drift_delta": drift_delta,
        }

    @staticmethod
    def compute_correlation_matrix(feature_data: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
        """Compute pairwise Pearson correlations between features.
        FIX 1: NaN mask — only correlate where BOTH features are finite.
        """
        feature_names = list(feature_data.keys())
        n_features = len(feature_names)

        if n_features < 2:
            return {}

        min_len = min(len(arr) for arr in feature_data.values())

        corr_matrix = {}
        for i, name_i in enumerate(feature_names):
            corr_matrix[name_i] = {}
            for j, name_j in enumerate(feature_names):
                if i == j:
                    corr_matrix[name_i][name_j] = 1.0
                elif i < j:
                    arr_i = feature_data[name_i][-min_len:]
                    arr_j = feature_data[name_j][-min_len:]

                    # FIX 1: Mask NaN/Inf in BOTH arrays simultaneously
                    mask = np.isfinite(arr_i) & np.isfinite(arr_j)
                    arr_i_clean = arr_i[mask]
                    arr_j_clean = arr_j[mask]

                    if len(arr_i_clean) < 10:
                        corr = 0.0
                    else:
                        std_i = np.std(arr_i_clean)
                        std_j = np.std(arr_j_clean)
                        if std_i > 0 and std_j > 0:
                            corr = float(np.corrcoef(arr_i_clean, arr_j_clean)[0, 1])
                        else:
                            corr = 0.0

                    corr_matrix[name_i][name_j] = corr
                    if name_j not in corr_matrix:
                        corr_matrix[name_j] = {}
                    corr_matrix[name_j][name_i] = corr

        return corr_matrix