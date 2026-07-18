"""
dataset_report.py — Production-Grade Dataset Report Generator

Cross-dataset quality comparison with drift metrics, distribution similarity,
duplicate detection, missing value reporting, and feature correlation heatmaps.

v1.3 Spec Compliance: §9.4 (Manifest), §10.2 (Output Products)
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..validation.shared_enums import Recommendation


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DRIFT_METHOD_KL = "kl_divergence"
DRIFT_METHOD_WASSERSTEIN = "wasserstein"
DRIFT_METHOD_EMD = "earth_movers_distance"
TOP_N_DRIFT_FEATURES = 10


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DistributionStats:
    """Statistical summary for a feature distribution."""
    feature_name: str
    mean: float
    median: float
    std: float
    min_val: float
    max_val: float
    q25: float
    q75: float
    skewness: float
    kurtosis: float
    n: int
    missing_count: int
    missing_pct: float
    unique_count: int
    duplicate_count: int


@dataclass(frozen=True)
class DriftMetric:
    """Drift metric between two distributions."""
    feature_name: str
    method: str
    value: float
    threshold: float
    drift_detected: bool
    baseline_mean: float
    mutated_mean: float


@dataclass(frozen=True)
class DatasetComparison:
    """Comparison between two datasets."""
    dataset_a_id: str
    dataset_b_id: str
    kl_divergences: List[DriftMetric]
    wasserstein_distances: List[DriftMetric]
    emd_scores: List[DriftMetric]
    overall_drift_score: float
    top_drift_features: List[DriftMetric] = field(init=False)

    def __post_init__(self) -> None:
        all_metrics = self.kl_divergences + self.wasserstein_distances + self.emd_scores
        sorted_metrics = sorted(all_metrics, key=lambda m: m.value, reverse=True)
        object.__setattr__(self, "top_drift_features", sorted_metrics[:TOP_N_DRIFT_FEATURES])


@dataclass(frozen=True)
class DatasetReport:
    """Complete dataset quality report."""
    dataset_id: str
    source_dataset_id: str
    total_slots: int
    healthy_slots: int
    mutated_slots: int
    stage_distribution: Dict[str, int]
    feature_stats: List[DistributionStats]
    duplicate_count: int
    duplicate_pct: float
    missing_summary: Dict[str, float]
    correlation_matrix: Optional[Dict[str, Dict[str, float]]] = None
    dataset_comparison: Optional[DatasetComparison] = None
    quality_score: float = 0.0
    completeness_pct: float = 0.0
    validity_pct: float = 0.0
    reproducibility_score: float = 0.0
    generated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    generator_version: str = "dataset_report_v1.3.1"


# ---------------------------------------------------------------------------
# Statistical Utilities
# ---------------------------------------------------------------------------

def _compute_distribution_stats(values: List[float], feature_name: str) -> DistributionStats:
    """Compute comprehensive distribution statistics."""
    n_total = len(values)
    missing_count = sum(1 for v in values if v is None or (isinstance(v, float) and math.isnan(v)))
    clean_values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(clean_values)

    if n == 0:
        return DistributionStats(
            feature_name=feature_name,
            mean=0.0, median=0.0, std=0.0, min_val=0.0, max_val=0.0,
            q25=0.0, q75=0.0, skewness=0.0, kurtosis=0.0,
            n=0, missing_count=missing_count, missing_pct=missing_count / max(n_total, 1),
            unique_count=0, duplicate_count=0,
        )

    mean_val = statistics.mean(clean_values)
    median_val = statistics.median(clean_values)
    std_val = statistics.stdev(clean_values) if n > 1 else 0.0
    min_val = min(clean_values)
    max_val = max(clean_values)

    sorted_vals = sorted(clean_values)
    q25 = sorted_vals[n // 4] if n >= 4 else sorted_vals[0]
    q75 = sorted_vals[3 * n // 4] if n >= 4 else sorted_vals[-1]

    # Skewness (Fisher-Pearson)
    if n > 2 and std_val > 0:
        skew = sum((x - mean_val) ** 3 for x in clean_values) / (n * std_val ** 3)
    else:
        skew = 0.0

    # Kurtosis (excess)
    if n > 3 and std_val > 0:
        kurt = sum((x - mean_val) ** 4 for x in clean_values) / (n * std_val ** 4) - 3.0
    else:
        kurt = 0.0

    unique_count = len(set(clean_values))
    duplicate_count = n - unique_count

    return DistributionStats(
        feature_name=feature_name,
        mean=mean_val,
        median=median_val,
        std=std_val,
        min_val=min_val,
        max_val=max_val,
        q25=q25,
        q75=q75,
        skewness=skew,
        kurtosis=kurt,
        n=n,
        missing_count=missing_count,
        missing_pct=missing_count / max(n_total, 1),
        unique_count=unique_count,
        duplicate_count=duplicate_count,
    )


def _kl_divergence(p: List[float], q: List[float], bins: int = 50) -> float:
    """Compute KL divergence between two distributions using histogram binning."""
    if not p or not q:
        return 0.0

    min_val = min(min(p), min(q))
    max_val = max(max(p), max(q))
    if max_val == min_val:
        return 0.0

    # Use numpy for histogram if available
    try:
        hist_p, _ = np.histogram(p, bins=bins, range=(min_val, max_val))
        hist_q, _ = np.histogram(q, bins=bins, range=(min_val, max_val))
    except Exception:
        # Manual histogram fallback
        bin_width = (max_val - min_val) / bins
        hist_p = [0] * bins
        hist_q = [0] * bins
        for val in p:
            idx = min(int((val - min_val) / bin_width), bins - 1)
            hist_p[idx] += 1
        for val in q:
            idx = min(int((val - min_val) / bin_width), bins - 1)
            hist_q[idx] += 1

    # Normalize to probabilities
    total_p = sum(hist_p)
    total_q = sum(hist_q)
    if total_p == 0 or total_q == 0:
        return 0.0

    prob_p = [c / total_p for c in hist_p]
    prob_q = [c / total_q for c in hist_q]

    # KL(P || Q) = sum(P * log(P/Q))
    kl = 0.0
    epsilon = 1e-10
    for pi, qi in zip(prob_p, prob_q):
        if pi > epsilon and qi > epsilon:
            kl += pi * math.log(pi / qi)

    return max(kl, 0.0)


def _wasserstein_distance(p: List[float], q: List[float]) -> float:
    """Compute 1-Wasserstein distance (Earth Mover's Distance)."""
    if not p or not q:
        return 0.0

    p_sorted = sorted(p)
    q_sorted = sorted(q)

    # Use scipy if available for exact computation
    try:
        from scipy.stats import wasserstein_distance as scipy_wd
        return scipy_wd(p_sorted, q_sorted)
    except ImportError:
        pass

    # Approximate via CDF comparison (coarse)
    n_samples = max(len(p_sorted), len(q_sorted))
    p_interp = np.interp(
        np.linspace(0, 1, n_samples),
        np.linspace(0, 1, len(p_sorted)),
        p_sorted,
    ) if len(p_sorted) > 1 else [p_sorted[0]] * n_samples
    q_interp = np.interp(
        np.linspace(0, 1, n_samples),
        np.linspace(0, 1, len(q_sorted)),
        q_sorted,
    ) if len(q_sorted) > 1 else [q_sorted[0]] * n_samples

    return sum(abs(a - b) for a, b in zip(p_interp, q_interp)) / n_samples


def _earth_movers_distance(p: List[float], q: List[float]) -> float:
    """Alias for Wasserstein distance."""
    return _wasserstein_distance(p, q)


def _compute_correlation_matrix(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Compute Pearson correlation matrix for numeric features."""
    if not records:
        return {}

    # Extract numeric features
    feature_names = []
    for k, v in records[0].items():
        if isinstance(v, (int, float)) and k not in ("slot", "parent_slot"):
            feature_names.append(k)

    # Build feature vectors
    vectors: Dict[str, List[float]] = {name: [] for name in feature_names}
    for r in records:
        for name in feature_names:
            val = r.get(name)
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                vectors[name].append(float(val))

    # Compute correlations
    matrix: Dict[str, Dict[str, float]] = {name: {} for name in feature_names}
    for i, name_a in enumerate(feature_names):
        for j, name_b in enumerate(feature_names):
            if i == j:
                matrix[name_a][name_b] = 1.0
            elif i < j:
                corr = _pearson_correlation(vectors[name_a], vectors[name_b])
                matrix[name_a][name_b] = corr
                matrix[name_b][name_a] = corr

    return matrix


def _pearson_correlation(x: List[float], y: List[float]) -> float:
    """Compute Pearson correlation coefficient."""
    if len(x) != len(y) or len(x) < 2:
        return 0.0

    # Filter pairs where both are valid
    pairs = [(a, b) for a, b in zip(x, y)
             if a is not None and b is not None
             and not (isinstance(a, float) and math.isnan(a))
             and not (isinstance(b, float) and math.isnan(b))]

    if len(pairs) < 2:
        return 0.0

    a_vals = [p[0] for p in pairs]
    b_vals = [p[1] for p in pairs]

    mean_a = statistics.mean(a_vals)
    mean_b = statistics.mean(b_vals)

    num = sum((a - mean_a) * (b - mean_b) for a, b in pairs)
    den_a = math.sqrt(sum((a - mean_a) ** 2 for a in a_vals))
    den_b = math.sqrt(sum((b - mean_b) ** 2 for b in b_vals))

    if den_a == 0 or den_b == 0:
        return 0.0

    return num / (den_a * den_b)


def _compute_record_fingerprint(record: Dict[str, Any]) -> str:
    """Compute SHA256 fingerprint of a record for duplicate detection."""
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------

class DatasetReportGenerator:
    """Generate publication-grade dataset quality reports."""

    VERSION = "1.3.1"

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.output_dir = output_dir or Path("reports/datasets")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        dataset_id: str,
        source_dataset_id: str,
        records: List[Dict[str, Any]],
        stage_distribution: Dict[str, int],
        quality_score: float,
        expected_files: Optional[List[str]] = None,
        actual_files: Optional[List[str]] = None,
        manifest: Optional[Dict[str, Any]] = None,
    ) -> DatasetReport:
        """Generate a complete dataset report."""

        total_slots = len(records)
        healthy_slots = stage_distribution.get("S0", 0)
        mutated_slots = total_slots - healthy_slots

        # Feature distribution statistics
        feature_stats = self._compute_all_feature_stats(records)

        # Duplicate detection
        fingerprints = [_compute_record_fingerprint(r) for r in records]
        unique_fps = set(fingerprints)
        duplicate_count = len(fingerprints) - len(unique_fps)
        duplicate_pct = duplicate_count / max(total_slots, 1)

        # Missing value summary
        missing_summary = self._compute_missing_summary(records)

        # Correlation matrix
        correlation_matrix = _compute_correlation_matrix(records)

        # Completeness & validity
        completeness = self._compute_completeness(expected_files, actual_files)
        validity = self._compute_validity(stage_distribution, total_slots)
        reproducibility = self._compute_reproducibility(manifest)

        return DatasetReport(
            dataset_id=dataset_id,
            source_dataset_id=source_dataset_id,
            total_slots=total_slots,
            healthy_slots=healthy_slots,
            mutated_slots=mutated_slots,
            stage_distribution=stage_distribution,
            feature_stats=feature_stats,
            duplicate_count=duplicate_count,
            duplicate_pct=duplicate_pct,
            missing_summary=missing_summary,
            correlation_matrix=correlation_matrix,
            quality_score=quality_score,
            completeness_pct=completeness,
            validity_pct=validity,
            reproducibility_score=reproducibility,
        )

    def compare_datasets(
        self,
        dataset_a_id: str,
        dataset_b_id: str,
        records_a: List[Dict[str, Any]],
        records_b: List[Dict[str, Any]],
        feature_names: Optional[List[str]] = None,
    ) -> DatasetComparison:
        """Compare two datasets using drift metrics."""

        if feature_names is None:
            feature_names = []
            if records_a:
                for k, v in records_a[0].items():
                    if isinstance(v, (int, float)) and k not in ("slot", "parent_slot"):
                        feature_names.append(k)

        kl_metrics: List[DriftMetric] = []
        wasserstein_metrics: List[DriftMetric] = []
        emd_metrics: List[DriftMetric] = []

        for name in feature_names:
            vals_a = [r[name] for r in records_a if name in r and isinstance(r[name], (int, float))]
            vals_b = [r[name] for r in records_b if name in r and isinstance(r[name], (int, float))]

            if not vals_a or not vals_b:
                continue

            # KL divergence
            kl_val = _kl_divergence(vals_a, vals_b)
            kl_metrics.append(DriftMetric(
                feature_name=name,
                method=DRIFT_METHOD_KL,
                value=kl_val,
                threshold=0.1,
                drift_detected=kl_val > 0.1,
                baseline_mean=statistics.mean(vals_a),
                mutated_mean=statistics.mean(vals_b),
            ))

            # Wasserstein
            w_val = _wasserstein_distance(vals_a, vals_b)
            wasserstein_metrics.append(DriftMetric(
                feature_name=name,
                method=DRIFT_METHOD_WASSERSTEIN,
                value=w_val,
                threshold=statistics.stdev(vals_a) * 0.5 if len(vals_a) > 1 else 1.0,
                drift_detected=w_val > (statistics.stdev(vals_a) * 0.5 if len(vals_a) > 1 else 1.0),
                baseline_mean=statistics.mean(vals_a),
                mutated_mean=statistics.mean(vals_b),
            ))

            # EMD
            emd_val = _earth_movers_distance(vals_a, vals_b)
            emd_metrics.append(DriftMetric(
                feature_name=name,
                method=DRIFT_METHOD_EMD,
                value=emd_val,
                threshold=statistics.stdev(vals_a) * 0.3 if len(vals_a) > 1 else 1.0,
                drift_detected=emd_val > (statistics.stdev(vals_a) * 0.3 if len(vals_a) > 1 else 1.0),
                baseline_mean=statistics.mean(vals_a),
                mutated_mean=statistics.mean(vals_b),
            ))

        # Overall drift score (average of normalized metrics)
        all_values = [m.value for m in kl_metrics + wasserstein_metrics + emd_metrics]
        overall = statistics.mean(all_values) if all_values else 0.0

        return DatasetComparison(
            dataset_a_id=dataset_a_id,
            dataset_b_id=dataset_b_id,
            kl_divergences=kl_metrics,
            wasserstein_distances=wasserstein_metrics,
            emd_scores=emd_metrics,
            overall_drift_score=overall,
        )

    def _compute_all_feature_stats(
        self, records: List[Dict[str, Any]]
    ) -> List[DistributionStats]:
        """Compute distribution stats for all numeric features."""
        if not records:
            return []

        feature_names = []
        for k, v in records[0].items():
            if isinstance(v, (int, float)) and k not in ("slot", "parent_slot"):
                feature_names.append(k)

        stats_list: List[DistributionStats] = []
        for name in feature_names:
            values = [r[name] for r in records if name in r]
            stats_list.append(_compute_distribution_stats(values, name))

        return stats_list

    def _compute_missing_summary(self, records: List[Dict[str, Any]]) -> Dict[str, float]:
        """Compute missing value percentages per feature."""
        if not records:
            return {}

        feature_names = list(records[0].keys())
        summary: Dict[str, float] = {}
        n = len(records)

        for name in feature_names:
            missing = sum(
                1 for r in records
                if name not in r or r[name] is None or (isinstance(r[name], float) and math.isnan(r[name]))
            )
            summary[name] = missing / max(n, 1)

        return summary

    def _compute_completeness(
        self, expected: Optional[List[str]], actual: Optional[List[str]]
    ) -> float:
        """Compute completeness percentage."""
        if not expected:
            return 1.0
        if not actual:
            return 0.0
        found = sum(1 for f in expected if f in actual)
        return found / len(expected)

    def _compute_validity(self, stage_distribution: Dict[str, int], total_slots: int) -> float:
        """Compute validity percentage (S0 slots / total)."""
        if total_slots == 0:
            return 0.0
        s0_count = stage_distribution.get("S0", 0)
        return s0_count / total_slots

    def _compute_reproducibility(self, manifest: Optional[Dict[str, Any]]) -> float:
        """Compute reproducibility score from manifest completeness."""
        if not manifest:
            return 0.0

        required_keys = [
            "dataset_id", "schema_version", "source_dataset",
            "generation_metadata", "scenarios", "statistics", "reproducibility"
        ]
        found = sum(1 for k in required_keys if k in manifest)
        return found / len(required_keys)

    # ------------------------------------------------------------------
    # Output formats
    # ------------------------------------------------------------------

    def to_markdown(self, report: DatasetReport) -> str:
        """Generate publication-ready Markdown report."""
        lines: List[str] = []
        lines.append(f"# Dataset Report: `{report.dataset_id}`")
        lines.append(f"\n**Source:** {report.source_dataset_id}  ")
        lines.append(f"**Total Slots:** {report.total_slots:,}  ")
        lines.append(f"**Healthy:** {report.healthy_slots:,} ({report.healthy_slots / max(report.total_slots, 1):.1%})  ")
        lines.append(f"**Mutated:** {report.mutated_slots:,} ({report.mutated_slots / max(report.total_slots, 1):.1%})  ")
        lines.append(f"**Quality Score:** {report.quality_score:.3f}  ")
        lines.append(f"**Completeness:** {report.completeness_pct:.1%}  ")
        lines.append(f"**Validity:** {report.validity_pct:.1%}  ")
        lines.append(f"**Reproducibility:** {report.reproducibility_score:.1%}  ")
        lines.append(f"**Duplicates:** {report.duplicate_count:,} ({report.duplicate_pct:.2%})\n")

        # Stage Distribution
        lines.append("## Stage Distribution\n")
        lines.append("| Stage | Count | Percentage |")
        lines.append("|-------|-------|------------|")
        for stage, count in sorted(report.stage_distribution.items()):
            pct = count / max(report.total_slots, 1)
            lines.append(f"| {stage} | {count:,} | {pct:.1%} |")
        lines.append("")

        # Missing Values
        lines.append("## Missing Values\n")
        lines.append("| Feature | Missing % |")
        lines.append("|---------|-----------|")
        for feat, pct in sorted(report.missing_summary.items(), key=lambda x: x[1], reverse=True)[:10]:
            lines.append(f"| {feat} | {pct:.2%} |")
        lines.append("")

        # Feature Statistics
        lines.append("## Feature Distribution Statistics\n")
        lines.append("| Feature | Mean | Median | Std | Min | Max | Skew | Missing % | Duplicates |")
        lines.append("|---------|------|--------|-----|-----|-----|------|-----------|------------|")
        for s in report.feature_stats[:15]:
            lines.append(
                f"| {s.feature_name} | {s.mean:.2f} | {s.median:.2f} | {s.std:.2f} | "
                f"{s.min_val:.2f} | {s.max_val:.2f} | {s.skewness:.2f} | "
                f"{s.missing_pct:.1%} | {s.duplicate_count:,} |"
            )
        lines.append("")

        # Dataset Comparison
        if report.dataset_comparison:
            comp = report.dataset_comparison
            lines.append(f"## Dataset Comparison: {comp.dataset_a_id} vs {comp.dataset_b_id}\n")
            lines.append(f"**Overall Drift Score:** {comp.overall_drift_score:.4f}\n")
            lines.append("### Top Drift Features\n")
            lines.append("| Feature | Method | Value | Threshold | Drift? |")
            lines.append("|---------|--------|-------|-----------|--------|")
            for m in comp.top_drift_features[:10]:
                drift = "YES" if m.drift_detected else "no"
                lines.append(
                    f"| {m.feature_name} | {m.method} | {m.value:.4f} | {m.threshold:.4f} | {drift} |"
                )
            lines.append("")

        return "\n".join(lines)

    def to_json(self, report: DatasetReport) -> Dict[str, Any]:
        """Generate JSON-serializable report."""
        return {
            "dataset_id": report.dataset_id,
            "source_dataset_id": report.source_dataset_id,
            "total_slots": report.total_slots,
            "healthy_slots": report.healthy_slots,
            "mutated_slots": report.mutated_slots,
            "stage_distribution": report.stage_distribution,
            "quality_score": report.quality_score,
            "completeness_pct": report.completeness_pct,
            "validity_pct": report.validity_pct,
            "reproducibility_score": report.reproducibility_score,
            "duplicate_count": report.duplicate_count,
            "duplicate_pct": report.duplicate_pct,
            "missing_summary": report.missing_summary,
            "feature_stats": [
                {
                    "feature_name": s.feature_name,
                    "mean": s.mean,
                    "median": s.median,
                    "std": s.std,
                    "min": s.min_val,
                    "max": s.max_val,
                    "q25": s.q25,
                    "q75": s.q75,
                    "skewness": s.skewness,
                    "kurtosis": s.kurtosis,
                    "n": s.n,
                    "missing_pct": s.missing_pct,
                    "unique_count": s.unique_count,
                    "duplicate_count": s.duplicate_count,
                }
                for s in report.feature_stats
            ],
            "correlation_matrix": report.correlation_matrix,
            "generated_at": report.generated_at,
            "generator_version": report.generator_version,
        }

    def save(self, report: DatasetReport, prefix: Optional[str] = None) -> Tuple[Path, Path]:
        """Save report as Markdown and JSON."""
        prefix = prefix or report.dataset_id
        md_path = self.output_dir / f"{prefix}_dataset_report.md"
        json_path = self.output_dir / f"{prefix}_dataset_report.json"

        md_path.write_text(self.to_markdown(report), encoding="utf-8")
        json_path.write_text(json.dumps(self.to_json(report), indent=2), encoding="utf-8")

        return md_path, json_path