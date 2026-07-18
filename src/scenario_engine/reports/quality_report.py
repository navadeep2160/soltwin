"""
quality_report.py — Production-Grade Quality Report Generator

Validation deep-dive with ROC metrics, stage confusion matrix, trend analysis,
outlier detection, penalty decomposition, and grade scoring.

v1.3 Spec Compliance: §7 (Three-Stage Validation), §8 (Success Evaluation)
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..validation.shared_enums import Severity, Recommendation


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GRADE_THRESHOLDS = [
    (0.95, "A+"), (0.90, "A"), (0.85, "A-"),
    (0.80, "B+"), (0.75, "B"), (0.70, "B-"),
    (0.65, "C+"), (0.60, "C"), (0.55, "C-"),
    (0.50, "D"), (0.00, "F"),
]

TOP_N_OUTLIERS = 10


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StageConfusion:
    """Confusion matrix entry for a single stage."""
    stage: str
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float
    specificity: float


@dataclass(frozen=True)
class PenaltyDecomposition:
    """Quality penalty broken down by source."""
    source: str
    penalty_amount: float
    reason: str


@dataclass(frozen=True)
class TrendPoint:
    """Single point in a quality trend."""
    batch_id: str
    quality: float
    confidence: float
    warnings: int
    criticals: int
    timestamp: str


@dataclass(frozen=True)
class OutlierScenario:
    """Worst-performing scenario with reasons."""
    scenario_id: str
    rank: int
    quality_score: float
    confidence: float
    primary_issue: str
    failing_stages: List[str]
    recommendation: Recommendation


@dataclass(frozen=True)
class StageBreakdown:
    """Aggregated metrics for a validation stage."""
    stage_name: str
    confidence: float
    checks_attempted: int
    checks_passed: int
    checks_failed: int
    checks_skipped: int
    critical_findings: int
    warning_findings: int
    info_findings: int
    pass_rate: float


@dataclass(frozen=True)
class QualityReport:
    """Complete quality analysis report."""
    dataset_id: str
    overall_quality: float
    overall_confidence: float
    overall_grade: str
    stage_breakdowns: List[StageBreakdown]
    confusion_matrix: List[StageConfusion]
    penalty_decomposition: List[PenaltyDecomposition]
    outliers: List[OutlierScenario]
    trends: List[TrendPoint]
    correlation_quality_confidence: float
    correlation_quality_warnings: float
    mean_quality: float
    median_quality: float
    std_quality: float
    min_quality: float
    max_quality: float
    scenarios_evaluated: int
    scenarios_exported: int
    scenarios_rejected: int
    scenarios_review: int
    generated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    generator_version: str = "quality_report_v1.3.1"


# ---------------------------------------------------------------------------
# Statistical Utilities
# ---------------------------------------------------------------------------

def _grade_from_score(score: float) -> str:
    """Convert quality score to letter grade."""
    for threshold, grade in GRADE_THRESHOLDS:
        if score >= threshold:
            return grade
    return "F"


def _compute_confusion(
    predicted: List[bool], actual: List[bool]
) -> Tuple[int, int, int, int, float, float, float, float]:
    """Compute confusion matrix and derived metrics."""
    tp = sum(1 for p, a in zip(predicted, actual) if p and a)
    fp = sum(1 for p, a in zip(predicted, actual) if p and not a)
    tn = sum(1 for p, a in zip(predicted, actual) if not p and not a)
    fn = sum(1 for p, a in zip(predicted, actual) if not p and a)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    specificity = tn / max(tn + fp, 1)

    return tp, fp, tn, fn, precision, recall, f1, specificity


def _pearson_correlation(x: List[float], y: List[float]) -> float:
    """Compute Pearson correlation coefficient."""
    n = len(x)
    if n != len(y) or n < 2:
        return 0.0

    mean_x = statistics.mean(x)
    mean_y = statistics.mean(y)

    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    den_x = math.sqrt(sum((a - mean_x) ** 2 for a in x))
    den_y = math.sqrt(sum((b - mean_y) ** 2 for b in y))

    if den_x == 0 or den_y == 0:
        return 0.0

    return num / (den_x * den_y)


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------

class QualityReportGenerator:
    """Generate publication-grade quality analysis reports."""

    VERSION = "1.3.1"

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.output_dir = output_dir or Path("reports/quality")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        dataset_id: str,
        scenario_results: List[Dict[str, Any]],
        stage_predictions: Optional[Dict[str, List[bool]]] = None,
        stage_ground_truth: Optional[Dict[str, List[bool]]] = None,
        trend_batches: Optional[List[Dict[str, Any]]] = None,
    ) -> QualityReport:
        """Generate a complete quality report."""

        # 1. Stage breakdowns
        stage_breakdowns = self._compute_stage_breakdowns(scenario_results)

        # 2. Confusion matrix (if labels available)
        confusion_matrix = []
        if stage_predictions and stage_ground_truth:
            confusion_matrix = self._compute_confusion_matrix(
                stage_predictions, stage_ground_truth
            )

        # 3. Penalty decomposition
        penalties = self._compute_penalty_decomposition(scenario_results)

        # 4. Outlier analysis
        outliers = self._compute_outliers(scenario_results)

        # 5. Trends
        trends = self._compute_trends(trend_batches or [])

        # 6. Quality statistics
        qualities = [r.get("quality_score", 0.0) for r in scenario_results]
        confidences = [r.get("confidence", 0.0) for r in scenario_results]
        warnings = [r.get("warning_count", 0) for r in scenario_results]

        mean_q = statistics.mean(qualities) if qualities else 0.0
        median_q = statistics.median(qualities) if qualities else 0.0
        std_q = statistics.stdev(qualities) if len(qualities) > 1 else 0.0
        min_q = min(qualities) if qualities else 0.0
        max_q = max(qualities) if qualities else 0.0

        corr_qc = _pearson_correlation(qualities, confidences)
        corr_qw = _pearson_correlation(qualities, warnings)

        # Counts
        exported = sum(1 for r in scenario_results if r.get("recommendation") == Recommendation.EXPORT.value)
        rejected = sum(1 for r in scenario_results if r.get("recommendation") == Recommendation.REJECT.value)
        review = sum(1 for r in scenario_results if r.get("recommendation") == Recommendation.REVIEW.value)

        overall_quality = mean_q
        overall_confidence = statistics.mean(confidences) if confidences else 0.0

        return QualityReport(
            dataset_id=dataset_id,
            overall_quality=overall_quality,
            overall_confidence=overall_confidence,
            overall_grade=_grade_from_score(overall_quality),
            stage_breakdowns=stage_breakdowns,
            confusion_matrix=confusion_matrix,
            penalty_decomposition=penalties,
            outliers=outliers,
            trends=trends,
            correlation_quality_confidence=corr_qc,
            correlation_quality_warnings=corr_qw,
            mean_quality=mean_q,
            median_quality=median_q,
            std_quality=std_q,
            min_quality=min_q,
            max_quality=max_q,
            scenarios_evaluated=len(scenario_results),
            scenarios_exported=exported,
            scenarios_rejected=rejected,
            scenarios_review=review,
        )

    def _compute_stage_breakdowns(
        self, results: List[Dict[str, Any]]
    ) -> List[StageBreakdown]:
        """Aggregate metrics per validation stage."""
        stages: Dict[str, Dict[str, Any]] = {}

        for r in results:
            for stage_result in r.get("stage_results", []):
                name = stage_result.get("stage_name", "unknown")
                if name not in stages:
                    stages[name] = {
                        "confidence_sum": 0.0,
                        "attempted": 0,
                        "passed": 0,
                        "failed": 0,
                        "skipped": 0,
                        "critical": 0,
                        "warning": 0,
                        "info": 0,
                        "count": 0,
                    }
                s = stages[name]
                s["confidence_sum"] += stage_result.get("confidence", 0.0)
                s["attempted"] += stage_result.get("checks_attempted", 0)
                s["passed"] += stage_result.get("checks_passed", 0)
                s["failed"] += stage_result.get("checks_failed", 0)
                s["skipped"] += stage_result.get("checks_skipped", 0)
                s["critical"] += stage_result.get("critical_count", 0)
                s["warning"] += stage_result.get("warning_count", 0)
                s["info"] += stage_result.get("info_count", 0)
                s["count"] += 1

        breakdowns: List[StageBreakdown] = []
        for name, data in sorted(stages.items()):
            count = data["count"]
            attempted = data["attempted"]
            breakdowns.append(StageBreakdown(
                stage_name=name,
                confidence=data["confidence_sum"] / max(count, 1),
                checks_attempted=attempted,
                checks_passed=data["passed"],
                checks_failed=data["failed"],
                checks_skipped=data["skipped"],
                critical_findings=data["critical"],
                warning_findings=data["warning"],
                info_findings=data["info"],
                pass_rate=data["passed"] / max(attempted, 1),
            ))

        return breakdowns

    def _compute_confusion_matrix(
        self,
        predictions: Dict[str, List[bool]],
        ground_truth: Dict[str, List[bool]],
    ) -> List[StageConfusion]:
        """Compute confusion matrix per stage."""
        results: List[StageConfusion] = []

        for stage in sorted(set(predictions.keys()) | set(ground_truth.keys())):
            pred = predictions.get(stage, [])
            truth = ground_truth.get(stage, [])
            min_len = min(len(pred), len(truth))
            if min_len == 0:
                continue

            tp, fp, tn, fn, precision, recall, f1, specificity = _compute_confusion(
                pred[:min_len], truth[:min_len]
            )

            results.append(StageConfusion(
                stage=stage,
                true_positives=tp,
                false_positives=fp,
                true_negatives=tn,
                false_negatives=fn,
                precision=precision,
                recall=recall,
                f1_score=f1,
                specificity=specificity,
            ))

        return results

    def _compute_penalty_decomposition(
        self, results: List[Dict[str, Any]]
    ) -> List[PenaltyDecomposition]:
        """Decompose quality penalties by source."""
        penalties: Dict[str, float] = {}
        reasons: Dict[str, List[str]] = {}

        for r in results:
            for penalty in r.get("penalties", []):
                source = penalty.get("source", "unknown")
                amount = penalty.get("amount", 0.0)
                reason = penalty.get("reason", "")
                penalties[source] = penalties.get(source, 0.0) + amount
                if source not in reasons:
                    reasons[source] = []
                if reason:
                    reasons[source].append(reason)

        decomp: List[PenaltyDecomposition] = []
        for source in sorted(penalties.keys()):
            unique_reasons = list(set(reasons.get(source, [])))
            reason_str = "; ".join(unique_reasons[:3]) if unique_reasons else "Quality degradation"
            decomp.append(PenaltyDecomposition(
                source=source,
                penalty_amount=penalties[source],
                reason=reason_str,
            ))

        return decomp

    def _compute_outliers(
        self, results: List[Dict[str, Any]]
    ) -> List[OutlierScenario]:
        """Identify worst-performing scenarios."""
        scored = []
        for r in results:
            q = r.get("quality_score", 0.0)
            scored.append((q, r))

        scored.sort(key=lambda x: x[0])

        outliers: List[OutlierScenario] = []
        for rank, (q, r) in enumerate(scored[:TOP_N_OUTLIERS], 1):
            failing = []
            for sr in r.get("stage_results", []):
                if sr.get("confidence", 1.0) < 0.5:
                    failing.append(sr.get("stage_name", "unknown"))

            primary = "Low confidence" if not failing else f"Failing: {', '.join(failing[:2])}"

            outliers.append(OutlierScenario(
                scenario_id=r.get("scenario_id", "unknown"),
                rank=rank,
                quality_score=q,
                confidence=r.get("confidence", 0.0),
                primary_issue=primary,
                failing_stages=failing,
                recommendation=Recommendation(r.get("recommendation", "reject")),
            ))

        return outliers

    def _compute_trends(self, batches: List[Dict[str, Any]]) -> List[TrendPoint]:
        """Extract trend points from batch history."""
        trends: List[TrendPoint] = []
        for b in batches:
            trends.append(TrendPoint(
                batch_id=b.get("batch_id", "unknown"),
                quality=b.get("quality_score", 0.0),
                confidence=b.get("confidence", 0.0),
                warnings=b.get("warning_count", 0),
                criticals=b.get("critical_count", 0),
                timestamp=b.get("timestamp", datetime.utcnow().isoformat()),
            ))
        return trends

    # ------------------------------------------------------------------
    # Output formats
    # ------------------------------------------------------------------

    def to_markdown(self, report: QualityReport) -> str:
        """Generate publication-ready Markdown report."""
        lines: List[str] = []
        lines.append(f"# Quality Report: `{report.dataset_id}`")
        lines.append(f"\n**Overall Quality:** {report.overall_quality:.3f}  ")
        lines.append(f"**Overall Confidence:** {report.overall_confidence:.3f}  ")
        lines.append(f"**Grade:** {report.overall_grade}  ")
        lines.append(f"**Scenarios Evaluated:** {report.scenarios_evaluated}  ")
        lines.append(f"**Exported:** {report.scenarios_exported} | **Review:** {report.scenarios_review} | **Rejected:** {report.scenarios_rejected}\n")

        # Stage Breakdown
        lines.append("## Stage Breakdown\n")
        lines.append("| Stage | Confidence | Attempted | Passed | Failed | Skipped | Pass Rate | Critical | Warning | Info |")
        lines.append("|-------|------------|-----------|--------|--------|---------|-----------|----------|---------|------|")
        for s in report.stage_breakdowns:
            lines.append(
                f"| {s.stage_name} | {s.confidence:.3f} | {s.checks_attempted} | {s.checks_passed} | "
                f"{s.checks_failed} | {s.checks_skipped} | {s.pass_rate:.1%} | "
                f"{s.critical_findings} | {s.warning_findings} | {s.info_findings} |"
            )
        lines.append("")

        # Confusion Matrix
        if report.confusion_matrix:
            lines.append("## Stage Confusion Matrix\n")
            lines.append("| Stage | Precision | Recall | F1 | Specificity | TP | FP | TN | FN |")
            lines.append("|-------|-----------|--------|----|-------------|----|----|----|----|")
            for c in report.confusion_matrix:
                lines.append(
                    f"| {c.stage} | {c.precision:.3f} | {c.recall:.3f} | {c.f1_score:.3f} | "
                    f"{c.specificity:.3f} | {c.true_positives} | {c.false_positives} | "
                    f"{c.true_negatives} | {c.false_negatives} |"
                )
            lines.append("")

        # Penalty Decomposition
        lines.append("## Penalty Decomposition\n")
        lines.append("| Source | Total Penalty | Reason |")
        lines.append("|--------|---------------|--------|")
        for p in report.penalty_decomposition:
            lines.append(f"| {p.source} | {p.penalty_amount:.4f} | {p.reason} |")
        lines.append("")

        # Outliers
        lines.append("## Worst Scenarios (Outliers)\n")
        lines.append("| Rank | Scenario | Quality | Confidence | Primary Issue | Failing Stages |")
        lines.append("|------|----------|---------|------------|---------------|----------------|")
        for o in report.outliers:
            failing = ", ".join(o.failing_stages[:3]) if o.failing_stages else "None"
            lines.append(
                f"| {o.rank} | {o.scenario_id} | {o.quality_score:.3f} | {o.confidence:.3f} | "
                f"{o.primary_issue} | {failing} |"
            )
        lines.append("")

        # Quality Statistics
        lines.append("## Quality Statistics\n")
        lines.append(f"- **Mean:** {report.mean_quality:.3f}")
        lines.append(f"- **Median:** {report.median_quality:.3f}")
        lines.append(f"- **Std Dev:** {report.std_quality:.3f}")
        lines.append(f"- **Min:** {report.min_quality:.3f}")
        lines.append(f"- **Max:** {report.max_quality:.3f}")
        lines.append(f"- **Quality-Confidence Correlation:** {report.correlation_quality_confidence:.3f}")
        lines.append(f"- **Quality-Warnings Correlation:** {report.correlation_quality_warnings:.3f}\n")

        # Trends
        if report.trends:
            lines.append("## Quality Trends\n")
            lines.append("| Batch | Quality | Confidence | Warnings | Criticals |")
            lines.append("|-------|---------|------------|----------|-----------|")
            for t in report.trends:
                lines.append(
                    f"| {t.batch_id} | {t.quality:.3f} | {t.confidence:.3f} | "
                    f"{t.warnings} | {t.criticals} |"
                )
            lines.append("")

        return "\n".join(lines)

    def to_json(self, report: QualityReport) -> Dict[str, Any]:
        """Generate JSON-serializable report."""
        return {
            "dataset_id": report.dataset_id,
            "overall_quality": report.overall_quality,
            "overall_confidence": report.overall_confidence,
            "overall_grade": report.overall_grade,
            "scenarios_evaluated": report.scenarios_evaluated,
            "scenarios_exported": report.scenarios_exported,
            "scenarios_rejected": report.scenarios_rejected,
            "scenarios_review": report.scenarios_review,
            "stage_breakdowns": [
                {
                    "stage_name": s.stage_name,
                    "confidence": s.confidence,
                    "checks_attempted": s.checks_attempted,
                    "checks_passed": s.checks_passed,
                    "checks_failed": s.checks_failed,
                    "checks_skipped": s.checks_skipped,
                    "critical_findings": s.critical_findings,
                    "warning_findings": s.warning_findings,
                    "info_findings": s.info_findings,
                    "pass_rate": s.pass_rate,
                }
                for s in report.stage_breakdowns
            ],
            "confusion_matrix": [
                {
                    "stage": c.stage,
                    "precision": c.precision,
                    "recall": c.recall,
                    "f1_score": c.f1_score,
                    "specificity": c.specificity,
                    "true_positives": c.true_positives,
                    "false_positives": c.false_positives,
                    "true_negatives": c.true_negatives,
                    "false_negatives": c.false_negatives,
                }
                for c in report.confusion_matrix
            ],
            "penalty_decomposition": [
                {"source": p.source, "penalty_amount": p.penalty_amount, "reason": p.reason}
                for p in report.penalty_decomposition
            ],
            "outliers": [
                {
                    "scenario_id": o.scenario_id,
                    "rank": o.rank,
                    "quality_score": o.quality_score,
                    "confidence": o.confidence,
                    "primary_issue": o.primary_issue,
                    "failing_stages": o.failing_stages,
                    "recommendation": o.recommendation.value,
                }
                for o in report.outliers
            ],
            "trends": [
                {
                    "batch_id": t.batch_id,
                    "quality": t.quality,
                    "confidence": t.confidence,
                    "warnings": t.warnings,
                    "criticals": t.criticals,
                    "timestamp": t.timestamp,
                }
                for t in report.trends
            ],
            "quality_statistics": {
                "mean": report.mean_quality,
                "median": report.median_quality,
                "std": report.std_quality,
                "min": report.min_quality,
                "max": report.max_quality,
                "correlation_quality_confidence": report.correlation_quality_confidence,
                "correlation_quality_warnings": report.correlation_quality_warnings,
            },
            "generated_at": report.generated_at,
            "generator_version": report.generator_version,
        }

    def save(self, report: QualityReport, prefix: Optional[str] = None) -> Tuple[Path, Path]:
        """Save report as Markdown and JSON."""
        prefix = prefix or report.dataset_id
        md_path = self.output_dir / f"{prefix}_quality_report.md"
        json_path = self.output_dir / f"{prefix}_quality_report.json"

        md_path.write_text(self.to_markdown(report), encoding="utf-8")
        json_path.write_text(json.dumps(self.to_json(report), indent=2), encoding="utf-8")

        return md_path, json_path