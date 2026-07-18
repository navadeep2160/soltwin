"""
scenario_report.py — Production-Grade Scenario Report Generator

Generates per-scenario analysis with statistical significance testing,
top impacted features, temporal evolution, incident mapping, and honest labels.

v1.3 Spec Compliance: §10.2, §13 (Honest Boundary), Appendix D (Incidents)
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

P_VALUE_THRESHOLD = 0.05
CI_LEVEL = 0.95
MIN_SAMPLES_FOR_TTEST = 3
TOP_N_FEATURES = 10

# Real-world incident mapping from v1.3 spec Appendix D
INCIDENT_MAPPING: Dict[str, Dict[str, Any]] = {
    "vote_delay": {
        "incidents": [
            {"name": "TVC Activation", "date": "2024-11", "description": "Timely Vote Credits grace period enforcement"},
            {"name": "Geographic Latency", "date": "ongoing", "description": "Remote validator vote lagging due to propagation delay"},
        ],
        "honest_label": "Detects validator behavior anomaly",
        "confidence": "HIGH",
    },
    "leader_failure": {
        "incidents": [
            {"name": "Turbine Bug", "date": "2020-12", "description": "6-hour network outage from block propagation failure"},
            {"name": "Large Block Overwhelm", "date": "2023-02", "description": "150K shred block overwhelmed Turbine pipeline"},
        ],
        "honest_label": "Detects infrastructure degradation",
        "confidence": "HIGH",
    },
    "validator_availability": {
        "incidents": [
            {"name": "Validator Churn", "date": "ongoing", "description": "~5% monthly validator turnover"},
            {"name": "Economic Pressure", "date": "ongoing", "description": "Small validator shutdown during SOL price drops"},
        ],
        "honest_label": "Detects validator behavior anomaly",
        "confidence": "HIGH",
    },
    "fork_persistence": {
        "incidents": [
            {"name": "Duplicate Block Bug", "date": "2022-09", "description": "Primary+backup leader both active"},
            {"name": "Durable Nonce Bug", "date": "2022-06", "description": "Non-deterministic state divergence"},
        ],
        "honest_label": "Detects consensus stress",
        "confidence": "HIGH",
    },
    "participation_loss": {
        "incidents": [
            {"name": "JIT Cache Loop", "date": "2024-02", "description": "Mass validator failure from infinite recompile loop"},
            {"name": "Turbine Bug", "date": "2020-12", "description": "Network-wide halt from propagation failure"},
        ],
        "honest_label": "Detects infrastructure degradation",
        "confidence": "HIGH",
    },
    "transaction_congestion": {
        "incidents": [
            {"name": "Grape Protocol IDO", "date": "2021-09", "description": "300K+ TPS bot traffic during token sale"},
            {"name": "Candy Machine Spam", "date": "2022-04", "description": "6M req/s bot traffic on NFT mints"},
        ],
        "honest_label": "Detects economic pressure",
        "confidence": "HIGH",
    },
}


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeatureStats:
    """Statistical summary for a single feature."""
    feature_name: str
    baseline_mean: float
    baseline_median: float
    baseline_std: float
    baseline_min: float
    baseline_max: float
    baseline_n: int
    mutated_mean: float
    mutated_median: float
    mutated_std: float
    mutated_min: float
    mutated_max: float
    mutated_n: int
    absolute_delta: float = field(init=False)
    relative_delta: float = field(init=False)
    percent_change: float = field(init=False)
    cohens_d: float = field(init=False)
    p_value: Optional[float] = None
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None
    significant: bool = field(init=False)

    def __post_init__(self) -> None:
        abs_d = self.mutated_mean - self.baseline_mean
        rel_d = abs_d / max(abs(self.baseline_mean), 1e-12)
        pct = rel_d * 100.0

        # Cohen's d (effect size)
        pooled_std = math.sqrt(
            ((self.baseline_n - 1) * self.baseline_std ** 2 +
             (self.mutated_n - 1) * self.mutated_std ** 2) /
            max(self.baseline_n + self.mutated_n - 2, 1)
        )
        cohens = abs_d / max(pooled_std, 1e-12)

        sig = self.p_value is not None and self.p_value < P_VALUE_THRESHOLD

        object.__setattr__(self, "absolute_delta", abs_d)
        object.__setattr__(self, "relative_delta", rel_d)
        object.__setattr__(self, "percent_change", pct)
        object.__setattr__(self, "cohens_d", cohens)
        object.__setattr__(self, "significant", sig)


@dataclass(frozen=True)
class TimelinePhase:
    """A single phase in the scenario timeline."""
    phase_name: str
    start_slot: int
    end_slot: int
    severity: float
    description: str
    affected_validators: int
    affected_stake_pct: float


@dataclass(frozen=True)
class ScenarioReport:
    """Complete scenario analysis report."""
    scenario_id: str
    severity: str
    quality_score: float
    confidence: float
    recommendation: Recommendation
    validation_passed: bool
    behavior_match_pct: float
    feature_stats: List[FeatureStats]
    timeline: List[TimelinePhase]
    top_features: List[FeatureStats] = field(init=False)
    incident_info: Dict[str, Any] = field(default_factory=dict)
    limitations: List[str] = field(default_factory=list)
    generated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    generator_version: str = "scenario_report_v1.3.1"

    def __post_init__(self) -> None:
        # Sort by absolute percent change descending
        sorted_features = sorted(
            self.feature_stats,
            key=lambda f: abs(f.percent_change),
            reverse=True
        )
        object.__setattr__(self, "top_features", sorted_features[:TOP_N_FEATURES])


# ---------------------------------------------------------------------------
# Statistical Utilities
# ---------------------------------------------------------------------------

def _compute_stats(values: List[float]) -> Tuple[float, float, float, float, float, int]:
    """Compute mean, median, std, min, max, n."""
    if not values:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0
    n = len(values)
    mean_val = statistics.mean(values)
    median_val = statistics.median(values)
    std_val = statistics.stdev(values) if n > 1 else 0.0
    min_val = min(values)
    max_val = max(values)
    return mean_val, median_val, std_val, min_val, max_val, n


def _welch_ttest(baseline: List[float], mutated: List[float]) -> Tuple[float, float]:
    """Welch's t-test (unequal variances). Returns (t_statistic, p_value)."""
    n1, n2 = len(baseline), len(mutated)
    if n1 < MIN_SAMPLES_FOR_TTEST or n2 < MIN_SAMPLES_FOR_TTEST:
        return 0.0, None

    m1, m2 = statistics.mean(baseline), statistics.mean(mutated)
    # sample variance (unbiased)
    v1 = statistics.variance(baseline) if n1 > 1 else 0.0
    v2 = statistics.variance(mutated) if n2 > 1 else 0.0

    if v1 == 0 and v2 == 0:
        return 0.0, 1.0

    se = math.sqrt(v1 / n1 + v2 / n2)
    t_stat = (m1 - m2) / max(se, 1e-12)

    # Welch-Satterthwaite degrees of freedom
    num = (v1 / n1 + v2 / n2) ** 2
    den = (v1 ** 2) / (n1 ** 2 * max(n1 - 1, 1)) + (v2 ** 2) / (n2 ** 2 * max(n2 - 1, 1))
    df = num / max(den, 1e-12)

    # Two-tailed p-value using scipy if available, else rough approximation
    try:
        from scipy import stats as scipy_stats
        p_value = 2 * (1 - scipy_stats.t.cdf(abs(t_stat), df))
    except ImportError:
        # Fallback: rough normal approximation
        p_value = 2 * (1 - _normal_cdf(abs(t_stat)))

    return t_stat, p_value


def _normal_cdf(x: float) -> float:
    """Approximate standard normal CDF (Abramowitz & Stegun)."""
    b1, b2, b3, b4, b5 = 0.319381530, -0.356563782, 1.781477937, -1.821255978, 1.330274429
    p = 0.2316419
    t = 1.0 / (1.0 + p * x)
    phi = (1.0 / math.sqrt(2.0 * math.pi)) * math.exp(-0.5 * x * x)
    return 1.0 - phi * (b1 * t + b2 * t ** 2 + b3 * t ** 3 + b4 * t ** 4 + b5 * t ** 5)


def _confidence_interval(values: List[float], level: float = CI_LEVEL) -> Tuple[Optional[float], Optional[float]]:
    """Compute confidence interval for the mean."""
    n = len(values)
    if n < 2:
        return None, None
    mean_val = statistics.mean(values)
    std_err = statistics.stdev(values) / math.sqrt(n)
    try:
        from scipy import stats as scipy_stats
        t_val = scipy_stats.t.ppf((1 + level) / 2, n - 1)
    except ImportError:
        t_val = 1.96  # Normal approximation for large n
    margin = t_val * std_err
    return mean_val - margin, mean_val + margin


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------

class ScenarioReportGenerator:
    """Generate publication-grade scenario reports."""

    VERSION = "1.3.1"

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.output_dir = output_dir or Path("reports/scenarios")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        scenario_id: str,
        severity: str,
        baseline_records: List[Dict[str, Any]],
        mutated_records: List[Dict[str, Any]],
        quality_score: float,
        confidence: float,
        recommendation: Recommendation,
        validation_passed: bool,
        behavior_match_pct: float,
        timeline_events: Optional[List[Dict[str, Any]]] = None,
    ) -> ScenarioReport:
        """Generate a complete scenario report."""

        # 1. Feature statistics with significance testing
        feature_stats = self._compute_feature_stats(baseline_records, mutated_records)

        # 2. Timeline phases
        timeline = self._build_timeline(timeline_events or [])

        # 3. Incident mapping
        incident_info = INCIDENT_MAPPING.get(scenario_id, {
            "incidents": [],
            "honest_label": "Unknown scenario",
            "confidence": "LOW",
        })

        # 4. Limitations from v1.3 spec §13.3
        limitations = self._get_limitations(scenario_id)

        report = ScenarioReport(
            scenario_id=scenario_id,
            severity=severity,
            quality_score=quality_score,
            confidence=confidence,
            recommendation=recommendation,
            validation_passed=validation_passed,
            behavior_match_pct=behavior_match_pct,
            feature_stats=feature_stats,
            timeline=timeline,
            incident_info=incident_info,
            limitations=limitations,
        )

        return report

    def _compute_feature_stats(
        self,
        baseline_records: List[Dict[str, Any]],
        mutated_records: List[Dict[str, Any]],
    ) -> List[FeatureStats]:
        """Compute statistical summaries for all numeric features."""
        if not baseline_records or not mutated_records:
            return []

        # Collect all numeric feature names
        feature_names = set()
        for r in baseline_records[:1]:
            for k, v in r.items():
                if isinstance(v, (int, float)) and k not in ("slot", "parent_slot"):
                    feature_names.add(k)

        stats_list: List[FeatureStats] = []
        for name in sorted(feature_names):
            baseline_vals = [r[name] for r in baseline_records if name in r and isinstance(r[name], (int, float))]
            mutated_vals = [r[name] for r in mutated_records if name in r and isinstance(r[name], (int, float))]

            if not baseline_vals or not mutated_vals:
                continue

            b_mean, b_med, b_std, b_min, b_max, b_n = _compute_stats(baseline_vals)
            m_mean, m_med, m_std, m_min, m_max, m_n = _compute_stats(mutated_vals)

            # Statistical significance
            _, p_value = _welch_ttest(baseline_vals, mutated_vals)
            ci_lower, ci_upper = _confidence_interval(mutated_vals)

            stats_list.append(FeatureStats(
                feature_name=name,
                baseline_mean=b_mean,
                baseline_median=b_med,
                baseline_std=b_std,
                baseline_min=b_min,
                baseline_max=b_max,
                baseline_n=b_n,
                mutated_mean=m_mean,
                mutated_median=m_med,
                mutated_std=m_std,
                mutated_min=m_min,
                mutated_max=m_max,
                mutated_n=m_n,
                p_value=p_value,
                ci_lower=ci_lower,
                ci_upper=ci_upper,
            ))

        return stats_list

    def _build_timeline(self, events: List[Dict[str, Any]]) -> List[TimelinePhase]:
        """Build human-readable timeline phases."""
        if not events:
            return []

        phases = []
        for ev in events:
            phases.append(TimelinePhase(
                phase_name=ev.get("phase", "unknown"),
                start_slot=ev.get("start_slot", 0),
                end_slot=ev.get("end_slot", 0),
                severity=ev.get("severity", 0.0),
                description=ev.get("description", ""),
                affected_validators=ev.get("affected_validators", 0),
                affected_stake_pct=ev.get("affected_stake_pct", 0.0),
            ))
        return phases

    def _get_limitations(self, scenario_id: str) -> List[str]:
        """Return scenario-specific limitations from v1.3 spec §13.3."""
        base_limitations = [
            "Does not model packet-level network behavior",
            "Does not simulate validator client internals",
            "All scenarios assume epoch-level stake stability",
            "Geographic distribution is approximated from IP/ASN data",
        ]

        specific: Dict[str, List[str]] = {
            "fork_persistence": [
                "Fork persistence approximates vote splits without modeling leader duplication",
            ],
            "transaction_congestion": [
                "Transaction congestion approximates scheduler pressure without modeling compute units",
            ],
            "vote_delay": [
                "Vote delay does not model Turbine propagation internals",
            ],
            "leader_failure": [
                "Leader failure does not model AWS/datacenter topology",
            ],
        }

        return base_limitations + specific.get(scenario_id, [])

    # ------------------------------------------------------------------
    # Output formats
    # ------------------------------------------------------------------

    def to_markdown(self, report: ScenarioReport) -> str:
        """Generate publication-ready Markdown report."""
        lines: List[str] = []
        lines.append("# Scenario Report: `%s`" % report.scenario_id)
        lines.append("")
        lines.append("**Severity:** %s  " % report.severity)
        lines.append("**Quality Score:** %.3f  " % report.quality_score)
        lines.append("**Confidence:** %.3f  " % report.confidence)
        lines.append("**Recommendation:** %s  " % report.recommendation.value)
        lines.append("**Validation Passed:** %s  " % str(report.validation_passed))
        lines.append("**Behavior Match:** %.1f%%  " % report.behavior_match_pct)
        lines.append("**Generated:** %s  " % report.generated_at)
        lines.append("**Version:** %s" % report.generator_version)
        lines.append("")

        # Executive Summary
        lines.append("## Executive Summary")
        lines.append("")
        top = report.top_features[0] if report.top_features else None
        if top:
            p_str = "%.4f" % top.p_value if top.p_value is not None else "N/A"
            lines.append(
                "Primary effect: **%s** changed by %+.1f%% (p=%s, Cohen's d=%.2f)." % (
                    top.feature_name, top.percent_change, p_str, top.cohens_d
                )
            )
        lines.append("")

        # Top 10 Impacted Features
        lines.append("## Top Impacted Features")
        lines.append("")
        lines.append("| Rank | Feature | Baseline | Mutated | Delta%% | p-value | Cohen's d | Significant |")
        lines.append("|------|---------|----------|---------|--------|---------|-----------|-------------|")
        for i, f in enumerate(report.top_features, 1):
            sig = "yes" if f.significant else "no"
            p_str = "%.4f" % f.p_value if f.p_value is not None else "N/A"
            lines.append(
                "| %d | `%s` | %.2f | %.2f | %+.1f%% | %s | %.2f | %s |" % (
                    i, f.feature_name, f.baseline_mean, f.mutated_mean,
                    f.percent_change, p_str, f.cohens_d, sig
                )
            )
        lines.append("")

        # Statistical Detail
        lines.append("## Statistical Detail")
        lines.append("")
        lines.append("| Feature | Baseline (mean+-std) | Mutated (mean+-std) | 95%% CI | p-value |")
        lines.append("|---------|---------------------|--------------------|--------|---------|")
        for f in report.top_features[:5]:
            ci = "[%.2f, %.2f]" % (f.ci_lower, f.ci_upper) if f.ci_lower else "N/A"
            p_str = "%.4f" % f.p_value if f.p_value is not None else "N/A"
            lines.append(
                "| `%s` | %.2f+-%.2f | %.2f+-%.2f | %s | %s |" % (
                    f.feature_name, f.baseline_mean, f.baseline_std,
                    f.mutated_mean, f.mutated_std, ci, p_str
                )
            )
        lines.append("")

        # Timeline
        if report.timeline:
            lines.append("## Temporal Evolution")
            lines.append("")
            lines.append("| Phase | Slots | Severity | Validators | Stake %% | Description |")
            lines.append("|-------|-------|----------|------------|---------|-------------|")
            for phase in report.timeline:
                lines.append(
                    "| %s | %d-%d | %.0f%% | %d | %.1f%% | %s |" % (
                        phase.phase_name, phase.start_slot, phase.end_slot,
                        phase.severity * 100, phase.affected_validators,
                        phase.affected_stake_pct * 100, phase.description
                    )
                )
            lines.append("")

        # Incident Mapping
        if report.incident_info:
            lines.append("## Real-World Incident Mapping")
            lines.append("")
            lines.append("**Honest Label:** %s  " % report.incident_info.get("honest_label", "N/A"))
            lines.append("**Confidence:** %s" % report.incident_info.get("confidence", "N/A"))
            lines.append("")
            for inc in report.incident_info.get("incidents", []):
                lines.append("- **%s** (%s): %s" % (inc["name"], inc["date"], inc["description"]))
            lines.append("")

        # Limitations
        lines.append("## Limitations")
        lines.append("")
        for lim in report.limitations:
            lines.append("- %s" % lim)
        lines.append("")

        return "\n".join(lines)

    def to_json(self, report: ScenarioReport) -> Dict[str, Any]:
        """Generate JSON-serializable report."""
        return {
            "scenario_id": report.scenario_id,
            "severity": report.severity,
            "quality_score": report.quality_score,
            "confidence": report.confidence,
            "recommendation": report.recommendation.value,
            "validation_passed": report.validation_passed,
            "behavior_match_pct": report.behavior_match_pct,
            "generated_at": report.generated_at,
            "generator_version": report.generator_version,
            "top_features": [
                {
                    "feature_name": f.feature_name,
                    "baseline_mean": f.baseline_mean,
                    "baseline_median": f.baseline_median,
                    "baseline_std": f.baseline_std,
                    "baseline_min": f.baseline_min,
                    "baseline_max": f.baseline_max,
                    "mutated_mean": f.mutated_mean,
                    "mutated_median": f.mutated_median,
                    "mutated_std": f.mutated_std,
                    "mutated_min": f.mutated_min,
                    "mutated_max": f.mutated_max,
                    "absolute_delta": f.absolute_delta,
                    "relative_delta": f.relative_delta,
                    "percent_change": f.percent_change,
                    "cohens_d": f.cohens_d,
                    "p_value": f.p_value,
                    "ci_lower": f.ci_lower,
                    "ci_upper": f.ci_upper,
                    "significant": f.significant,
                }
                for f in report.top_features
            ],
            "timeline": [
                {
                    "phase_name": p.phase_name,
                    "start_slot": p.start_slot,
                    "end_slot": p.end_slot,
                    "severity": p.severity,
                    "description": p.description,
                    "affected_validators": p.affected_validators,
                    "affected_stake_pct": p.affected_stake_pct,
                }
                for p in report.timeline
            ],
            "incident_info": report.incident_info,
            "limitations": report.limitations,
        }

    def save(self, report: ScenarioReport, prefix: Optional[str] = None) -> Tuple[Path, Path]:
        """Save report as Markdown and JSON."""
        prefix = prefix or "%s_%s" % (report.scenario_id, report.severity)
        md_path = self.output_dir / "%s_report.md" % prefix
        json_path = self.output_dir / "%s_report.json" % prefix

        md_path.write_text(self.to_markdown(report), encoding="utf-8")
        json_path.write_text(json.dumps(self.to_json(report), indent=2), encoding="utf-8")

        return md_path, json_path