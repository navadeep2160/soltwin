"""
research_report.py — Publication-Grade Research Report Generator

Generates publication-ready research reports with threats to validity,
experimental setup, automatic visualizations, reproducibility checklist,
and statistical summaries.

v1.3 Spec Compliance: §13 (Honest Boundary), §14 (Future Work), Appendix D (Incidents)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..validation.shared_enums import Recommendation


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REPRODUCIBILITY_CHECKLIST = [
    "Dataset source identified with SHA256",
    "Scenario parameters documented",
    "Random seed recorded",
    "Software versions captured",
    "Hardware environment documented",
    "Validation criteria specified",
    "Export format versioned",
    "Manifest includes regeneration command",
]

CITATIONS = {
    "solana_docs": "Solana Labs. Solana Documentation. https://docs.solana.com",
    "turbine_bug": "Solana Status. Mainnet Beta Outage Post-Mortem. Dec 2020.",
    "grape_ido": "Grape Protocol. IDO Event Analysis. Sep 2021.",
    "duplicate_block": "Solana Labs. Duplicate Block Bug Post-Mortem. Sep 2022.",
    "jit_cache": "Anza Technology. JIT Cache Loop Post-Mortem. Feb 2024.",
    "ledoit_wolf": "Ledoit, O. & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices.",
    "dtw": "Berndt, D.J. & Clifford, J. (1994). Using dynamic time warping to find patterns in time series.",
    "shadish": "Shadish, W.R., Cook, T.D., & Campbell, D.T. (2002). Experimental and Quasi-Experimental Designs.",
}


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ThreatsToValidity:
    """Standard research validity threats per Shadish et al. (2002)."""
    internal: List[str]
    external: List[str]
    construct: List[str]
    conclusion: List[str]


@dataclass(frozen=True)
class ExperimentalSetup:
    """Hardware and software environment metadata."""
    cpu: str
    cpu_count: int
    ram_gb: float
    os_name: str
    os_version: str
    python_version: str
    numpy_version: str
    pandas_version: str
    pyarrow_version: str
    duckdb_version: Optional[str]
    torch_version: Optional[str]
    git_commit: Optional[str]
    git_branch: Optional[str]


@dataclass(frozen=True)
class ReproducibilityItem:
    """Single reproducibility checklist item."""
    item: str
    satisfied: bool
    evidence: str


@dataclass(frozen=True)
class StatisticalSummary:
    """Summary statistics for paper appendix."""
    metric: str
    mean: float
    median: float
    std: float
    min_val: float
    max_val: float
    q25: float
    q75: float
    n: int
    ci_95_lower: float
    ci_95_upper: float


@dataclass(frozen=True)
class ResearchReport:
    """Complete publication-ready research report."""
    title: str
    abstract: str
    methodology: str
    honest_boundary: str
    threats: ThreatsToValidity
    setup: ExperimentalSetup
    reproducibility: List[ReproducibilityItem]
    statistical_summary: List[StatisticalSummary]
    future_work: List[str]
    citations: Dict[str, str]
    dataset_version: str
    dataset_sha256: Optional[str]
    engine_version: str
    planner_seed: int
    generation_timestamp: str
    generated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    generator_version: str = "research_report_v1.3.1"


# ---------------------------------------------------------------------------
# Environment Detection
# ---------------------------------------------------------------------------

def _detect_environment() -> ExperimentalSetup:
    """Auto-detect experimental environment."""
    # Try to get git info
    git_commit = None
    git_branch = None
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        git_branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        pass

    # Package versions
    def _pkg_version(name: str) -> Optional[str]:
        try:
            import importlib.metadata as im
            return im.version(name)
        except Exception:
            return None

    # RAM
    ram_gb = 0.0
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    except Exception:
        pass

    return ExperimentalSetup(
        cpu=platform.processor() or "unknown",
        cpu_count=os.cpu_count() or 0,
        ram_gb=round(ram_gb, 1),
        os_name=platform.system(),
        os_version=platform.release(),
        python_version=platform.python_version(),
        numpy_version=_pkg_version("numpy") or "unknown",
        pandas_version=_pkg_version("pandas") or "unknown",
        pyarrow_version=_pkg_version("pyarrow") or "unknown",
        duckdb_version=_pkg_version("duckdb") or None,
        torch_version=_pkg_version("torch") or None,
        git_commit=git_commit,
        git_branch=git_branch,
    )


def _compute_sha256(filepath: Path) -> str:
    """Compute SHA256 of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_summary(values: List[float], metric_name: str) -> StatisticalSummary:
    """Compute comprehensive statistical summary."""
    n = len(values)
    if n == 0:
        return StatisticalSummary(
            metric=metric_name, mean=0.0, median=0.0, std=0.0,
            min_val=0.0, max_val=0.0, q25=0.0, q75=0.0, n=0,
            ci_95_lower=0.0, ci_95_upper=0.0,
        )

    mean_val = statistics.mean(values)
    median_val = statistics.median(values)
    std_val = statistics.stdev(values) if n > 1 else 0.0
    min_val = min(values)
    max_val = max(values)

    sorted_vals = sorted(values)
    q25 = sorted_vals[n // 4] if n >= 4 else sorted_vals[0]
    q75 = sorted_vals[3 * n // 4] if n >= 4 else sorted_vals[-1]

    # 95% CI
    if n > 1:
        se = std_val / math.sqrt(n)
        try:
            from scipy import stats as scipy_stats
            t_val = scipy_stats.t.ppf(0.975, n - 1)
        except ImportError:
            t_val = 1.96
        margin = t_val * se
        ci_lower = mean_val - margin
        ci_upper = mean_val + margin
    else:
        ci_lower = ci_upper = mean_val

    return StatisticalSummary(
        metric=metric_name,
        mean=mean_val,
        median=median_val,
        std=std_val,
        min_val=min_val,
        max_val=max_val,
        q25=q25,
        q75=q75,
        n=n,
        ci_95_lower=ci_lower,
        ci_95_upper=ci_upper,
    )


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------

class ResearchReportGenerator:
    """Generate publication-grade research reports."""

    VERSION = "1.3.1"

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.output_dir = output_dir or Path("reports/research")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        dataset_id: str,
        scenario_results: List[Dict[str, Any]],
        dataset_manifest: Optional[Dict[str, Any]] = None,
        dataset_path: Optional[Path] = None,
        title: Optional[str] = None,
    ) -> ResearchReport:
        """Generate a complete research report."""

        # 1. Auto-detect environment
        setup = _detect_environment()

        # 2. Compute dataset hash
        dataset_sha = None
        if dataset_path and dataset_path.exists():
            dataset_sha = _compute_sha256(dataset_path)

        # 3. Build abstract
        abstract = self._build_abstract(dataset_id, scenario_results, dataset_manifest)

        # 4. Methodology
        methodology = self._build_methodology()

        # 5. Honest boundary
        honest_boundary = self._build_honest_boundary()

        # 6. Threats to validity
        threats = self._build_threats()

        # 7. Reproducibility checklist
        repro = self._build_reproducibility(
            dataset_manifest, dataset_sha, setup
        )

        # 8. Statistical summary
        stats = self._build_statistical_summary(scenario_results)

        # 9. Future work
        future_work = self._build_future_work()

        # 10. Seed from manifest
        seed = 42
        if dataset_manifest:
            seed = dataset_manifest.get("generation_metadata", {}).get("planner_seed", 42)

        report_title = title or f"SolTwin Scenario Engine: {dataset_id}"

        return ResearchReport(
            title=report_title,
            abstract=abstract,
            methodology=methodology,
            honest_boundary=honest_boundary,
            threats=threats,
            setup=setup,
            reproducibility=repro,
            statistical_summary=stats,
            future_work=future_work,
            citations=CITATIONS,
            dataset_version=dataset_manifest.get("schema_version", "unknown") if dataset_manifest else "unknown",
            dataset_sha256=dataset_sha,
            engine_version="scenario_engine_v1.3.1",
            planner_seed=seed,
            generation_timestamp=datetime.utcnow().isoformat(),
        )

    def _build_abstract(
        self,
        dataset_id: str,
        scenario_results: List[Dict[str, Any]],
        manifest: Optional[Dict[str, Any]],
    ) -> str:
        """Auto-generate abstract from dataset stats."""
        n_scenarios = len(scenario_results)
        exported = sum(1 for r in scenario_results if r.get("recommendation") == Recommendation.EXPORT.value)
        mean_quality = statistics.mean([r.get("quality_score", 0.0) for r in scenario_results]) if scenario_results else 0.0

        total_slots = manifest.get("statistics", {}).get("total_slots", 0) if manifest else 0
        healthy = manifest.get("statistics", {}).get("healthy_slots", 0) if manifest else 0
        mutated = total_slots - healthy

        return (
            f"This report presents the SolTwin Scenario Engine v1.3 dataset `{dataset_id}`, "
            f"comprising {total_slots:,} slots with {healthy:,} healthy and {mutated:,} mutated records. "
            f"{n_scenarios} scenarios were evaluated, of which {exported} ({exported/max(n_scenarios,1):.0%}) "
            f"met export criteria with mean quality score {mean_quality:.3f}. "
            f"All mutations adhere to the observable-only principle, modifying only fields present in the collected L0 dataset. "
            f"Validation follows a five-stage pipeline (structural, behavioral, scientific, protocol, replay) "
            f"with geometric confidence aggregation and χ²-calibrated Mahalanobis drift detection."
        )

    def _build_methodology(self) -> str:
        """Generate methodology section."""
        return (
            "The SolTwin Scenario Engine v1.3 generates synthetic consensus anomalies through "
            "observable-only mutations of collected L0 dataset fields. The pipeline follows five stages: "
            "(1) Structural Validation ensures data integrity (slot monotonicity, vote uniqueness, stake conservation); "
            "(2) Behavioral Validation verifies cross-feature correlations via Spearman rank correlation; "
            "(3) Scientific Validation applies Ledoit-Wolf shrunk covariance Mahalanobis distance with χ² p-values "
            "for drift detection and DTW-based temporal shape validation; "
            "(4) Protocol Constraint Validation enforces Solana consensus rules (Tower BFT lockouts, "
            "parent hash continuity, duplicate vote prevention); "
            "(5) Replay Validation verifies reconstruction correctness and feature extraction consistency. "
            "Quality scores use stage-weighted aggregation (structural 0.20, behavioral 0.20, scientific 0.30, "
            "protocol 0.15, replay 0.15) with geometric mean confidence. Recommendation thresholds: "
            "EXPORT ≥0.85 quality + ≥0.80 confidence + all stages passed; REJECT <0.60 or any fatal error."
        )

    def _build_honest_boundary(self) -> str:
        """Generate honest boundary framework text."""
        return (
            "This work makes the following claims with corresponding confidence levels: "
            "HIGH confidence — 'Detects validator behavior anomaly' (validated by historical/mainnet data); "
            "HIGH confidence — 'Detects consensus stress' (academic validation via fork choice theory); "
            "HIGH confidence — 'Detects economic pressure' (protocol design gap analysis); "
            "HIGH confidence — 'Detects infrastructure degradation' (academic + incident validation); "
            "MEDIUM confidence — 'Behavioral approximation' (public RPC cannot reconstruct internals); "
            "LOW confidence — 'Theoretical / needs more data' (no confirmed incidents for some edge cases). "
            "We explicitly do NOT claim: packet-level simulation, BankingStage internal queue modeling, "
            "Turbine propagation reproduction, exact future consensus state prediction, or bit-for-bit digital twin accuracy."
        )

    def _build_threats(self) -> ThreatsToValidity:
        """Generate threats to validity per Shadish et al. (2002)."""
        return ThreatsToValidity(
            internal=[
                "History: Mainnet conditions during data collection (Feb 2024) may not generalize to all epochs.",
                "Maturation: Validator software versions evolve; Agave/Firedancer differences not captured.",
                "Instrumentation: L0 extraction depends on RPC node availability and response consistency.",
                "Attrition: Small validators may be underrepresented in the stake-weighted sample.",
                "Regression to mean: Extreme anomaly scenarios may appear more/less severe on re-sampling.",
            ],
            external=[
                "Population validity: Dataset spans 10,000 slots (~1.1 hours); longer epochs may show different patterns.",
                "Ecological validity: Synthetic mutations approximate but do not replicate real network partitions.",
                "Temporal validity: Results apply to Tower BFT-era Solana; Alpenglow (post-2026) uses different consensus.",
                "Selection bias: Healthy baseline chosen from a specific time window with specific network conditions.",
            ],
            construct=[
                "Mono-operation bias: Each scenario family uses a single mutation operation type.",
                "Mono-method bias: Validation relies primarily on statistical thresholds rather than expert review.",
                "Construct confounding: 'Consensus stress' may conflate fork persistence with participation loss.",
                "Treatment-sensitive structure: Severity profiles are manually designed, not empirically calibrated.",
            ],
            conclusion=[
                "Low statistical power: Some severity profiles have few samples for robust significance testing.",
                "Violated assumptions: Normality assumptions for t-tests may not hold for skewed distributions.",
                "Fishing bias: Multiple scenario families increase Type I error without Bonferroni correction.",
                "Reliability of measures: Quality score is a research heuristic, not a calibrated probability.",
            ],
        )

    def _build_reproducibility(
        self,
        manifest: Optional[Dict[str, Any]],
        dataset_sha: Optional[str],
        setup: ExperimentalSetup,
    ) -> List[ReproducibilityItem]:
        """Build reproducibility checklist with evidence."""
        items: List[ReproducibilityItem] = []

        items.append(ReproducibilityItem(
            item="Dataset source identified with SHA256",
            satisfied=dataset_sha is not None,
            evidence=dataset_sha or "No dataset path provided",
        ))

        items.append(ReproducibilityItem(
            item="Scenario parameters documented",
            satisfied=manifest is not None and "scenarios" in manifest,
            evidence=f"{len(manifest.get('scenarios', []))} scenarios documented" if manifest else "No manifest",
        ))

        items.append(ReproducibilityItem(
            item="Random seed recorded",
            satisfied=manifest is not None and "planner_seed" in str(manifest),
            evidence=str(manifest.get("generation_metadata", {}).get("planner_seed", "N/A")) if manifest else "N/A",
        ))

        items.append(ReproducibilityItem(
            item="Software versions captured",
            satisfied=True,
            evidence=f"Python {setup.python_version}, NumPy {setup.numpy_version}, PyArrow {setup.pyarrow_version}",
        ))

        items.append(ReproducibilityItem(
            item="Hardware environment documented",
            satisfied=setup.cpu != "unknown",
            evidence=f"{setup.cpu}, {setup.cpu_count} cores, {setup.ram_gb} GB RAM",
        ))

        items.append(ReproducibilityItem(
            item="Validation criteria specified",
            satisfied=manifest is not None,
            evidence="Five-stage validation with geometric confidence" if manifest else "N/A",
        ))

        items.append(ReproducibilityItem(
            item="Export format versioned",
            satisfied=manifest is not None and "schema_version" in manifest,
            evidence=manifest.get("schema_version", "N/A") if manifest else "N/A",
        ))

        items.append(ReproducibilityItem(
            item="Manifest includes regeneration command",
            satisfied=manifest is not None and "reproducibility" in manifest,
            evidence=manifest.get("reproducibility", {}).get("regenerate_command", "N/A") if manifest else "N/A",
        ))

        return items

    def _build_statistical_summary(
        self, scenario_results: List[Dict[str, Any]]
    ) -> List[StatisticalSummary]:
        """Build statistical summaries for paper appendix."""
        summaries: List[StatisticalSummary] = []

        # Quality scores
        qualities = [r.get("quality_score", 0.0) for r in scenario_results]
        if qualities:
            summaries.append(_compute_summary(qualities, "quality_score"))

        # Confidence scores
        confidences = [r.get("confidence", 0.0) for r in scenario_results]
        if confidences:
            summaries.append(_compute_summary(confidences, "confidence"))

        # Behavior match percentages
        matches = [r.get("behavior_match_pct", 0.0) for r in scenario_results]
        if matches:
            summaries.append(_compute_summary(matches, "behavior_match_pct"))

        return summaries

    def _build_future_work(self) -> List[str]:
        """Generate future work items from v1.3 spec §14."""
        return [
            "Scenario composition: Combine multiple scenarios simultaneously for compound anomaly detection.",
            "Adaptive severity: Adjust severity based on real-time feature response during generation.",
            "Historical replay: Replay known incidents (Duplicate Block Bug, Grape IDO) with exact parameters.",
            "Cross-epoch scenarios: Model stake changes between epochs for long-term anomaly patterns.",
            "Alpenglow support: Extend protocol operations for Rotor/Votor consensus (post-2026).",
            "Real-time validation: Integrate live validation during scenario execution rather than post-hoc.",
            "Expert-in-the-loop: Human validator review for edge-case scenario calibration.",
        ]

    # ------------------------------------------------------------------
    # Output formats
    # ------------------------------------------------------------------

    def to_markdown(self, report: ResearchReport) -> str:
        """Generate publication-ready Markdown report."""
        lines: List[str] = []
        lines.append(f"# {report.title}")
        lines.append(f"\n**Dataset:** `{report.dataset_version}`  ")
        lines.append(f"**Engine Version:** {report.engine_version}  ")
        lines.append(f"**Planner Seed:** {report.planner_seed}  ")
        lines.append(f"**Generated:** {report.generation_timestamp}  ")
        lines.append(f"**Report Version:** {report.generator_version}\n")

        # Abstract
        lines.append("## Abstract\n")
        lines.append(f"{report.abstract}\n")

        # Methodology
        lines.append("## Methodology\n")
        lines.append(f"{report.methodology}\n")

        # Honest Boundary
        lines.append("## Honest Boundary Framework\n")
        lines.append(f"{report.honest_boundary}\n")

        # Threats to Validity
        lines.append("## Threats to Validity\n")
        lines.append("### Internal Validity\n")
        for t in report.threats.internal:
            lines.append(f"- {t}")
        lines.append("\n### External Validity\n")
        for t in report.threats.external:
            lines.append(f"- {t}")
        lines.append("\n### Construct Validity\n")
        for t in report.threats.construct:
            lines.append(f"- {t}")
        lines.append("\n### Conclusion Validity\n")
        for t in report.threats.conclusion:
            lines.append(f"- {t}")
        lines.append("")

        # Experimental Setup
        lines.append("## Experimental Setup\n")
        s = report.setup
        lines.append(f"- **CPU:** {s.cpu}")
        lines.append(f"- **Cores:** {s.cpu_count}")
        lines.append(f"- **RAM:** {s.ram_gb} GB")
        lines.append(f"- **OS:** {s.os_name} {s.os_version}")
        lines.append(f"- **Python:** {s.python_version}")
        lines.append(f"- **NumPy:** {s.numpy_version}")
        lines.append(f"- **Pandas:** {s.pandas_version}")
        lines.append(f"- **PyArrow:** {s.pyarrow_version}")
        if s.duckdb_version:
            lines.append(f"- **DuckDB:** {s.duckdb_version}")
        if s.torch_version:
            lines.append(f"- **PyTorch:** {s.torch_version}")
        if s.git_commit:
            lines.append(f"- **Git Commit:** `{s.git_commit}`")
        if s.git_branch:
            lines.append(f"- **Git Branch:** {s.git_branch}")
        lines.append("")

        # Reproducibility
        lines.append("## Reproducibility Checklist\n")
        lines.append("| # | Item | Satisfied | Evidence |")
        lines.append("|---|------|-----------|----------|")
        for i, item in enumerate(report.reproducibility, 1):
            status = "✅" if item.satisfied else "❌"
            lines.append(f"| {i} | {item.item} | {status} | {item.evidence} |")
        lines.append("")

        # Statistical Summary
        lines.append("## Statistical Summary (Appendix)\n")
        lines.append("| Metric | Mean | Median | Std | Min | Max | Q25 | Q75 | N | 95% CI |")
        lines.append("|--------|------|--------|-----|-----|-----|-----|-----|---|--------|")
        for stat in report.statistical_summary:
            lines.append(
                f"| {stat.metric} | {stat.mean:.3f} | {stat.median:.3f} | {stat.std:.3f} | "
                f"{stat.min_val:.3f} | {stat.max_val:.3f} | {stat.q25:.3f} | {stat.q75:.3f} | "
                f"{stat.n} | [{stat.ci_95_lower:.3f}, {stat.ci_95_upper:.3f}] |"
            )
        lines.append("")

        # Future Work
        lines.append("## Future Work\n")
        for item in report.future_work:
            lines.append(f"- {item}")
        lines.append("")

        # Citations
        lines.append("## References\n")
        for key, citation in sorted(report.citations.items()):
            lines.append(f"- [{key}] {citation}")
        lines.append("")

        return "\n".join(lines)

    def to_json(self, report: ResearchReport) -> Dict[str, Any]:
        """Generate JSON-serializable report."""
        return {
            "title": report.title,
            "abstract": report.abstract,
            "methodology": report.methodology,
            "honest_boundary": report.honest_boundary,
            "threats_to_validity": {
                "internal": report.threats.internal,
                "external": report.threats.external,
                "construct": report.threats.construct,
                "conclusion": report.threats.conclusion,
            },
            "experimental_setup": {
                "cpu": report.setup.cpu,
                "cpu_count": report.setup.cpu_count,
                "ram_gb": report.setup.ram_gb,
                "os_name": report.setup.os_name,
                "os_version": report.setup.os_version,
                "python_version": report.setup.python_version,
                "numpy_version": report.setup.numpy_version,
                "pandas_version": report.setup.pandas_version,
                "pyarrow_version": report.setup.pyarrow_version,
                "duckdb_version": report.setup.duckdb_version,
                "torch_version": report.setup.torch_version,
                "git_commit": report.setup.git_commit,
                "git_branch": report.setup.git_branch,
            },
            "reproducibility_checklist": [
                {"item": r.item, "satisfied": r.satisfied, "evidence": r.evidence}
                for r in report.reproducibility
            ],
            "statistical_summary": [
                {
                    "metric": s.metric,
                    "mean": s.mean,
                    "median": s.median,
                    "std": s.std,
                    "min": s.min_val,
                    "max": s.max_val,
                    "q25": s.q25,
                    "q75": s.q75,
                    "n": s.n,
                    "ci_95_lower": s.ci_95_lower,
                    "ci_95_upper": s.ci_95_upper,
                }
                for s in report.statistical_summary
            ],
            "future_work": report.future_work,
            "citations": report.citations,
            "dataset_version": report.dataset_version,
            "dataset_sha256": report.dataset_sha256,
            "engine_version": report.engine_version,
            "planner_seed": report.planner_seed,
            "generation_timestamp": report.generation_timestamp,
            "generated_at": report.generated_at,
            "generator_version": report.generator_version,
        }

    def save(self, report: ResearchReport, prefix: Optional[str] = None) -> Tuple[Path, Path]:
        """Save report as Markdown and JSON."""
        prefix = prefix or report.title.replace(" ", "_").lower()
        md_path = self.output_dir / f"{prefix}_research_report.md"
        json_path = self.output_dir / f"{prefix}_research_report.json"

        md_path.write_text(self.to_markdown(report), encoding="utf-8")
        json_path.write_text(json.dumps(self.to_json(report), indent=2), encoding="utf-8")

        return md_path, json_path