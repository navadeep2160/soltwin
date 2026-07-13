"""SolTwin v9.1 — Baseline Schema
Frozen data models per Bible Stage 5.
All fixes applied: CV Optional, drift_delta added, version consistency.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime


@dataclass(frozen=True)
class FeatureBaseline:
    # Fields WITHOUT defaults first
    feature_name: str
    baseline_id: str
    reference_dataset: str
    slot_range: Tuple[int, int]
    epoch_range: Tuple[int, int]
    total_samples: int
    mean: float
    median: float
    std: float
    variance: float
    min: float
    max: float
    p01: float
    p05: float
    p10: float
    p25: float
    p50: float
    p75: float
    p90: float
    p95: float
    p99: float
    p999: float
    mad: float
    iqr: float
    skewness: float
    kurtosis: float
    cv: Optional[float]
    outliers_z2: int
    outliers_z3: int
    outliers_z4: int
    distribution_shape: str
    
    # Fields WITH defaults after
    feature_version: str = "features_v1.0"
    lag1_autocorrelation: Optional[float] = None
    autocorrelation_interpretation: Optional[str] = None
    mean_first_quartile: Optional[float] = None
    mean_last_quartile: Optional[float] = None
    drift_ratio: Optional[float] = None
    drift_delta: Optional[float] = None
    rolling_windows: Dict[str, Dict[str, float]] = field(default_factory=dict)
    computed_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    computed_by: str = "agent_baseline_builder_01"
    checksum: str = ""


@dataclass(frozen=True)
class BaselineManifest:
    # Non-default fields first
    baseline_id: str
    reference_dataset: str
    epoch_range: Tuple[int, int]
    slot_range: Tuple[int, int]
    total_features: int
    feature_names: List[str]
    
    # Default fields after
    schema_version: str = "baseline_v1.0"
    pipeline_version: str = "soltwin_v9.1"
    feature_registry_version: str = "features_v1.0"
    dataset_hash: str = ""
    collector_version: str = ""
    git_commit: str = ""
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    created_by: str = "agent_baseline_builder_01"
    checksum: str = ""

    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    created_by: str = "agent_baseline_builder_01"
    checksum: str = ""  # FIX 10: Computed from all files in directory