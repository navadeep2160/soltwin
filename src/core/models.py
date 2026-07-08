"""
SolTwin v8.1 — Core Data Models
Canonical dataclasses for the entire pipeline.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class L0Record:
    """Raw blockchain observation per slot."""
    slot: int
    blockhash: str
    parent_slot: int
    block_time: int
    leader: str
    tx_count: int
    vote_txs: Tuple[Dict[str, Any], ...]


@dataclass(frozen=True)
class VoteTx:
    """Decoded vote transaction."""
    voter: str
    vote_hash: str
    vote_slots: Tuple[int, ...]
    stake: int

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "VoteTx":
        return cls(
            voter=d["voter"],
            vote_hash=d["vote_hash"],
            vote_slots=tuple(d["vote_slots"]),
            stake=d["stake"],
        )


@dataclass(frozen=True)
class L1Record:
    """Consensus metrics per slot."""
    slot: int
    vote_count: int
    stake_weighted_votes: Dict[str, int]
    fork_count: int
    empty_slot: int
    empty_slot_rate: float
    vote_to_tx_ratio: float
    confirmation_latency: int
    consecutive_empty: int


@dataclass(frozen=True)
class L2Record:
    """Graph metrics per slot."""
    slot: int
    vote_concentration: float
    vote_entropy: float
    fork_lifetime: int
    fork_depth: int
    dominant_fork_ratio: float
    validator_influence: Dict[str, float]
    geographic_concentration: float
    version_clustering: float


@dataclass(frozen=True)
class ConfidenceLevel:
    """Confidence tier with threshold."""
    level: str
    threshold: float


@dataclass(frozen=True)
class Uncertainty:
    """Uncertainty quantification."""
    entropy: float
    confidence_interval: Tuple[float, float]
    model_disagreement: float
    calibration_status: str


@dataclass(frozen=True)
class Evidence:
    """Immutable contract. Downstream consumes ONLY this."""
    attack_type: str
    severity: float
    confidence: ConfidenceLevel
    evidence_count: int
    features: Tuple[str, ...]
    triggered_rules: Tuple[str, ...]
    supporting_models: Tuple[str, ...]
    slot: int
    timestamp: datetime
    validator: Optional[str] = None
    uncertainty: Uncertainty = field(
        default_factory=lambda: Uncertainty(
            entropy=0.0,
            confidence_interval=(0.0, 1.0),
            model_disagreement=0.0,
            calibration_status="INSUFFICIENT_DATA",
        )
    )


@dataclass(frozen=True)
class Prediction:
    """Temporal prediction output."""
    slot: int
    risk_trajectory: Tuple[float, ...]
    confidence_intervals: Tuple[Tuple[float, float], ...]
    forecast_horizon: int
    timestamp: datetime


@dataclass(frozen=True)
class AlertOutput:
    """Final alert with uncertainty."""
    risk_score: float
    confidence_level: str
    evidence_count: int
    supporting_models: Tuple[str, ...]
    uncertainty: Uncertainty
    prediction_trajectory: Optional[Tuple[float, ...]] = None
    recommendation: str = ""


@dataclass
class DatasetProvenance:
    """Dataset integrity tracking."""
    parquet_sha256: str
    collection_timestamp: datetime
    slot_range: Tuple[int, int]
    epoch_range: Tuple[int, int]
    validator_count: int
    preprocessing_version: str
    schema_version: str = "v8.1"

    def verify(self, parquet_path: Path) -> bool:
        import hashlib

        h = hashlib.sha256()
        with open(parquet_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest() == self.parquet_sha256


@dataclass
class ExperimentManifest:
    """Every experiment tracked."""
    git_commit: str
    config_hash: str
    dataset_version: str
    dataset_provenance: DatasetProvenance
    random_seed: int
    model_version: str
    attack_parameters: Dict[str, Any]
    timestamp: datetime
    environment: Dict[str, str]

    def save(self, path: Path) -> None:
        import json

        data = {
            "git_commit": self.git_commit,
            "config_hash": self.config_hash,
            "dataset_version": self.dataset_version,
            "dataset_provenance": {
                "parquet_sha256": self.dataset_provenance.parquet_sha256,
                "collection_timestamp": self.dataset_provenance.collection_timestamp.isoformat(),
                "slot_range": list(self.dataset_provenance.slot_range),
                "epoch_range": list(self.dataset_provenance.epoch_range),
                "validator_count": self.dataset_provenance.validator_count,
                "preprocessing_version": self.dataset_provenance.preprocessing_version,
                "schema_version": self.dataset_provenance.schema_version,
            },
            "random_seed": self.random_seed,
            "model_version": self.model_version,
            "attack_parameters": self.attack_parameters,
            "timestamp": self.timestamp.isoformat(),
            "environment": self.environment,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)