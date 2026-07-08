"""
SolTwin v8.1 — Dataset Provenance
SHA256, timestamps, ranges, counts.
"""

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Tuple

from src.core.models import DatasetProvenance


def sha256_file(path: Path) -> str:
    """Compute SHA256 of file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def create_provenance(
    parquet_path: Path,
    slot_range: Tuple[int, int],
    epoch_range: Tuple[int, int],
    validator_count: int,
    preprocessing_version: str = "v1.0",
) -> DatasetProvenance:
    """Create provenance record."""
    return DatasetProvenance(
        parquet_sha256=sha256_file(parquet_path),
        collection_timestamp=datetime.utcnow(),
        slot_range=slot_range,
        epoch_range=epoch_range,
        validator_count=validator_count,
        preprocessing_version=preprocessing_version,
        schema_version="v8.1",
    )