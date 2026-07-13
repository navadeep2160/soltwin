"""SolTwin v9.1 — Dataset Writer
Writes canonical dataset + manifest to disk.
Immutable: never overwrites existing dataset_id.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional
import pyarrow as pa
import pyarrow.parquet as pq

from .canonical_schema import CanonicalRecord, DatasetManifest

logger = logging.getLogger(__name__)


class DatasetWriter:
    """Write canonical dataset as Parquet + manifest as JSON.

    Principle: Immutable datasets. New version = new directory.
    """

    def __init__(self, output_dir: str = "data/training_datasets"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write(
        self,
        records: List[CanonicalRecord],
        manifest: DatasetManifest,
        splits: Optional[Dict[str, List[CanonicalRecord]]] = None,
    ) -> Dict[str, Path]:
        """Write dataset. Returns paths to all files."""

        dataset_dir = self.output_dir / manifest.dataset_id

        # CRITICAL: Never overwrite
        if dataset_dir.exists() and any(dataset_dir.iterdir()):
            raise FileExistsError(
                f"Dataset {manifest.dataset_id} already exists at {dataset_dir}. "
                f"Use a new dataset_id."
            )

        dataset_dir.mkdir(parents=True, exist_ok=True)

        paths = {}

        # 1. Write full canonical dataset
        canonical_path = dataset_dir / "canonical.parquet"
        self._write_parquet(records, canonical_path)
        paths["canonical"] = canonical_path

        # 2. Write splits if provided
        if splits:
            for split_name, split_records in splits.items():
                if split_records:
                    split_path = dataset_dir / f"{split_name}.parquet"
                    self._write_parquet(split_records, split_path)
                    paths[split_name] = split_path

        # 3. Compute canonical checksum
        canonical_checksum = self._compute_file_checksum(canonical_path)

        # 4. Build manifest with checksum
        manifest_dict = self._manifest_to_dict(manifest, canonical_checksum)

        # 5. Compute manifest checksum
        manifest_content = json.dumps(manifest_dict, sort_keys=True)
        manifest_checksum = f"sha256:{hashlib.sha256(manifest_content.encode()).hexdigest()}"
        manifest_dict["manifest_checksum"] = manifest_checksum

        # 6. Write manifest
        manifest_path = dataset_dir / "manifest.json"
        with open(manifest_path, 'w') as f:
            json.dump(manifest_dict, f, indent=2)
        paths["manifest"] = manifest_path

        logger.info(f"DatasetWriter: wrote {manifest.dataset_id} to {dataset_dir}")
        return paths

    def _write_parquet(self, records: List[CanonicalRecord], path: Path) -> None:
        """Write records as Parquet."""
        if not records:
            logger.warning(f"No records to write to {path}")
            return

        # Convert dataclasses to dicts
        dicts = []
        for r in records:
            d = {}
            for key, value in r.__dict__.items():
                # Handle lists/dicts for Parquet
                if isinstance(value, list):
                    d[key] = json.dumps(value)
                elif isinstance(value, dict):
                    d[key] = json.dumps(value)
                elif isinstance(value, tuple):
                    d[key] = list(value)
                else:
                    d[key] = value
            dicts.append(d)

        # Use pandas for simplicity (pyarrow directly is verbose)
        import pandas as pd
        df = pd.DataFrame(dicts)
        df.to_parquet(path, index=False, compression="zstd")

    def _compute_file_checksum(self, path: Path) -> str:
        """Compute SHA256 of file bytes."""
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return f"sha256:{h.hexdigest()}"

    def _manifest_to_dict(self, manifest: DatasetManifest, canonical_checksum: str) -> Dict:
        """Convert manifest dataclass to dict."""
        return {
            "dataset_id": manifest.dataset_id,
            "schema_version": manifest.schema_version,
            "baseline_id": manifest.baseline_id,
            "baseline_checksum": manifest.baseline_checksum,
            "feature_registry_version": manifest.feature_registry_version,
            "feature_registry_checksum": manifest.feature_registry_checksum,
            "rule_registry_version": manifest.rule_registry_version,
            "rule_registry_checksum": manifest.rule_registry_checksum,
            "graph_schema_version": manifest.graph_schema_version,
            "graph_schema_checksum": manifest.graph_schema_checksum,
            "slot_range": list(manifest.slot_range),
            "epoch_range": list(manifest.epoch_range),
            "split_strategy": manifest.split_strategy,
            "train_slots": list(manifest.train_slots),
            "val_slots": list(manifest.val_slots),
            "test_slots": list(manifest.test_slots),
            "total_samples": manifest.total_samples,
            "stage_distribution": manifest.stage_distribution,
            "anomaly_count": manifest.anomaly_count,
            "healthy_count": manifest.healthy_count,
            "feature_count": manifest.feature_count,
            "feature_names": manifest.feature_names,
            "builder_version": manifest.builder_version,
            "git_commit": manifest.git_commit,
            "python_version": manifest.python_version,
            "numpy_version": manifest.numpy_version,
            "pandas_version": manifest.pandas_version,
            "pyg_version": manifest.pyg_version,
            "canonical_checksum": canonical_checksum,
            "created_at": manifest.created_at,
            "created_by": manifest.created_by,
        }