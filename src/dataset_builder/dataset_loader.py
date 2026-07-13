"""SolTwin v9.1 — Dataset Loader
Load canonical datasets from disk. Read-only. Immutable.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd

from .canonical_schema import CanonicalRecord, DatasetManifest

logger = logging.getLogger(__name__)


class DatasetLoader:
    """Load canonical datasets and manifests.

    Validates checksums on load.
    """

    def __init__(self, datasets_dir: str = "data/training_datasets"):
        self.datasets_dir = Path(datasets_dir)

    def load_manifest(self, dataset_id: str) -> Optional[Dict]:
        """Load manifest.json for a dataset."""
        manifest_path = self.datasets_dir / dataset_id / "manifest.json"

        if not manifest_path.exists():
            logger.warning(f"DatasetLoader: manifest not found: {manifest_path}")
            return None

        with open(manifest_path) as f:
            manifest = json.load(f)

        # Validate manifest checksum
        stored_checksum = manifest.get("manifest_checksum", "")
        if stored_checksum:
            # Recompute (exclude checksum field)
            validation_dict = {k: v for k, v in manifest.items() if k != "manifest_checksum"}
            content = json.dumps(validation_dict, sort_keys=True)
            computed = f"sha256:{hashlib.sha256(content.encode()).hexdigest()}"

            if computed != stored_checksum:
                logger.error(f"DatasetLoader: manifest checksum mismatch for {dataset_id}")
                return None

        return manifest

    def load_canonical(self, dataset_id: str) -> Optional[pd.DataFrame]:
        """Load canonical.parquet as DataFrame."""
        canonical_path = self.datasets_dir / dataset_id / "canonical.parquet"

        if not canonical_path.exists():
            logger.warning(f"DatasetLoader: canonical not found: {canonical_path}")
            return None

        df = pd.read_parquet(canonical_path)

        # Validate canonical checksum
        manifest = self.load_manifest(dataset_id)
        if manifest:
            stored_canonical_checksum = manifest.get("canonical_checksum", "")
            if stored_canonical_checksum:
                actual_checksum = self._compute_file_checksum(canonical_path)
                if actual_checksum != stored_canonical_checksum:
                    logger.error(f"DatasetLoader: canonical checksum mismatch for {dataset_id}")
                    return None

        logger.info(f"DatasetLoader: loaded {len(df)} records from {dataset_id}")
        return df

    def load_split(self, dataset_id: str, split: str) -> Optional[pd.DataFrame]:
        """Load train/val/test split."""
        split_path = self.datasets_dir / dataset_id / f"{split}.parquet"

        if not split_path.exists():
            logger.warning(f"DatasetLoader: split not found: {split_path}")
            return None

        return pd.read_parquet(split_path)

    def list_datasets(self) -> List[str]:
        """List all dataset IDs."""
        if not self.datasets_dir.exists():
            return []

        return [d.name for d in self.datasets_dir.iterdir() if d.is_dir()]

    def _compute_file_checksum(self, path: Path) -> str:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return f"sha256:{h.hexdigest()}"