"""SolTwin v9.1 — Baseline Loader
Load baselines for runtime use by Rule Engine and Dataset Builder.
FIX 2: Added from typing import Any.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any  # FIX 2: Any imported

logger = logging.getLogger(__name__)


class BaselineLoader:
    """Load baseline files from disk."""

    def __init__(self, baseline_dir: str):
        self.baseline_dir = Path(baseline_dir)

    def load_feature_baseline(self, baseline_id: str, feature_name: str) -> Optional[Dict[str, Any]]:
        """Load a single feature baseline."""
        file_path = self.baseline_dir / baseline_id / f"{feature_name}.json"

        if not file_path.exists():
            logger.warning(f"BaselineLoader: {file_path} not found")
            return None

        with open(file_path) as f:
            return json.load(f)

    def load_all_baselines(self, baseline_id: str) -> Dict[str, Dict[str, Any]]:
        """Load all feature baselines for a given baseline_id."""
        baseline_path = self.baseline_dir / baseline_id

        if not baseline_path.exists():
            return {}

        # Known non-feature files to skip (fast path)
        SKIP_FILES = {
            "metadata.json",
            "quality.json",
            "missing_features.json",
            "correlation_matrix.json",
            "top_correlations.json",
        }

        # Required keys for a valid feature baseline
        REQUIRED_KEYS = {
            "feature_name",
            "statistics",
            "baseline_id",
        }

        baselines = {}
        for json_file in baseline_path.glob("*.json"):
            if json_file.name in SKIP_FILES:
                continue

            with open(json_file) as f:
                data = json.load(f)

            # Defensive: skip files that don't look like feature baselines
            if not REQUIRED_KEYS.issubset(data):
                logger.warning(
                    f"BaselineLoader: skipping {json_file.name} (not a valid feature baseline)"
                )
                continue

            baselines[data["feature_name"]] = data

        return baselines

    def load_manifest(self, baseline_id: str) -> Optional[Dict[str, Any]]:
        """Load metadata manifest."""
        manifest_path = self.baseline_dir / baseline_id / "metadata.json"

        if not manifest_path.exists():
            return None

        with open(manifest_path) as f:
            return json.load(f)

    def list_baseline_ids(self) -> List[str]:
        """List all baseline IDs in the output directory."""
        if not self.baseline_dir.exists():
            return []

        return [d.name for d in self.baseline_dir.iterdir() if d.is_dir()]