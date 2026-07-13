"""SolTwin v9.1 — Baseline Validator
Validate schema and checksums.
FIX 3: Checksum validation excludes checksum field before recomputing.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


class BaselineValidator:
    """Validate baseline files for integrity and schema compliance."""

    REQUIRED_STATISTICS = [
        "mean", "median", "std", "variance", "min", "max",
        "p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "p999",
        "mad", "iqr", "skewness", "kurtosis", "cv",
    ]

    def validate_feature_baseline(self, file_path: Path) -> Tuple[bool, List[str]]:
        """Validate a single feature baseline file."""
        errors = []

        try:
            with open(file_path) as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            return False, [f"Invalid JSON: {e}"]

        # Check required top-level fields
        required_fields = ["feature_name", "baseline_id", "statistics", "checksum"]
        for field in required_fields:
            if field not in data:
                errors.append(f"Missing required field: {field}")

        # Check statistics
        stats = data.get("statistics", {})
        for stat in self.REQUIRED_STATISTICS:
            if stat not in stats:
                errors.append(f"Missing statistic: {stat}")

        # FIX 3: Verify checksum (EXCLUDE checksum field itself)
        stored_checksum = data.get("checksum", "")
        if stored_checksum:
            validation_data = {k: v for k, v in data.items() if k != "checksum"}
            content = json.dumps(validation_data, sort_keys=True)
            computed = f"sha256:{hashlib.sha256(content.encode()).hexdigest()}"
            if computed != stored_checksum:
                errors.append(f"Checksum mismatch: stored={stored_checksum[:20]}..., computed={computed[:20]}...")

        return len(errors) == 0, errors

    def validate_baseline_directory(self, baseline_id: str, base_dir: str) -> Tuple[bool, Dict[str, List[str]]]:
        """Validate all files in a baseline directory."""
        baseline_path = Path(base_dir) / baseline_id

        if not baseline_path.exists():
            return False, {"_global": [f"Directory not found: {baseline_path}"]}

        results = {}
        all_valid = True

        # Files that are NOT feature baselines
        NON_BASELINE_FILES = {
            "metadata.json", "missing_features.json", "correlation_matrix.json",
            "top_correlations.json", "quality.json", "summary.csv"
        }
        
        for json_file in baseline_path.glob("*.json"):
            if json_file.name in NON_BASELINE_FILES:
                continue

            valid, errors = self.validate_feature_baseline(json_file)
            results[json_file.stem] = errors
            if not valid:
                all_valid = False

        return all_valid, results