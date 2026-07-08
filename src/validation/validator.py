"""
SolTwin v8.1 — Data Validator
Quality checks for L0 source data before processing.
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.utils.config_loader import get_config

logger = logging.getLogger(__name__)


class DataValidator:
    """Validates source Parquet files before L0 extraction."""

    def __init__(self):
        self.config = get_config()
        self.errors: List[str] = []
        self.warnings: List[str] = []

    def _read_sample(self, path: Path, nrows: int = 1000) -> pd.DataFrame:
        """Read sample for validation without loading full file."""
        if not path.exists():
            self.errors.append(f"MISSING: {path}")
            raise FileNotFoundError(f"Source file missing: {path}")
        return pd.read_parquet(path).head(nrows)

    def validate_slot_features(self) -> bool:
        """Validate slot_features.parquet schema and ranges."""
        path = self.config.source.slot_features
        try:
            df = self._read_sample(path)
        except FileNotFoundError:
            return False

        required = {"slot", "blockhash", "parent_slot", "block_time", "leader", "tx_count"}
        missing = required - set(df.columns)
        if missing:
            self.errors.append(f"slot_features missing columns: {missing}")
            return False

        # Range checks
        if df["slot"].isnull().any():
            self.errors.append("slot_features: null slots found")
        if (df["tx_count"] < 0).any():
            self.errors.append("slot_features: negative tx_count")
        if df["blockhash"].isnull().any():
            self.warnings.append("slot_features: null blockhash values")

        logger.info(f"slot_features: {len(df)} sample rows validated")
        return len(self.errors) == 0

    def validate_votes_valid(self) -> bool:
        """Validate votes_valid.parquet schema."""
        path = self.config.source.votes_valid
        try:
            df = self._read_sample(path)
        except FileNotFoundError:
            return False

        required = {"slot", "vote_account", "vote_hash"}
        missing = required - set(df.columns)
        if missing:
            self.errors.append(f"votes_valid missing columns: {missing}")
            return False

        null_pct = df.isnull().mean().max() * 100
        if null_pct > 5:
            self.warnings.append(f"votes_valid: {null_pct:.1f}% nulls (threshold 5%)")
        else:
            logger.info(f"votes_valid: {null_pct:.1f}% nulls — PASS")

        return len(self.errors) == 0

    def validate_validator_features(self) -> bool:
        """Validate validator_features.parquet."""
        path = self.config.source.validator_features
        try:
            df = self._read_sample(path)
        except FileNotFoundError:
            return False

        if "vote_account" not in df.columns:
            self.errors.append("validator_features: missing vote_account")
            return False

        if "stake" not in df.columns:
            self.warnings.append("validator_features: missing stake column")

        logger.info(f"validator_features: {len(df)} validators validated")
        return len(self.errors) == 0

    def validate_all(self) -> Tuple[bool, List[str], List[str]]:
        """
        Run all validations.
        Returns: (passed, errors, warnings)
        """
        self.errors = []
        self.warnings = []

        checks = [
            self.validate_slot_features,
            self.validate_votes_valid,
            self.validate_validator_features,
        ]

        for check in checks:
            try:
                check()
            except Exception as e:
                self.errors.append(f"{check.__name__} crashed: {e}")

        passed = len(self.errors) == 0
        if passed:
            logger.info("All validations PASSED")
        else:
            logger.error(f"Validation FAILED: {len(self.errors)} errors, {len(self.warnings)} warnings")

        return passed, self.errors, self.warnings

    def get_summary(self) -> Dict[str, int]:
        """Return validation summary stats."""
        return {
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "passed": len(self.errors) == 0,
        }