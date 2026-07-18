"""SolTwin v9.1 — L1 QA
Feature sanity checks: range, null, direction, consistency.
CRITICAL FIX: Validates without false positives on healthy consensus.
"""

import logging
from typing import Dict, List, Optional, Tuple

from src.core.models import L1Record

logger = logging.getLogger(__name__)


class L1QA:
    """Quality assurance for L1 features.
    
    Validates that computed features are within expected ranges
    and internally consistent. Uses baseline-derived thresholds.
    
    CRITICAL FIX: 
    - vote_count > 0 with vote_hash_diversity == 1 is NORMAL (single fork consensus)
    - Empty slot with votes is the bug (should never happen)
    - validator_participation is 0-1 ratio, not 0-100 percentage
    """

    def __init__(self):
        self._baselines: Dict[str, Dict] = {}

    def load_baseline(self, feature_name: str, baseline: Dict) -> None:
        """Load baseline for threshold derivation."""
        self._baselines[feature_name] = baseline
        logger.info("QA loaded baseline for %s", feature_name)

    def _get_threshold(self, feature: str, default: Tuple[float, float]) -> Tuple[float, float]:
        """Get min/max threshold from baseline or use default."""
        if feature in self._baselines:
            stats = self._baselines[feature].get("statistics", {})
            mean = stats.get("mean", 0)
            std = stats.get("std", 1)
            # Use p01 and p99 as bounds
            min_val = stats.get("p01", mean - 3 * std)
            max_val = stats.get("p99", mean + 3 * std)
            return (min_val, max_val)
        return default

    def validate(self, l1: L1Record) -> Tuple[bool, List[str]]:
        """Validate an L1 record. Returns (is_valid, list_of_errors)."""
        errors = []

        # Range checks using baseline-derived thresholds
        vote_min, vote_max = self._get_threshold("vote_count", (0, 2000))
        if not (vote_min <= l1.vote_count <= vote_max):
            errors.append(f"vote_count out of range: {l1.vote_count} (expected {vote_min}-{vote_max})")

        diversity_min, diversity_max = self._get_threshold("vote_hash_diversity", (0, 100))
        if not (diversity_min <= l1.vote_hash_diversity <= diversity_max):
            errors.append(f"vote_hash_diversity out of range: {l1.vote_hash_diversity}")

        if not (0.0 <= l1.empty_slot_rate <= 1.0):
            errors.append(f"empty_slot_rate out of range: {l1.empty_slot_rate}")

        if l1.vote_to_tx_ratio < 0:
            errors.append(f"vote_to_tx_ratio negative: {l1.vote_to_tx_ratio}")

        if l1.consecutive_empty < 0:
            errors.append(f"consecutive_empty negative: {l1.consecutive_empty}")

        # CRITICAL FIX: Removed false-positive check
        # vote_count > 0 and vote_hash_diversity == 1 is NORMAL (single fork consensus)
        # REALITY: This is NORMAL — all votes on single fork = healthy consensus
        
        
        

        # Stake consistency
        total_stake = sum(l1.stake_weighted_votes.values())
        if l1.vote_count > 0 and total_stake == 0:
            errors.append("vote_count > 0 but total_stake = 0 (stake join failed)")

        # CRITICAL FIX: validator_participation is 0-1 ratio, not 0-100 percentage
        if not (0.0 <= l1.validator_participation <= 1.0):
            errors.append(f"validator_participation out of range: {l1.validator_participation:.4f} (expected 0.0-1.0)")

        # Stake concentration sanity
        if not (0.0 <= l1.stake_concentration <= 1.0):
            errors.append(f"stake_concentration out of range: {l1.stake_concentration}")

        is_valid = len(errors) == 0
        if not is_valid:
            logger.warning("L1 validation failed for slot %s: %s", l1.slot, errors)

        return is_valid, errors

    def validate_batch(self, l1_records: List[L1Record]) -> Dict[int, List[str]]:
        """Validate a batch of L1 records."""
        results = {}
        for l1 in l1_records:
            is_valid, errors = self.validate(l1)
            if not is_valid:
                results[l1.slot] = errors
        return results

    def get_summary(self, l1_records: List[L1Record]) -> Dict:
        """Get summary statistics for a batch."""
        if not l1_records:
            return {}

        vote_counts = [l1.vote_count for l1 in l1_records]
        vote_hash_diversities = [l1.vote_hash_diversity for l1 in l1_records]
        empty_rates = [l1.empty_slot_rate for l1 in l1_records]
        participations = [l1.validator_participation for l1 in l1_records]

        return {
            "total_slots": len(l1_records),
            "empty_slots": sum(1 for v in vote_counts if v == 0),
            "avg_vote_count": sum(vote_counts) / len(vote_counts),
            "max_vote_count": max(vote_counts),
            "min_vote_count": min(vote_counts),
            "avg_vote_hash_diversity": sum(vote_hash_diversities) / len(vote_hash_diversities),
            "max_vote_hash_diversity": max(vote_hash_diversities),
            "avg_empty_rate": sum(empty_rates) / len(empty_rates),
            "avg_validator_participation": sum(participations) / len(participations) if participations else 0,
        }