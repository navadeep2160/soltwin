"""
SolTwin v10 — Alpenglow L1 Feature Degradation

Alpenglow eliminates individual vote transactions.  Six L1 features that depend
on per-vote granularity cannot be computed honestly.  This module provides
GRACEFUL DEGRADATION — safe defaults that preserve downstream pipeline
operation without hallucinating data.

Usage (after L1Engine.compute()):
    from src.l1.alpenglow_degradation import degrade_for_alpenglow
    l1 = engine.compute(l0_record)
    if is_alpenglow_block(block_data):
        l1 = degrade_for_alpenglow(l1, certificate_latency_ms=120.0)

DO NOT call this for TowerBFT blocks — you will lose real signal.
"""

import logging
from dataclasses import replace

from src.core.models import L1Record

logger = logging.getLogger(__name__)


def degrade_for_alpenglow(l1: L1Record, certificate_latency_ms: float = 0.0) -> L1Record:
    """
    Return a new L1Record with degraded fields set to safe defaults.

    The original *l1* is NOT mutated (frozen dataclass fields are respected
    via dataclasses.replace).

    Degraded fields:
        validator_votes          -> empty dict  (no vote hashes)
        stake_weighted_votes     -> empty dict  (no vote hashes)
        vote_hash_diversity      -> 0           (no hashes)
        largest_fork_stake_share -> 0.0         (no fork detection via hash)
        vote_delay_variance      -> 0.0         (no individual vote_slot)
        latency_mean             -> certificate_latency_ms  (single value)
        latency_p95              -> certificate_latency_ms  (no distribution)
        vote_effectiveness_proxy -> l1.validator_participation  (best proxy)

    Preserved fields (Alpenglow provides these):
        vote_count, validator_participation, stake_concentration,
        vote_to_tx_ratio, empty_slot, empty_slot_rate, consecutive_empty,
        missing_validator_count, voting_set_gini, leader_share,
        skip_rate_mean, vote_count_zscore, participation_zscore,
        latency_zscore, blockhash, parent_slot, fork_count (deprecated)
    """

    if certificate_latency_ms < 0:
        certificate_latency_ms = 0.0

    degraded = replace(
        l1,
        validator_votes={},
        stake_weighted_votes={},
        vote_hash_diversity=0,
        largest_fork_stake_share=0.0,
        vote_delay_variance=0.0,
        latency_mean=certificate_latency_ms,
        latency_p95=certificate_latency_ms,
        vote_effectiveness_proxy=l1.validator_participation,
        # Deprecated fields already 0 — no change needed
        network_stake_concentration=0.0,
        nakamoto_33=0,
        nakamoto_66=0,
        stake_gini=0.0,
        leader_diversity=0.0,
        leader_failure_rate=0.0,
    )

    logger.debug(
        "[alpenglow_degradation] slot=%s degraded: latency=%.0f effectiveness_proxy=%.3f",
        l1.slot,
        certificate_latency_ms,
        l1.validator_participation,
    )
    return degraded


def degrade_batch_for_alpenglow(
    l1_records,
    certificate_latency_ms: float = 0.0,
):
    """Convenience: degrade a list of L1Records."""
    return [degrade_for_alpenglow(r, certificate_latency_ms) for r in l1_records]