import pandas as pd  # v1.3.3 FIX for NaN handling
"""SolTwin v9.1 — L1 Engine
Consensus metrics per slot.

BUG FIX: validator_participation now uses correct total validator count.
"""

import logging
import math
from collections import deque
from typing import Dict, List, Optional, Tuple

from src.core.models import L0Record, L1Record
from src.l0.stake_snapshot import StakeSnapshot

logger = logging.getLogger(__name__)


class L1Engine:
    """Computes L1 consensus metrics from L0 records."""
    SLOT_TIME_MS = 400
    def __init__(self, stake_snapshot: Optional[StakeSnapshot] = None, total_validators: int = 0):
        self._stake_snapshot = stake_snapshot
        self._total_validators = total_validators
        self._total_network_stake = 0  # Total stake across ALL validators (not just voters)  # Can be passed directly
        self._total_stake = 0
        self._network_stake_concentration = None  # Cached, computed on first compute() call
        self._empty_window: deque = deque(maxlen=64)
        self._consecutive_empty_count = 0
        self._leader_window: deque = deque(maxlen=100)
        

    def set_total_validators(self, count: int, total_stake: int = 0) -> None:
        """Set total validator count from external source (e.g., extractor).
        
        CRITICAL: Must be called before compute() if no StakeSnapshot is provided.
        """
        self._total_validators = count
        self._total_network_stake = total_stake
        logger.info("L1Engine: total_validators set to %s", count)

    def _ensure_stake_data(self) -> None:
        """Load stake data if available."""
        if self._stake_snapshot and self._total_validators == 0:
            self._total_validators = self._stake_snapshot.get_validator_count()
            self._total_stake = self._stake_snapshot.get_total_stake()
            logger.info("L1Engine loaded from StakeSnapshot: %s validators, stake=%s",
                       self._total_validators, self._total_stake)

    def compute(self, l0: L0Record) -> L1Record:
        """Compute L1 metrics from a single L0 record."""
        self._ensure_stake_data()

        vote_count = len(l0.vote_txs)

        # Build validator_votes: validator -> {hash: stake}
        validator_votes: Dict[str, Dict[str, int]] = {}
        stake_weighted: Dict[str, int] = {}
        delays: List[int] = []
        unique_voters = set()

        for tx in l0.vote_txs:
            v_id = tx.voter_identity
            hash_val = tx.vote_hash
            stake = tx.stake

            unique_voters.add(v_id)

            if v_id not in validator_votes:
                validator_votes[v_id] = {}
            validator_votes[v_id][hash_val] = stake

            if hash_val not in stake_weighted:
                stake_weighted[hash_val] = 0
            stake_weighted[hash_val] += stake

            base_delay = 0
            if tx.vote_slots:
                base_delay = max(0, l0.slot - max(tx.vote_slots))
            
            injected_delay = getattr(tx, "injected_delay_slots", 0) or 0
            delay = base_delay + injected_delay
            delays.append(delay)

        # === AFTER for LOOP ===
        
        # DEDUPED stake_weighted: each validator's stake counted once per hash
        # validator_votes already deduplicates: {validator: {hash: stake}}
        stake_weighted_deduped: Dict[str, int] = {}
        for v_id, hashes in validator_votes.items():
            for hash_val, stake in hashes.items():
                if hash_val not in stake_weighted_deduped:
                    stake_weighted_deduped[hash_val] = 0
                stake_weighted_deduped[hash_val] += stake
        
        # RENAMED: was fork_count. This counts unique vote hashes per execution slot.
        # It is NOT true fork_count (which requires knowing the voted slot, not execution slot).
        vote_hash_diversity = len(stake_weighted_deduped)
        
        # NEW: Protocol-meaningful ratio. What fraction of voting stake is on the largest hash?
        # 1.0 = perfect agreement. <0.667 = no supermajority = consensus risk (Solana protocol).
        total_voting_stake = sum(stake_weighted_deduped.values())
        largest_fork_stake_share = (
            max(stake_weighted_deduped.values()) / total_voting_stake 
            if total_voting_stake > 0 else 0.0
        )
        
        # NEW: Static network-level stake concentration (vs dynamic voting_stake_concentration).
        # Largest single validator stake / total NETWORK stake (epoch-level, static).
        # Computed from stake_snapshot once, cached to avoid per-slot recomputation.
        # Recompute per slot — stake can redistribute
        if self._stake_snapshot and hasattr(self._stake_snapshot, '_validators'):
            validator_stakes = list(self._stake_snapshot._validators.values())
            network_stake_concentration = (
                max(validator_stakes) / sum(validator_stakes)
                if validator_stakes else 0.0
            )
        else:
            network_stake_concentration = 0.0

        # Empty slot tracking — THREE-STATE (protocol-faithful)
        # v1.3.4 FIX: Missing blockhash alone is not enough to mark slot as empty.
        # A slot with votes is NOT empty, even if blockhash metadata is missing.
        blockhash_missing = (
            l0.blockhash is None 
            or l0.blockhash == "" 
            or pd.isna(l0.blockhash)
        )
        
        # A slot is empty only if it has no blockhash AND no votes
        is_empty = blockhash_missing and vote_count == 0
        
        self._empty_window.append(1 if is_empty else 0)
        consecutive_empty = self._compute_consecutive_empty(is_empty)
        
        # Compute empty_slot_rate AFTER the if/else so it's always defined
        empty_slot_rate = sum(self._empty_window) / len(self._empty_window) if self._empty_window else 0.0
        
        # Vote to tx ratio
        vote_to_tx_ratio = vote_count / max(l0.tx_count, 1)

        # Leader tracking
        if l0.leader:
            self._leader_window.append(l0.leader)

        # NEW features
        vote_delay_variance = self._compute_variance(delays) if delays else 0.0

        # CRITICAL FIX: validator_participation is a RATIO (0-1), not a COUNT
        # Compute as: unique voting validators / total known validators
        # If total_validators is not set, warn and default to 1 to avoid division by zero
        if self._total_validators == 0:
            logger.warning(
                "L1Engine: total_validators not set. "
                "Call set_total_validators() before compute(). "
                "Defaulting participation to 0."
            )
            validator_participation = 0.0
        else:
            validator_participation = len(unique_voters) / self._total_validators

        stake_concentration = self._compute_stake_concentration(validator_votes)
        leader_diversity = len(set(self._leader_window)) / max(len(self._leader_window), 1)
        unknown_leaders = sum(1 for l in self._leader_window if l == "unknown")
        leader_failure_rate = unknown_leaders / max(len(self._leader_window), 1)

        # Nakamoto coefficients from stake_snapshot
        nakamoto_33 = 0
        nakamoto_66 = 0
        stake_gini = 0.0
        if self._stake_snapshot:
            nakamoto_33 = self._stake_snapshot.get_nakamoto_coefficient(0.33)
            nakamoto_66 = self._stake_snapshot.get_nakamoto_coefficient(0.66)
            stake_gini = self._stake_snapshot.get_stake_gini()

        return L1Record(
            slot=l0.slot,
            vote_count=vote_count,
            validator_votes=validator_votes,
            stake_weighted_votes=stake_weighted,  # Kept for backward compat (has dup inflation)
            fork_count=vote_hash_diversity,   # Kept for backward compat; semantic rename noted
            vote_hash_diversity=vote_hash_diversity,
            largest_fork_stake_share=largest_fork_stake_share,
            network_stake_concentration=network_stake_concentration,
            empty_slot=1 if is_empty else 0,
            empty_slot_rate=empty_slot_rate,
            vote_to_tx_ratio=vote_to_tx_ratio,
            consecutive_empty=consecutive_empty,
            blockhash=l0.blockhash,
            parent_slot=l0.parent_slot,
            vote_delay_variance=vote_delay_variance,
            validator_participation=validator_participation,
            stake_concentration=stake_concentration,
            leader_diversity=leader_diversity,
            leader_failure_rate=leader_failure_rate,
            nakamoto_33=nakamoto_33,
            nakamoto_66=nakamoto_66,
            stake_gini=stake_gini,
        )

    def compute_batch(self, l0_records: List[L0Record]) -> List[L1Record]:
        """Compute L1 metrics for a batch of L0 records."""
        return [self.compute(l0) for l0 in l0_records]

    
    def _compute_consecutive_empty(self, is_empty: bool) -> int:
        if is_empty:
            self._consecutive_empty_count += 1
        else:
            self._consecutive_empty_count = 0
        return self._consecutive_empty_count

    @staticmethod
    def _compute_variance(values: List[int]) -> float:
        if not values or len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        return sum((x - mean) ** 2 for x in values) / len(values)

    @staticmethod
    def _compute_stake_concentration(validator_votes: Dict[str, Dict[str, int]]) -> float:
        stakes = [sum(hashes.values()) for hashes in validator_votes.values()]
        if not stakes:
            return 0.0
        total = sum(stakes)
        if total == 0:
            return 0.0
        return max(stakes) / total

    def reset(self) -> None:
        self._empty_window.clear()
        self._leader_window.clear()
        self._consecutive_empty_count = 0
        logger.info("L1Engine reset complete")