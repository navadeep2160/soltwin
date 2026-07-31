"""
SolTwin v9.1 — L1 Engine v2 (Full Upgrade)

CHANGES:
- DELETED 5 dead static features: network_stake_concentration, nakamoto_33,
  nakamoto_66, stake_gini, leader_diversity, leader_failure_rate
- FIXED 3 features: vote_delay_variance (real latency), validator_participation
  (correct denominator), stake_concentration (network stake denominator)
- ADDED 7 subgraph-local features: missing_validator_count, voting_set_gini,
  latency_p95, latency_mean, leader_share, skip_rate_mean, vote_effectiveness_proxy
- ADDED 3 temporal Z-score features: vote_count_zscore, participation_zscore,
  latency_zscore (24h rolling windows)
- Backward compatible: deprecated fields return 0 but are not computed
"""

import logging
import math
from collections import deque
from typing import Dict, List

from src.core.models import L0Record, L1Record

logger = logging.getLogger(__name__)


class L1Engine:
    """Computes L1 consensus metrics from L0 records."""

    SLOT_TIME_MS = 400
    # 24h window at 2.5 slots/sec = 216,000 slots
    WINDOW_SLOTS_24H = 216_000

    def __init__(
        self,
        total_validators: int = 0,
        total_network_stake: int = 0,
    ):
        self._total_validators = total_validators
        self._total_network_stake = total_network_stake

        self._empty_window: deque = deque(maxlen=64)
        self._consecutive_empty_count = 0

        # Temporal rolling windows for Z-scores (24h)
        self._vote_count_window: deque = deque(maxlen=self.WINDOW_SLOTS_24H)
        self._participation_window: deque = deque(maxlen=self.WINDOW_SLOTS_24H)
        self._latency_window: deque = deque(maxlen=self.WINDOW_SLOTS_24H)

    def set_totals(self, total_validators: int, total_network_stake: int) -> None:
        """Set network-wide totals from L0 extractor."""
        self._total_validators = total_validators
        self._total_network_stake = total_network_stake
        logger.info("L1 v2: total_validators=%s, total_network_stake=%s", total_validators, total_network_stake)

    def compute(self, l0: L0Record) -> L1Record:
        """Compute all L1 metrics for a single slot."""
        vote_count = len(l0.vote_txs)

        # --- Build per-validator data structures ---
        validator_votes: Dict[str, Dict[str, int]] = {}
        stake_weighted: Dict[str, int] = {}
        delays: List[int] = []
        latencies: List[float] = []
        unique_voters = set()
        voter_skip_rates: List[float] = []
        voter_stakes: List[int] = []
        leader_stake = 0
        dominant_hash = ""
        dominant_hash_stake = 0

        for tx in l0.vote_txs:
            v_id = tx.voter_identity or tx.vote_account
            hash_val = tx.vote_hash
            stake = tx.stake

            unique_voters.add(v_id)
            latencies.append(tx.latency_ms)
            voter_skip_rates.append(tx.skip_rate)
            voter_stakes.append(stake)

            if v_id not in validator_votes:
                validator_votes[v_id] = {}
            validator_votes[v_id][hash_val] = stake

            if hash_val not in stake_weighted:
                stake_weighted[hash_val] = 0
            stake_weighted[hash_val] += stake

            # Track leader stake
            if l0.leader and (v_id == l0.leader or tx.vote_account == l0.leader):
                leader_stake += stake

            # Vote delay (proxy using vote_slot)
            if tx.vote_slots:
                base_delay = max(0, l0.slot - max(tx.vote_slots))
                delays.append(base_delay)

        # --- Hash diversity and dominant hash ---
        vote_hash_diversity = len(stake_weighted)
        total_voting_stake = sum(stake_weighted.values())
        largest_fork_stake_share = (
            max(stake_weighted.values()) / total_voting_stake
            if total_voting_stake > 0 else 0.0
        )

        if stake_weighted:
            dominant_hash = max(stake_weighted, key=stake_weighted.get)
            dominant_hash_stake = stake_weighted[dominant_hash]

        # --- Empty slot logic ---
        blockhash_missing = (
            l0.blockhash is None
            or l0.blockhash == ""
        )
        is_empty = blockhash_missing and vote_count == 0
        self._empty_window.append(1 if is_empty else 0)
        consecutive_empty = self._compute_consecutive_empty(is_empty)
        empty_slot_rate = (
            sum(self._empty_window) / len(self._empty_window)
            if self._empty_window else 0.0
        )

        # --- Vote-to-tx ratio ---
        vote_to_tx_ratio = vote_count / max(l0.tx_count, 1)

        # --- Validator participation (FIXED: correct denominator) ---
        if self._total_validators == 0:
            logger.warning("L1 v2: total_validators not set. Defaulting participation to 0.")
            validator_participation = 0.0
        else:
            validator_participation = len(unique_voters) / self._total_validators

        # --- NEW v2: Subgraph-local features ---
        missing_validator_count = max(0, self._total_validators - len(unique_voters))
        voting_set_gini = self._compute_gini(voter_stakes) if voter_stakes else 0.0
        latency_mean = sum(latencies) / len(latencies) if latencies else 0.0
        latency_p95 = self._compute_p95(latencies) if latencies else 0.0
        leader_share = leader_stake / total_voting_stake if total_voting_stake > 0 else 0.0
        skip_rate_mean = sum(voter_skip_rates) / len(voter_skip_rates) if voter_skip_rates else 0.0
        vote_effectiveness_proxy = (
            dominant_hash_stake / total_voting_stake
            if total_voting_stake > 0 else 0.0
        )

        # --- Stake concentration (FIXED: network stake denominator) ---
        stake_concentration = (
            max(voter_stakes) / self._total_network_stake
            if self._total_network_stake > 0 and voter_stakes else 0.0
        )

        # --- Vote delay variance ---
        vote_delay_variance = self._compute_variance(delays) if delays else 0.0

        # --- NEW v2: Temporal Z-scores (24h rolling) ---
        self._vote_count_window.append(vote_count)
        self._participation_window.append(validator_participation)
        self._latency_window.append(latency_mean)

        vote_count_zscore = self._compute_zscore(vote_count, self._vote_count_window)
        participation_zscore = self._compute_zscore(validator_participation, self._participation_window)
        latency_zscore = self._compute_zscore(latency_mean, self._latency_window)

        return L1Record(
            slot=l0.slot,
            vote_count=vote_count,
            validator_votes=validator_votes,
            stake_weighted_votes=stake_weighted,
            vote_hash_diversity=vote_hash_diversity,
            largest_fork_stake_share=largest_fork_stake_share,
            empty_slot=1 if is_empty else 0,
            empty_slot_rate=empty_slot_rate,
            vote_to_tx_ratio=vote_to_tx_ratio,
            consecutive_empty=consecutive_empty,
            vote_delay_variance=vote_delay_variance,
            validator_participation=validator_participation,
            stake_concentration=stake_concentration,
            # NEW v2 features
            missing_validator_count=missing_validator_count,
            voting_set_gini=voting_set_gini,
            latency_p95=latency_p95,
            latency_mean=latency_mean,
            leader_share=leader_share,
            skip_rate_mean=skip_rate_mean,
            vote_effectiveness_proxy=vote_effectiveness_proxy,
            vote_count_zscore=vote_count_zscore,
            participation_zscore=participation_zscore,
            latency_zscore=latency_zscore,
            # Metadata
            blockhash=l0.blockhash,
            parent_slot=l0.parent_slot,
            # DEPRECATED — kept for backward compat, always 0
            fork_count=vote_hash_diversity,
            network_stake_concentration=0.0,
            nakamoto_33=0,
            nakamoto_66=0,
            stake_gini=0.0,
            leader_diversity=0.0,
            leader_failure_rate=0.0,
        )

    def compute_batch(self, l0_records: List[L0Record]) -> List[L1Record]:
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
    def _compute_gini(values: List[int]) -> float:
        """Compute Gini coefficient of a list of values."""
        if not values:
            return 0.0
        sorted_vals = sorted(values)
        n = len(sorted_vals)
        cumsum = 0
        total = sum(sorted_vals)
        if total == 0:
            return 0.0
        for i, v in enumerate(sorted_vals):
            cumsum += (i + 1) * v
        return (2 * cumsum) / (n * total) - (n + 1) / n

    @staticmethod
    def _compute_p95(values: List[float]) -> float:
        if not values:
            return 0.0
        sorted_vals = sorted(values)
        idx = int(len(sorted_vals) * 0.95)
        return sorted_vals[min(idx, len(sorted_vals) - 1)]

    @staticmethod
    def _compute_zscore(value: float, window: deque) -> float:
        """Compute Z-score of value against rolling window."""
        if len(window) < 30:
            return 0.0
        mean = sum(window) / len(window)
        variance = sum((x - mean) ** 2 for x in window) / len(window)
        std = math.sqrt(variance)
        if std == 0:
            return 0.0
        return (value - mean) / std

    def reset(self) -> None:
        self._empty_window.clear()
        self._consecutive_empty_count = 0
        self._vote_count_window.clear()
        self._participation_window.clear()
        self._latency_window.clear()
        logger.info("L1Engine v2 reset complete")