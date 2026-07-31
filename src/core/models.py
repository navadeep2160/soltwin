"""
SolTwin v9.1 — Core Models v2 (Full Upgrade)
Changes:
- VoteTx: added skip_rate, vote_slot (true voted-for slot)
- L0Record: added block_time (unix seconds)
- L1Record: added 7 subgraph-local features + 3 temporal Z-scores
- Removed 5 dead static features from active computation
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class VoteTx:
    """Single vote transaction."""
    voter_identity: str
    vote_account: str
    vote_slots: Tuple[int, ...]
    vote_hash: str
    stake: int
    latency_ms: float
    confirmation_status: str
    # NEW v2:
    skip_rate: float = 0.0          # Validator skip rate (0-1)
    vote_slot: int = 0              # Slot this vote is FOR (not execution slot)


@dataclass
class L0Record:
    """Raw slot-level data from collectors."""
    slot: int
    blockhash: str
    parent_slot: int
    # NEW v2:
    block_time: int = 0             # Block production time (unix seconds)
    leader: str = ""
    tx_count: int = 0
    is_empty: bool = False
    block_known: bool = False
    vote_txs: Tuple[VoteTx, ...] = field(default_factory=tuple)


@dataclass
class L1Record:
    """Per-slot consensus metrics."""
    slot: int
    vote_count: int = 0
    validator_votes: Dict[str, Dict[str, int]] = field(default_factory=dict)
    stake_weighted_votes: Dict[str, int] = field(default_factory=dict)

    # Core live features (kept)
    vote_hash_diversity: int = 0
    largest_fork_stake_share: float = 0.0
    empty_slot: int = 0
    empty_slot_rate: float = 0.0
    vote_to_tx_ratio: float = 0.0
    consecutive_empty: int = 0
    vote_delay_variance: float = 0.0
    validator_participation: float = 0.0
    stake_concentration: float = 0.0

    # NEW v2 — Subgraph-local features
    missing_validator_count: int = 0
    voting_set_gini: float = 0.0
    latency_p95: float = 0.0
    latency_mean: float = 0.0
    leader_share: float = 0.0
    skip_rate_mean: float = 0.0
    vote_effectiveness_proxy: float = 0.0

    # NEW v2 — Temporal drift features (24h rolling Z-scores)
    vote_count_zscore: float = 0.0
    participation_zscore: float = 0.0
    latency_zscore: float = 0.0

    # Metadata
    blockhash: str = ""
    parent_slot: int = 0

    # DEPRECATED — kept for backward compatibility only
    fork_count: int = 0
    network_stake_concentration: float = 0.0
    nakamoto_33: int = 0
    nakamoto_66: int = 0
    stake_gini: float = 0.0
    leader_diversity: float = 0.0
    leader_failure_rate: float = 0.0