"""
SolTwin v10 — Attack Catalog
6 attack families grounded in real Solana mainnet incidents.
Thresholds derived from:
  - Grape IDO Sept 2021 (vote delay, tx congestion)
  - Candy Machine Apr 2022 (tx congestion)
  - Oct 2022 duplicate block bug (fork)
  - Feb 2023 large block broadcast (leader failure)
  - Sept 2022 durable nonce bug (participation drop)
  - Ongoing stake centralization (stake concentration, NC=31)

NO YAML. NO interpolation. Single source of truth.
"""

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class AttackFamily:
    """Immutable definition of one attack family."""
    name: str
    description: str
    # Per-severity mutation parameters.
    # Outer key: "mild" | "moderate" | "severe"
    # Inner key: parameter name used by mutation_ops.py
    params: Dict[str, Dict[str, float]]
    # L1 features expected to deviate (for validation only, not hard-enforced)
    expected_features: Tuple[str, ...]


# ------------------------------------------------------------------------------
# CATALOG — 6 families
# ------------------------------------------------------------------------------
CATALOG = {
    "VOTE_DELAY": AttackFamily(
        name="VOTE_DELAY",
        description=(
            "Increase vote latency and delay vote slot landing. "
            "Mimics Grape IDO Sept 2021 where vote txs were drowned by spam."
        ),
        params={
            "mild":       {"delay_ms_base": 5_000,  "delay_ms_per_slot": 200,  "coverage": 0.30},
            "moderate":   {"delay_ms_base": 15_000, "delay_ms_per_slot": 500,  "coverage": 0.50},
            "severe":     {"delay_ms_base": 30_000, "delay_ms_per_slot": 1_000, "coverage": 0.70},
        },
        expected_features=("latency_mean", "latency_p95", "vote_delay_variance"),
    ),
    "TRANSACTION_CONGESTION": AttackFamily(
        name="TRANSACTION_CONGESTION",
        description=(
            "Surge non-vote transactions, causing vote throughput collapse. "
            "Mimics Candy Machine Apr 2022 bot flood (6M TPS)."
        ),
        params={
            "mild":       {"tx_multiplier": 2.0,  "vote_drop_rate": 0.10},
            "moderate":   {"tx_multiplier": 5.0,  "vote_drop_rate": 0.25},
            "severe":     {"tx_multiplier": 10.0, "vote_drop_rate": 0.40},
        },
        expected_features=("vote_to_tx_ratio", "vote_count", "latency_mean"),
    ),
    "FORK": AttackFamily(
        name="FORK",
        description=(
            "Split validator votes across competing hashes. "
            "Mimics Oct 2022 duplicate block bug creating divergent fork choice."
        ),
        params={
            "mild":       {"split_ratio": 0.20, "alt_hash": "fork_hash_mild"},
            "moderate":   {"split_ratio": 0.35, "alt_hash": "fork_hash_mod"},
            "severe":     {"split_ratio": 0.50, "alt_hash": "fork_hash_sev"},
        },
        expected_features=(
            "vote_hash_diversity", "largest_fork_stake_share", "vote_effectiveness_proxy"
        ),
    ),
    "STAKE_CONCENTRATION": AttackFamily(
        name="STAKE_CONCENTRATION",
        description=(
            "Concentrate voting stake into a small validator set. "
            "Models ongoing mainnet centralization risk."
        ),
        params={
            "mild":       {"target_share": 0.30, "coverage": 0.25},
            "moderate":   {"target_share": 0.50, "coverage": 0.15},
            "severe":     {"target_share": 0.80, "coverage": 0.10},
        },
        expected_features=("stake_concentration", "voting_set_gini", "leader_share"),
    ),
    "LEADER_FAILURE": AttackFamily(
        name="LEADER_FAILURE",
        description=(
            "Leader produces empty block; votes collapse. "
            "Mimics Feb 2023 malfunctioning validator overwhelming Turbine."
        ),
        params={
            "mild":       {"consecutive_slots": 1},
            "moderate":   {"consecutive_slots": 2},
            "severe":     {"consecutive_slots": 3},
        },
        expected_features=("consecutive_empty", "empty_slot_rate", "vote_count"),
    ),
    "PARTICIPATION_DROP": AttackFamily(
        name="PARTICIPATION_DROP",
        description=(
            "Mass validator dropout below superminority threshold. "
            "Mimics Sept 2022 durable nonce bug (20% nodes desynced)."
        ),
        params={
            "mild":       {"drop_rate": 0.10},
            "moderate":   {"drop_rate": 0.20},
            "severe":     {"drop_rate": 0.35},
        },
        expected_features=("validator_participation", "missing_validator_count", "vote_count"),
    ),
}

SEVERITIES = ("mild", "moderate", "severe")
FAMILY_NAMES = tuple(CATALOG.keys())
LABEL_MAP = {name: idx for idx, name in enumerate(["NORMAL"] + list(FAMILY_NAMES))}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}