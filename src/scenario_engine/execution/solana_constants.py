"""
solana_constants.py — Single Source of Truth for Solana Protocol Constants
v3.0.0 — Research-grade, never duplicate these values elsewhere.

All values sourced from:
- Anza Agave client source code
- SIMD specifications
- Solana Foundation documentation
- Chainspect mainnet metrics (2026)
"""

from __future__ import annotations

# =============================================================================
# Time & Slot Parameters
# =============================================================================
SLOT_TIME_MS: int = 400                    # 400ms per slot (Solana core invariant)
SLOTS_PER_EPOCH: int = 432000              # ~2 days per epoch
SLOTS_PER_SECOND: float = 1000.0 / SLOT_TIME_MS  # 2.5 slots/second
SECONDS_PER_SLOT: float = SLOT_TIME_MS / 1000.0   # 0.4 seconds/slot

# =============================================================================
# Leader Schedule
# =============================================================================
LEADER_CONSECUTIVE_SLOTS: int = 4          # Each leader gets 4 consecutive slots
LEADER_ROTATION_TIME_MS: int = LEADER_CONSECUTIVE_SLOTS * SLOT_TIME_MS  # 1600ms

# =============================================================================
# Tower BFT Consensus
# =============================================================================
VOTE_THRESHOLD_DEPTH: int = 8              # Minimum depth for confidence check
MAX_LOCKOUT_VOTES: int = 32                # Votes to root (finality)
SUPERMAJORITY_PCT: float = 66.67           # 2/3 stake for confirmation
SWITCH_THRESHOLD_PCT: float = 38.0          # 38% to switch forks
DUPLICATE_THRESHOLD_PCT: float = 52.0      # 52% for duplicate slot detection
FINALITY_SLOTS: int = MAX_LOCKOUT_VOTES    # 32 slots to finality
FINALITY_TIME_MS: int = FINALITY_SLOTS * SLOT_TIME_MS  # ~12.8 seconds

# =============================================================================
# Transaction & Compute Limits
# =============================================================================
MAX_TX_PER_SLOT: int = 26000               # Agave client theoretical max
MAX_TX_PER_SECOND: int = int(MAX_TX_PER_SLOT * SLOTS_PER_SECOND)  # ~65,000
REAL_TPS: int = 1470                       # Real-world TPS (Chainspect 2026)
MAX_OBSERVED_TPS: int = 6284               # Max observed TPS on mainnet
STRESS_TEST_TPS: int = 107540              # Stress test result (mostly noops)
MAX_COMPUTE_UNITS_PER_BLOCK: int = 60_000_000  # Per-block CU limit
MAX_COMPUTE_UNITS_PER_TX: int = 1_400_000  # Per-transaction CU limit

# =============================================================================
# Vote & TVC (Timely Vote Credits)
# =============================================================================
TVC_MAX_CREDITS: int = 16                  # Max credits at latency <= 2 slots
TVC_MIN_LATENCY_SLOTS: int = 1             # Minimum vote latency (slot+1)
TVC_MAX_LATENCY_SLOTS: int = 512           # Slot hash retention limit
VOTE_LATENCY_MAX_MS: int = TVC_MAX_LATENCY_SLOTS * SLOT_TIME_MS  # 204,800ms

# =============================================================================
# Network & Propagation
# =============================================================================
TURBINE_FANOUT: int = 200                  # Turbine propagation fanout
GOSSIP_CRDS_SIZE_LIMIT: int = 65536        # Gossip CRDS table size limit
GOSSIP_PUSH_FANOUT: int = 6                # Gossip push fanout

# =============================================================================
# Stake & Economics
# =============================================================================
NAKAMOTO_COEFFICIENT: int = 18             # Mainnet Nakamoto coefficient (2026)
VALIDATOR_COUNT_MAINNET: int = 701         # Mainnet validator count (2026)
STAKE_GINI_COEFFICIENT: float = 0.85       # Approximate stake concentration
MIN_VIABLE_STAKE_SOL: int = 50000          # ~50K SOL minimum for break-even
AVG_OPERATING_COST_SOL_PER_EPOCH: int = 15  # ~15 SOL/epoch for bare-metal

# =============================================================================
# Consensus Thresholds (for impact calculations)
# =============================================================================
LIVENESS_FAILURE_THRESHOLD: float = 1.0 - SUPERMAJORITY_PCT / 100.0  # 0.3333
PARTICIPATION_CRITICAL: float = 0.50        # <50% = severe degradation
PARTICIPATION_WARNING: float = 0.6667       # <66.67% = cannot confirm
EMPTY_SLOT_NORMAL_PCT: float = 0.02         # 2% empty slots normal
EMPTY_SLOT_WARNING_PCT: float = 0.10      # 10% = stressed
EMPTY_SLOT_CRITICAL_PCT: float = 0.25      # 25% = critical

# =============================================================================
# Stage Assignment Thresholds (Hybrid+ Engine)
# =============================================================================
# Attack phase provides base stage, these metrics can bump it up
STAGE_S0_PARTICIPATION_MIN: float = 0.95   # >95% = S0
STAGE_S1_PARTICIPATION_MIN: float = 0.90   # 90-95% = S1
STAGE_S2_PARTICIPATION_MIN: float = 0.75   # 75-90% = S2
STAGE_S3_PARTICIPATION_MIN: float = 0.50   # 50-75% = S3
STAGE_S4_PARTICIPATION_MAX: float = 0.50   # <50% = S4

STAGE_S4_CONSECUTIVE_EMPTY: int = VOTE_THRESHOLD_DEPTH  # >8 empty = S4
STAGE_S3_CONSECUTIVE_EMPTY: int = 5          # 5-8 empty = S3
STAGE_S2_CONSECUTIVE_EMPTY: int = 3          # 3-5 empty = S2

STAGE_S4_VOTE_DELAY_SLOTS: int = 10          # >10 slot delay = S4
STAGE_S3_VOTE_DELAY_SLOTS: int = 6           # 6-10 slot delay = S3
STAGE_S2_VOTE_DELAY_SLOTS: int = 3           # 3-6 slot delay = S2

STAGE_S4_FORK_DEPTH: int = 8                 # >8 slot fork = S4
STAGE_S3_FORK_DEPTH: int = 5                 # 5-8 slot fork = S3
STAGE_S2_FORK_DEPTH: int = 3               # 3-5 slot fork = S2

# =============================================================================
# Quality Thresholds
# =============================================================================
QUALITY_EXPORT_THRESHOLD: float = 0.95     # 95/100 for production export
QUALITY_REVIEW_THRESHOLD: float = 0.70      # 70/100 for review
QUALITY_REJECT_THRESHOLD: float = 0.50     # <50 = reject

# =============================================================================
# Batch Configuration
# =============================================================================
BATCH_SEED_BASE: int = 42
BATCH_SLOT_COUNT: int = 10000              # 10,000 slots per scenario run
BATCH_ESTIMATED_TIME_MIN: int = 15         # ~15 min per scenario


def slots_to_time_str(slots: int) -> str:
    """Convert slot count to human-readable time."""
    seconds = slots * SECONDS_PER_SLOT
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}min"
    else:
        return f"{seconds / 3600:.1f}h"


def participation_to_stage(participation: float) -> str:
    """Map validator participation to stage (protocol impact)."""
    if participation >= STAGE_S0_PARTICIPATION_MIN:
        return "S0"
    elif participation >= STAGE_S1_PARTICIPATION_MIN:
        return "S1"
    elif participation >= STAGE_S2_PARTICIPATION_MIN:
        return "S2"
    elif participation >= STAGE_S3_PARTICIPATION_MIN:
        return "S3"
    else:
        return "S4"


def consecutive_empty_to_stage(consecutive: int) -> str:
    """Map consecutive empty slots to stage."""
    if consecutive >= STAGE_S4_CONSECUTIVE_EMPTY:
        return "S4"
    elif consecutive >= STAGE_S3_CONSECUTIVE_EMPTY:
        return "S3"
    elif consecutive >= STAGE_S2_CONSECUTIVE_EMPTY:
        return "S2"
    elif consecutive >= 1:
        return "S1"
    return "S0"