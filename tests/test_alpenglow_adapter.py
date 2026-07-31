#!/usr/bin/env python3
"""
SolTwin v10 — Alpenglow Adapter Verification

Run this after placing the four new files in ~/solana/src/:
    src/l0/vote_source.py
    src/l0/alpenglow_adapter.py
    src/l1/alpenglow_degradation.py
    src/core/models.py

Command:
    PYTHONPATH=/home/navadeep2160/solana uv run python tests/test_alpenglow_adapter.py
"""

import sys
sys.path.insert(0, "/home/navadeep2160/solana")

from src.core.models import L0Record, L1Record, VoteTx
from src.l0.alpenglow_adapter import detect_consensus_mode, ConsensusRouter, is_alpenglow_block
from src.l0.vote_source import AlpenglowVoteSource, TowerBFTVoteSource
from src.l1.alpenglow_degradation import degrade_for_alpenglow


def make_towerbft_block():
    """Mock getBlock response with one Vote1111 transaction."""
    return {
        "transactions": [
            {
                "transaction": {
                    "message": {
                        "accountKeys": [
                            "Vote111111111111111111111111111111111111111",
                            "voterA111111111111111111111111111111111111",
                        ],
                        "instructions": [
                            {
                                "programIdIndex": 0,
                                "accounts": [1],
                                "data": "2ziB8J...",
                            }
                        ],
                    }
                },
                "meta": {"err": None},
            }
        ]
    }


def make_alpenglow_block():
    """Mock getBlock response with certificate, zero Vote1111 transactions."""
    return {
        "transactions": [],  # No individual vote transactions
        "voteCertificate": {
            "voters": [
                "voterA111111111111111111111111111111111111",
                "voterB111111111111111111111111111111111111",
                "voterC111111111111111111111111111111111111",
            ],
            "timestamp": 1753862400.0,  # Unix seconds
            "slot": 436000001,
        },
        "blockTime": 1753862399,
    }


def test_detect_towerbft():
    block = make_towerbft_block()
    mode = detect_consensus_mode(block)
    assert mode == "tower_bft", f"Expected tower_bft, got {mode}"
    assert not is_alpenglow_block(block)
    print("[PASS] detect_consensus_mode -> tower_bft")


def test_detect_alpenglow():
    block = make_alpenglow_block()
    mode = detect_consensus_mode(block)
    assert mode == "alpenglow", f"Expected alpenglow, got {mode}"
    assert is_alpenglow_block(block)
    print("[PASS] detect_consensus_mode -> alpenglow")


def test_alpenglow_vote_source():
    source = AlpenglowVoteSource()
    block = make_alpenglow_block()
    slot = 436000001
    block_time = 1753862399

    stake_cache = {
        "voterA111111111111111111111111111111111111": 1_000_000_000,
        "voterB111111111111111111111111111111111111": 2_000_000_000,
        "voterC111111111111111111111111111111111111": 500_000_000,
    }
    identity_cache = {
        "voterA111111111111111111111111111111111111": "identA",
        "voterB111111111111111111111111111111111111": "identB",
        "voterC111111111111111111111111111111111111": "identC",
    }
    skip_cache = {
        "voterA111111111111111111111111111111111111": 0.02,
        "voterB111111111111111111111111111111111111": 0.05,
        "voterC111111111111111111111111111111111111": 0.01,
    }

    votes = source.extract_votes(slot, block, stake_cache, identity_cache, skip_cache, block_time)

    assert len(votes) == 3, f"Expected 3 votes, got {len(votes)}"

    for v in votes:
        assert isinstance(v, VoteTx), f"Expected VoteTx, got {type(v)}"
        assert v.vote_hash == "", "Alpenglow vote_hash must be empty"
        assert v.confirmation_status == "finalized", "Certificate implies finalized"
        assert v.vote_slot == slot - 1, f"vote_slot proxy wrong: {v.vote_slot}"
        assert v.latency_ms >= 0, f"latency must be >= 0, got {v.latency_ms}"
        assert v.stake > 0, f"stake must be > 0, got {v.stake}"
        assert v.voter_identity in ("identA", "identB", "identC")

    # Latency should be ~1000ms (timestamp 1753862400.0 - block_time 1753862399)
    assert abs(votes[0].latency_ms - 1000.0) < 10, f"Latency proxy wrong: {votes[0].latency_ms}"

    print(f"[PASS] AlpenglowVoteSource -> {len(votes)} VoteTx, latency={votes[0].latency_ms:.0f}ms")


def test_consensus_router():
    stake_cache = {
        "voterA111111111111111111111111111111111111": 1_000_000_000,
    }
    identity_cache = {"voterA111111111111111111111111111111111111": "identA"}
    skip_cache = {"voterA111111111111111111111111111111111111": 0.0}

    router = ConsensusRouter(stake_cache, identity_cache, skip_cache)

    # TowerBFT
    tb_votes = router.extract_votes_for_slot(100, make_towerbft_block(), 999)
    assert len(tb_votes) == 1
    assert router.get_stats()["tower_bft"] == 1

    # Alpenglow
    ag_votes = router.extract_votes_for_slot(101, make_alpenglow_block(), 1000)
    assert len(ag_votes) == 3
    assert router.get_stats()["alpenglow"] == 1

    print("[PASS] ConsensusRouter routes both modes correctly")


def test_l1_degradation():
    # Build a fake L1Record as if L1Engine produced it
    l1 = L1Record(
        slot=436000001,
        vote_count=3,
        validator_votes={"identA": {"hash1": 1000}},
        stake_weighted_votes={"hash1": 1000},
        vote_hash_diversity=1,
        largest_fork_stake_share=1.0,
        empty_slot=0,
        empty_slot_rate=0.0,
        vote_to_tx_ratio=0.3,
        consecutive_empty=0,
        vote_delay_variance=12.5,
        validator_participation=0.953,
        stake_concentration=0.15,
        missing_validator_count=34,
        voting_set_gini=0.734,
        latency_p95=180000.0,
        latency_mean=170000.0,
        leader_share=0.05,
        skip_rate_mean=0.02,
        vote_effectiveness_proxy=0.95,
        vote_count_zscore=0.1,
        participation_zscore=-0.2,
        latency_zscore=1.5,
        blockhash="abc123",
        parent_slot=436000000,
    )

    degraded = degrade_for_alpenglow(l1, certificate_latency_ms=120.0)

    assert degraded.validator_votes == {}, "validator_votes must be empty"
    assert degraded.stake_weighted_votes == {}, "stake_weighted_votes must be empty"
    assert degraded.vote_hash_diversity == 0
    assert degraded.largest_fork_stake_share == 0.0
    assert degraded.vote_delay_variance == 0.0
    assert degraded.latency_mean == 120.0
    assert degraded.latency_p95 == 120.0
    assert degraded.vote_effectiveness_proxy == 0.953  # falls back to participation

    # Preserved fields
    assert degraded.vote_count == 3
    assert degraded.validator_participation == 0.953
    assert degraded.stake_concentration == 0.15
    assert degraded.voting_set_gini == 0.734

    print("[PASS] degrade_for_alpenglow sets correct defaults, preserves live features")


def test_l0_record_from_alpenglow():
    """Verify L0Record can be built from Alpenglow VoteTx list."""
    source = AlpenglowVoteSource()
    block = make_alpenglow_block()
    votes = source.extract_votes(
        436000001,
        block,
        {
            "voterA111111111111111111111111111111111111": 1_000_000_000,
            "voterB111111111111111111111111111111111111": 2_000_000_000,
            "voterC111111111111111111111111111111111111": 500_000_000,
        },
        {},
        {},
        1753862399,
    )

    l0 = L0Record(
        slot=436000001,
        blockhash="abc123",
        parent_slot=436000000,
        block_time=1753862399,
        leader="leader111111111111111111111111111111111111",
        tx_count=150,
        is_empty=False,
        block_known=True,
        vote_txs=tuple(votes),
    )

    assert len(l0.vote_txs) == 3  # vote count is length of vote_txs tuple
    assert len(l0.vote_txs) == 3
    assert l0.block_time == 1753862399
    print("[PASS] L0Record builds cleanly from Alpenglow votes")


if __name__ == "__main__":
    print("=" * 60)
    print("SOLTWIN v10 — ALPENGLOW ADAPTER VERIFICATION")
    print("=" * 60)

    test_detect_towerbft()
    test_detect_alpenglow()
    test_alpenglow_vote_source()
    test_consensus_router()
    test_l1_degradation()
    test_l0_record_from_alpenglow()

    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)