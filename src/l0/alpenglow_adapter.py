"""
SolTwin v10 — Alpenglow Consensus Adapter

Detects whether a block was produced under TowerBFT or Alpenglow, and routes
to the appropriate VoteSource implementation.

Usage (inside extractor.py):
    from src.l0.alpenglow_adapter import ConsensusRouter
    router = ConsensusRouter(stake_cache, identity_cache, skip_rate_cache)
    vote_txs = router.extract_votes_for_slot(slot, block_data, block_time)
"""

import logging
from typing import Dict, List, Optional

from src.core.models import VoteTx
from src.l0.vote_source import AlpenglowVoteSource, TowerBFTVoteSource, VoteSource

logger = logging.getLogger(__name__)

# Vote1111 program ID
VOTE_PROGRAM = "Vote111111111111111111111111111111111111111"


def detect_consensus_mode(block_data: dict) -> str:
    """
    Detect consensus mode from raw getBlock JSON.

    TowerBFT  -> block contains Vote1111 transactions.
    Alpenglow -> block contains ZERO Vote1111 transactions
                 AND contains a certificate field.

    Returns
    -------
    str
        "tower_bft" or "alpenglow"
    """
    txs = block_data.get("transactions", []) or []
    vote_tx_count = 0

    for tx in txs:
        msg = tx.get("transaction", {}).get("message", {}) or {}
        accts = msg.get("accountKeys", []) or []
        instructions = msg.get("instructions", []) or []

        for ix in instructions:
            prog_idx = ix.get("programIdIndex")
            if prog_idx is not None and prog_idx < len(accts):
                if accts[prog_idx] == VOTE_PROGRAM:
                    vote_tx_count += 1
                    break

    has_certificate = (
        "voteCertificate" in block_data
        or "certifications" in block_data
        or "voteCertificate" in (block_data.get("meta") or {})
    )

    if vote_tx_count == 0 and has_certificate:
        logger.debug("detect_consensus_mode: alpenglow (0 vote txs, has certificate)")
        return "alpenglow"

    logger.debug("detect_consensus_mode: tower_bft (vote_txs=%s cert=%s)", vote_tx_count, has_certificate)
    return "tower_bft"


class ConsensusRouter:
    """
    Routes vote extraction to the correct VoteSource based on block type.

    Initialized once per extractor session.  Caches the two sources.
    """

    def __init__(
        self,
        stake_cache: Dict[str, int],
        identity_cache: Dict[str, str],
        skip_rate_cache: Dict[str, float],
    ):
        self.stake_cache = stake_cache
        self.identity_cache = identity_cache
        self.skip_rate_cache = skip_rate_cache

        self._tower = TowerBFTVoteSource()
        self._alpenglow = AlpenglowVoteSource()

        self._stats: Dict[str, int] = {"tower_bft": 0, "alpenglow": 0}

    def extract_votes_for_slot(
        self,
        slot: int,
        block_data: dict,
        block_time: int,
    ) -> List[VoteTx]:
        """
        Main entry point.  Detects mode, delegates to source, returns VoteTx list.
        """
        mode = detect_consensus_mode(block_data)
        self._stats[mode] += 1

        source: VoteSource = self._alpenglow if mode == "alpenglow" else self._tower

        try:
            votes = source.extract_votes(
                slot=slot,
                block_data=block_data,
                stake_cache=self.stake_cache,
                identity_cache=self.identity_cache,
                skip_rate_cache=self.skip_rate_cache,
                block_time=block_time,
            )
        except Exception as e:
            logger.error("[%s] slot=%s extraction failed: %s", source.name(), slot, e)
            votes = []

        if self._stats[mode] % 100 == 0:
            logger.info("ConsensusRouter stats: %s", self._stats)

        return votes

    def get_stats(self) -> Dict[str, int]:
        return dict(self._stats)


def is_alpenglow_block(block_data: dict) -> bool:
    """Convenience boolean wrapper."""
    return detect_consensus_mode(block_data) == "alpenglow"