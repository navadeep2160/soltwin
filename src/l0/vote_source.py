"""
SolTwin v10 — Vote Source Abstraction Layer

Abstract base + concrete implementations for TowerBFT and Alpenglow vote
extraction.  Produces identical VoteTx tuples regardless of consensus mode.

Design principle:  Alpenglow individual vote granularity is gone, but the
structural contract (who voted, with what stake) survives.
"""

import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

from src.core.models import VoteTx

logger = logging.getLogger(__name__)


class VoteSource(ABC):
    """Abstract vote source.  Implementations must return List[VoteTx]."""

    @abstractmethod
    def extract_votes(
        self,
        slot: int,
        block_data: dict,
        stake_cache: Dict[str, int],
        identity_cache: Dict[str, str],
        skip_rate_cache: Dict[str, float],
        block_time: int,
    ) -> List[VoteTx]:
        """
        Extract votes for *slot* from *block_data*.

        Parameters
        ----------
        slot : int
            Execution slot (the block being processed).
        block_data : dict
            Raw getBlock JSON response.
        stake_cache : dict
            vote_account_pubkey -> activated stake (lamports).
        identity_cache : dict
            vote_account_pubkey -> validator identity pubkey.
        skip_rate_cache : dict
            vote_account_pubkey -> skip_rate (0.0-1.0).
        block_time : int
            Unix seconds for *slot*.

        Returns
        -------
        List[VoteTx]
            One entry per participating validator.
        """
        ...

    @abstractmethod
    def name(self) -> str:
        ...


class TowerBFTVoteSource(VoteSource):
    """
    Legacy TowerBFT parser.

    Reads individual Vote1111 instructions from getBlock transactions.
    This is the path your current extractor.py already uses (via parquet),
    but provided here for completeness if you ever want direct RPC parsing.
    """

    def name(self) -> str:
        return "tower_bft"

    def extract_votes(
        self,
        slot: int,
        block_data: dict,
        stake_cache: Dict[str, int],
        identity_cache: Dict[str, str],
        skip_rate_cache: Dict[str, float],
        block_time: int,
    ) -> List[VoteTx]:
        votes: List[VoteTx] = []
        txs = block_data.get("transactions", []) or []

        for tx in txs:
            meta = tx.get("meta", {}) or {}
            err = meta.get("err")
            if err is not None:
                continue

            msg = tx.get("transaction", {}).get("message", {}) or {}
            accts = msg.get("accountKeys", []) or []
            instructions = msg.get("instructions", []) or []

            for ix in instructions:
                prog_id_idx = ix.get("programIdIndex")
                if prog_id_idx is None or prog_id_idx >= len(accts):
                    continue
                if accts[prog_id_idx] != "Vote111111111111111111111111111111111111111":
                    continue

                data = ix.get("data", "")
                if not isinstance(data, str) or not data.startswith("2zi"):
                    continue

                # Vote account is typically the first account in the instruction
                accs = ix.get("accounts", [])
                vote_account = accts[accs[0]] if accs and accs[0] < len(accts) else ""
                if not vote_account:
                    continue

                identity = identity_cache.get(vote_account, "")
                stake = stake_cache.get(vote_account, 0)
                skip = skip_rate_cache.get(vote_account, 0.0)

                # Latency proxy: we do not have per-vote arrival time here.
                # If you need real latency, use the parquet path in extractor.py.
                latency_ms = 0.0

                votes.append(
                    VoteTx(
                        voter_identity=identity,
                        vote_account=vote_account,
                        vote_slots=(slot - 1,),
                        vote_hash="",
                        stake=stake,
                        latency_ms=latency_ms,
                        confirmation_status="finalized",
                        skip_rate=skip,
                        vote_slot=slot - 1,
                    )
                )

        logger.debug("[%s] slot=%s votes=%s", self.name(), slot, len(votes))
        return votes


class AlpenglowVoteSource(VoteSource):
    """
    Alpenglow vote certificate parser.

    Alpenglow replaces per-vote transactions with an aggregate certificate
    (~1 KB) that lands in the block metadata.  Individual vote hashes,
    per-validator latency, and confirmation granularity are gone.

    This parser reconstructs VoteTx objects from the certificate + stake cache
    so that downstream L0/L1/L2 code requires ZERO changes.

    Known certificate schema variants (tried in order):
        1. block["voteCertificate"]["voters"] -> list of pubkeys
        2. block["voteCertificate"]["participation"] -> bitset + index
        3. block["certifications"] -> list of per-slot certs
    """

    def name(self) -> str:
        return "alpenglow"

    def extract_votes(
        self,
        slot: int,
        block_data: dict,
        stake_cache: Dict[str, int],
        identity_cache: Dict[str, str],
        skip_rate_cache: Dict[str, float],
        block_time: int,
    ) -> List[VoteTx]:
        votes: List[VoteTx] = []

        # ------------------------------------------------------------------
        # 1. Locate certificate
        # ------------------------------------------------------------------
        cert = self._find_certificate(block_data, slot)
        if cert is None:
            logger.warning("[%s] slot=%s no certificate found in block", self.name(), slot)
            return votes

        # ------------------------------------------------------------------
        # 2. Extract voter list (try multiple schema variants)
        # ------------------------------------------------------------------
        voter_pubkeys: List[str] = []

        # Variant A: explicit voters array
        raw_voters = cert.get("voters") or cert.get("validatorPubkeys")
        if isinstance(raw_voters, list):
            voter_pubkeys = [str(v).strip() for v in raw_voters if v]
            logger.debug("[%s] variant=A voters=%s", self.name(), len(voter_pubkeys))

        # Variant B: bitset + stake-weighted index
        if not voter_pubkeys:
            bitmap = cert.get("participationBitmap") or cert.get("bitmap")
            indices = cert.get("validatorIndices") or cert.get("indices")
            if bitmap and indices:
                try:
                    voter_pubkeys = self._bitmap_to_pubkeys(bitmap, indices, stake_cache)
                    logger.debug("[%s] variant=B voters=%s", self.name(), len(voter_pubkeys))
                except Exception as e:
                    logger.warning("[%s] bitmap decode failed: %s", self.name(), e)

        # Variant C: certifications array (per-slot nested certs)
        if not voter_pubkeys:
            certs = block_data.get("certifications")
            if isinstance(certs, list):
                for c in certs:
                    cslot = c.get("slot") or c.get("voteSlot")
                    if cslot == slot or cslot == slot - 1:
                        vlist = c.get("voters") or c.get("validatorPubkeys")
                        if isinstance(vlist, list):
                            voter_pubkeys = [str(v).strip() for v in vlist if v]
                            logger.debug("[%s] variant=C voters=%s", self.name(), len(voter_pubkeys))
                            break

        if not voter_pubkeys:
            logger.warning("[%s] slot=%s certificate found but no voter list", self.name(), slot)
            return votes

        # ------------------------------------------------------------------
        # 3. Certificate latency (single value for all voters)
        # ------------------------------------------------------------------
        cert_ts = cert.get("timestamp") or cert.get("certTimestamp")
        if isinstance(cert_ts, (int, float)) and cert_ts > 1_000_000_000:
            # cert_ts may already be milliseconds
            cert_ms = float(cert_ts) if cert_ts > 1e12 else float(cert_ts) * 1000.0
        else:
            cert_ms = float(block_time) * 1000.0  # fallback to block time

        block_time_ms = float(block_time) * 1000.0
        latency_ms = max(0.0, cert_ms - block_time_ms)

        # If latency is absurd (> 1 hour), assume cert_ts was already ms
        if latency_ms > 3_600_000:
            latency_ms = max(0.0, float(cert_ts or block_time) - block_time_ms)

        # ------------------------------------------------------------------
        # 4. Build VoteTx for every voter
        # ------------------------------------------------------------------
        vote_slot_proxy = slot - 1
        for pubkey in voter_pubkeys:
            if not pubkey:
                continue
            identity = identity_cache.get(pubkey, "")
            stake = stake_cache.get(pubkey, 0)
            skip = skip_rate_cache.get(pubkey, 0.0)

            votes.append(
                VoteTx(
                    voter_identity=identity,
                    vote_account=pubkey,
                    vote_slots=(vote_slot_proxy,),
                    vote_hash="",                     # Gone under Alpenglow
                    stake=stake,
                    latency_ms=latency_ms,            # Same for all voters
                    confirmation_status="finalized",  # Certificate implies finalized
                    skip_rate=skip,
                    vote_slot=vote_slot_proxy,
                )
            )

        logger.info("[%s] slot=%s voters=%s latency_ms=%.0f", self.name(), slot, len(votes), latency_ms)
        return votes

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _find_certificate(self, block_data: dict, slot: int):
        """Try multiple certificate locations.  Return dict or None."""
        # Direct field
        if "voteCertificate" in block_data:
            return block_data["voteCertificate"]
        if "certifications" in block_data:
            certs = block_data["certifications"]
            if isinstance(certs, list) and certs:
                return certs[0]
            if isinstance(certs, dict):
                return certs
        # Nested in meta
        meta = block_data.get("meta", {}) or {}
        if "voteCertificate" in meta:
            return meta["voteCertificate"]
        # Nested in block rewards / rewards array (some specs)
        rewards = block_data.get("rewards", [])
        if isinstance(rewards, list):
            for r in rewards:
                if isinstance(r, dict) and r.get("voteCertificate"):
                    return r["voteCertificate"]
        return None

    def _bitmap_to_pubkeys(
        self,
        bitmap,
        indices,
        stake_cache: Dict[str, int],
    ) -> List[str]:
        """
        Decode participation bitmap to voter pubkeys.

        bitmap: hex string or bytes or int
        indices: ordered list of validator indices or pubkeys
        stake_cache: used as ordered key list if indices are ints
        """
        # Convert bitmap to bit array
        if isinstance(bitmap, str):
            # hex string
            bm_int = int(bitmap, 16)
        elif isinstance(bitmap, (bytes, bytearray)):
            bm_int = int.from_bytes(bitmap, "big")
        elif isinstance(bitmap, int):
            bm_int = bitmap
        else:
            raise ValueError(f"Unsupported bitmap type: {type(bitmap)}")

        ordered_keys = list(stake_cache.keys())
        voters: List[str] = []

        for idx in indices:
            if isinstance(idx, int):
                bit = (bm_int >> idx) & 1
                if bit and idx < len(ordered_keys):
                    voters.append(ordered_keys[idx])
            elif isinstance(idx, str):
                # indices may already be pubkeys
                voters.append(idx)

        return voters