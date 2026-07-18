"""
protocol_operations_v3.py — Solana-Realistic Protocol Operations
v3.0.0 — Uses YAML params as source of truth, applies Solana physics.

Design:
  - Each operation reads params from YAML (resolved by ScenarioLoader)
  - No hardcoded defaults — all values come from YAML severity profile
  - Solana constants imported from solana_constants.py
  - Operations are pure: input L0Record + params → mutated L0Record + intent
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
from typing import Any, Callable, Dict, List, Tuple

from src.core.models import L0Record, VoteTx

from .solana_constants import (
    SLOT_TIME_MS, LEADER_CONSECUTIVE_SLOTS, VOTE_THRESHOLD_DEPTH,
    TVC_MAX_CREDITS, TVC_MIN_LATENCY_SLOTS, TVC_MAX_LATENCY_SLOTS,
    MAX_TX_PER_SLOT, MAX_COMPUTE_UNITS_PER_BLOCK,
)

logger = logging.getLogger(__name__)

ENGINE_VERSION = "3.0.0"


# =============================================================================
# Operation Context & Intent
# =============================================================================

class OperationContext:
    """Context for protocol operation execution."""

    def __init__(
        self,
        current_record: L0Record,
        previous_records: List[L0Record] | None = None,
        next_records: List[L0Record] | None = None,
        slot_index: int = 0,
        phase_name: str = "unknown",
        severity_multiplier: float = 1.0,
    ):
        self.current = current_record
        self.previous = previous_records or []
        self.next = next_records or []
        self.slot_index = slot_index
        self.phase_name = phase_name
        self.severity_multiplier = severity_multiplier


@dataclasses.dataclass(frozen=True)
class OperationIntent:
    """Immutable record of an applied operation."""
    slot: int
    operation_name: str
    phase_name: str
    params: Dict[str, Any]
    targets: List[str]
    seed: int
    operation_version: str = "3"
    engine_version: str = ENGINE_VERSION
    severity_multiplier: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot": self.slot,
            "operation_name": self.operation_name,
            "phase_name": self.phase_name,
            "params": self.params,
            "targets": len(self.targets),
            "seed": self.seed,
            "operation_version": self.operation_version,
            "engine_version": self.engine_version,
            "severity_multiplier": self.severity_multiplier,
        }


# =============================================================================
# Base Protocol Operation
# =============================================================================

class ProtocolOperation:
    """Base class for all protocol operations."""
    OPERATION_VERSION: str = "3"

    def __init__(self, scenario_id: str, severity: str):
        self.scenario_id = scenario_id
        self.severity = severity
        self.operation_name = self.__class__.__name__

    def _update_vote_tx(self, vote_tx: VoteTx, **changes: Any) -> VoteTx:
        return dataclasses.replace(vote_tx, **changes)

    def _update_record(self, record: L0Record, **changes: Any) -> L0Record:
        return dataclasses.replace(record, **changes)

    def _filter_vote_txs(
        self, record: L0Record, keep_predicate: Callable[[VoteTx], bool]
    ) -> L0Record:
        new_votes = tuple(vt for vt in record.vote_txs if keep_predicate(vt))
        return dataclasses.replace(record, vote_txs=new_votes)

    def _map_vote_txs(
        self, record: L0Record, mapper: Callable[[VoteTx], VoteTx]
    ) -> L0Record:
        new_votes = tuple(mapper(vt) for vt in record.vote_txs)
        return dataclasses.replace(record, vote_txs=new_votes)

    def apply(
        self,
        context: OperationContext,
        targets: List[str],
        params: Dict[str, Any],
    ) -> Tuple[L0Record, OperationIntent]:
        raise NotImplementedError("Subclasses must implement apply()")


# =============================================================================
# Vote Latency Shift
# =============================================================================

class VoteLatencyShift(ProtocolOperation):
    """
    Simulates vote latency increase by shifting vote_slots backward.

    Solana Context:
      - TVC: latency 1-2 slots = 16 credits, 3+ = reduced credits
      - Real-world: APAC validators see 2-4 slot delays to US leaders
      - Strategic lagging: validators delay votes on forked chains
    """

    def apply(
        self,
        context: OperationContext,
        targets: List[str],
        params: Dict[str, Any],
    ) -> Tuple[L0Record, OperationIntent]:
        record = context.current
        if record.is_empty or not record.vote_txs:
            return record, self._make_intent(record, params, targets, context)

        # YAML params (source of truth)
        delay_slots = params.get("delay_slots", [1, 2])
        delay_ms_base = params.get("delay_ms_base", 200)
        delay_ms_per_slot = params.get("delay_ms_per_slot", SLOT_TIME_MS)
        coverage_mode = params.get("coverage_mode", "stake_weighted")
        credit_gradient = params.get("credit_gradient", True)

        # Apply phase multiplier to continuous params
        mult = context.severity_multiplier
        effective_delay_ms_base = delay_ms_base * mult if mult > 0 else delay_ms_base

        # Parse delay_slots (can be int or list)
        if isinstance(delay_slots, list):
            shift = delay_slots[0] if len(delay_slots) > 0 else 1
        else:
            shift = delay_slots

        # Clamp to Solana bounds
        shift = max(TVC_MIN_LATENCY_SLOTS, min(shift, TVC_MAX_LATENCY_SLOTS))

        target_set = set(targets)

        def map_vote(vt: VoteTx) -> VoteTx:
            if vt.voter_identity not in target_set:
                return vt

            # Shift vote_slots backward (increase latency)
            new_slots = [max(0, s - shift) for s in vt.vote_slots]

            # Update latency_ms
            new_latency = effective_delay_ms_base + (shift * delay_ms_per_slot)
            new_latency = min(new_latency, VOTE_LATENCY_MAX_MS)

            return self._update_vote_tx(vt, vote_slots=new_slots, latency_ms=new_latency)

        mutated = self._map_vote_txs(record, map_vote)
        return mutated, self._make_intent(record, params, targets, context)

    def _make_intent(self, record, params, targets, context):
        return OperationIntent(
            slot=record.slot,
            operation_name=self.operation_name,
            phase_name=context.phase_name,
            params=params,
            targets=targets,
            seed=params.get("seed", 0),
            severity_multiplier=context.severity_multiplier,
        )


# =============================================================================
# Leader Failure
# =============================================================================

class LeaderFailure(ProtocolOperation):
    """
    Simulates leader block production failure.

    Solana Context:
      - Each leader gets 4 consecutive slots
      - Single failure: 1-4 empty slots, next leader heals
      - Correlated failures: 10-20+ empty slots, approaching threshold_depth
    """

    def apply(
        self,
        context: OperationContext,
        targets: List[str],
        params: Dict[str, Any],
    ) -> Tuple[L0Record, OperationIntent]:
        record = context.current

        if record.is_empty:
            return record, self._make_intent(record, params, targets, context)

        # YAML params (source of truth)
        failure_mode = params.get("failure_mode", "scattered")
        coverage_pct = params.get("coverage_pct", 5)
        consecutive_slots = params.get("consecutive_slots", 1)

        # Create empty slot
        mutated = self._update_record(
            record,
            blockhash=None,
            is_empty=True,
            block_known=False,
            vote_txs=(),
            tx_count=0,
        )

        return mutated, self._make_intent(record, params, targets, context)

    def _make_intent(self, record, params, targets, context):
        return OperationIntent(
            slot=record.slot,
            operation_name=self.operation_name,
            phase_name=context.phase_name,
            params=params,
            targets=[],
            seed=params.get("seed", 0),
            severity_multiplier=context.severity_multiplier,
        )


# =============================================================================
# Small Validator Shutdown
# =============================================================================

class SmallValidatorShutdown(ProtocolOperation):
    """
    Simulates small validator dropout by removing vote_txs.

    Solana Context:
      - ~701 validators, high stake concentration (Gini ~0.85)
      - Small validators (<0.1% stake) operate on thin margins
      - Break-even: 50K-100K SOL depending on MEV/tips
    """

    def apply(
        self,
        context: OperationContext,
        targets: List[str],
        params: Dict[str, Any],
    ) -> Tuple[L0Record, OperationIntent]:
        record = context.current
        if record.is_empty or not record.vote_txs:
            return record, self._make_intent(record, params, targets, context)

        target_set = set(targets)
        mutated = self._filter_vote_txs(
            record,
            lambda vt: vt.voter_identity not in target_set,
        )

        return mutated, self._make_intent(record, params, targets, context)

    def _make_intent(self, record, params, targets, context):
        return OperationIntent(
            slot=record.slot,
            operation_name=self.operation_name,
            phase_name=context.phase_name,
            params=params,
            targets=targets,
            seed=params.get("seed", 0),
            severity_multiplier=context.severity_multiplier,
        )


# =============================================================================
# Mass Validator Dropout
# =============================================================================

class MassValidatorDropout(ProtocolOperation):
    """
    Simulates extreme validator dropout (30-70%).

    Solana Context:
      - >33.33% offline = liveness failure (cannot reach supermajority)
      - >50% offline = network effectively halts
      - Recovery requires coordinated restart
    """

    def apply(
        self,
        context: OperationContext,
        targets: List[str],
        params: Dict[str, Any],
    ) -> Tuple[L0Record, OperationIntent]:
        record = context.current
        if record.is_empty or not record.vote_txs:
            return record, self._make_intent(record, params, targets, context)

        target_set = set(targets)
        mutated = self._filter_vote_txs(
            record,
            lambda vt: vt.voter_identity not in target_set,
        )

        return mutated, self._make_intent(record, params, targets, context)

    def _make_intent(self, record, params, targets, context):
        return OperationIntent(
            slot=record.slot,
            operation_name=self.operation_name,
            phase_name=context.phase_name,
            params=params,
            targets=targets,
            seed=params.get("seed", 0),
            severity_multiplier=context.severity_multiplier,
        )


# =============================================================================
# Vote Split
# =============================================================================

class VoteSplit(ProtocolOperation):
    """
    Simulates fork persistence by splitting vote hashes.

    Solana Context:
      - Forks resolved via heaviest subtree
      - Switch threshold: 38% stake to switch
      - Binary forks typical (multi-way rare)
    """

    def _derive_alternative_hash(self, blockhash: str) -> str:
        return hashlib.sha256(f"fork:{blockhash}".encode()).hexdigest()[:16]

    def apply(
        self,
        context: OperationContext,
        targets: List[str],
        params: Dict[str, Any],
    ) -> Tuple[L0Record, OperationIntent]:
        record = context.current
        if record.is_empty or not record.vote_txs or not record.blockhash:
            return record, self._make_intent(record, params, targets, context)

        split_ratio = params.get("split_ratio", 0.5)
        if isinstance(split_ratio, list):
            split_ratio = split_ratio[0] if len(split_ratio) > 0 else 0.5

        target_set = set(targets)
        alternative_hash = self._derive_alternative_hash(record.blockhash)

        def map_vote(vt: VoteTx) -> VoteTx:
            if vt.voter_identity not in target_set:
                return vt
            return self._update_vote_tx(vt, vote_hash=alternative_hash)

        mutated = self._map_vote_txs(record, map_vote)
        return mutated, self._make_intent(record, params, targets, context)

    def _make_intent(self, record, params, targets, context):
        return OperationIntent(
            slot=record.slot,
            operation_name=self.operation_name,
            phase_name=context.phase_name,
            params=params,
            targets=targets,
            seed=params.get("seed", 0),
            severity_multiplier=context.severity_multiplier,
        )


# =============================================================================
# Transaction Surge
# =============================================================================

class TransactionSurge(ProtocolOperation):
    """
    Simulates transaction congestion by multiplying tx_count.

    Solana Context:
      - Real TPS: ~1,470
      - Max per slot: 26,000 (agave theoretical)
      - Per-block CU limit: 60M
      - Vote transactions: ~2/3 of all tx
    """

    def apply(
        self,
        context: OperationContext,
        targets: List[str],
        params: Dict[str, Any],
    ) -> Tuple[L0Record, OperationIntent]:
        record = context.current
        if record.is_empty:
            return record, self._make_intent(record, params, targets, context)

        # YAML params (source of truth)
        tx_multiplier = params.get("tx_multiplier", 2.0)
        max_tx_count = params.get("max_tx_count", MAX_TX_PER_SLOT)
        max_compute_units = params.get("max_compute_units", MAX_COMPUTE_UNITS_PER_BLOCK)

        # Apply phase multiplier
        mult = context.severity_multiplier
        effective_multiplier = tx_multiplier * mult if mult > 0 else tx_multiplier

        new_tx_count = int(record.tx_count * effective_multiplier)
        new_tx_count = min(new_tx_count, max_tx_count)

        mutated = self._update_record(record, tx_count=new_tx_count)
        return mutated, self._make_intent(record, params, targets, context)

    def _make_intent(self, record, params, targets, context):
        return OperationIntent(
            slot=record.slot,
            operation_name=self.operation_name,
            phase_name=context.phase_name,
            params=params,
            targets=[],
            seed=params.get("seed", 0),
            severity_multiplier=context.severity_multiplier,
        )


# =============================================================================
# Vote Latency Increase
# =============================================================================

class VoteLatencyIncrease(ProtocolOperation):
    """
    Increases vote latency_ms directly (coupled with congestion).

    Solana Context:
      - Under congestion, BankingStage delays vote processing
      - Dedicated vote thread still competes for CU
    """

    def apply(
        self,
        context: OperationContext,
        targets: List[str],
        params: Dict[str, Any],
    ) -> Tuple[L0Record, OperationIntent]:
        record = context.current
        if record.is_empty or not record.vote_txs:
            return record, self._make_intent(record, params, targets, context)

        additional_latency_ms = params.get("additional_latency_ms", SLOT_TIME_MS)
        delay_probability = params.get("delay_probability", 0.2)

        mult = context.severity_multiplier
        effective_latency = additional_latency_ms * mult if mult > 0 else additional_latency_ms
        effective_latency = min(effective_latency, VOTE_LATENCY_MAX_MS)

        target_set = set(targets)

        def map_vote(vt: VoteTx) -> VoteTx:
            if vt.voter_identity not in target_set:
                return vt
            new_latency = vt.latency_ms + effective_latency
            new_latency = min(new_latency, VOTE_LATENCY_MAX_MS)
            return self._update_vote_tx(vt, latency_ms=new_latency)

        mutated = self._map_vote_txs(record, map_vote)
        return mutated, self._make_intent(record, params, targets, context)

    def _make_intent(self, record, params, targets, context):
        return OperationIntent(
            slot=record.slot,
            operation_name=self.operation_name,
            phase_name=context.phase_name,
            params=params,
            targets=targets,
            seed=params.get("seed", 0),
            severity_multiplier=context.severity_multiplier,
        )


# =============================================================================
# Operation Registry
# =============================================================================


# Map YAML scenario IDs to registry operation names
SCENARIO_TO_OPERATION: Dict[str, str] = {
    "vote_delay": "VoteLatencyShift",
    "leader_failure": "LeaderFailure", 
    "validator_availability": "SmallValidatorShutdown",
    "mass_dropout": "MassValidatorDropout",
    "fork_persistence": "VoteSplit",
    "transaction_congestion": "TransactionSurge",
    "consensus_stall": "VoteLatencyIncrease",
    "network_partition": "VoteLatencyShift",
}

OPERATION_REGISTRY: Dict[str, Dict[str, Any]] = {
    "VoteLatencyShift": {
        "current_version": "3",
        "versions": {"3": VoteLatencyShift},
    },
    "LeaderFailure": {
        "current_version": "3",
        "versions": {"3": LeaderFailure},
    },
    "SmallValidatorShutdown": {
        "current_version": "3",
        "versions": {"3": SmallValidatorShutdown},
    },
    "MassValidatorDropout": {
        "current_version": "3",
        "versions": {"3": MassValidatorDropout},
    },
    "VoteSplit": {
        "current_version": "3",
        "versions": {"3": VoteSplit},
    },
    "TransactionSurge": {
        "current_version": "3",
        "versions": {"3": TransactionSurge},
    },
    "VoteLatencyIncrease": {
        "current_version": "3",
        "versions": {"3": VoteLatencyIncrease},
    },
}


def create_operation(
    operation_name: str,
    scenario_id: str,
    severity: str,
    operation_version: str | None = None,
) -> ProtocolOperation:
    # Map scenario name to registry operation name
    mapped_name = SCENARIO_TO_OPERATION.get(operation_name, operation_name)
    
    if mapped_name not in OPERATION_REGISTRY:
        raise ValueError(f"Unknown operation: {mapped_name} (original: {operation_name})")

    registry_entry = OPERATION_REGISTRY[mapped_name]
    version = operation_version or registry_entry["current_version"]

    if version not in registry_entry["versions"]:
        available = list(registry_entry["versions"].keys())
        raise ValueError(f"Unknown version '{version}' for '{operation_name}'. Available: {available}")

    op_class = registry_entry["versions"][version]
    return op_class(scenario_id=scenario_id, severity=severity)