"""
SolTwin v9.1 — Protocol Operations v2.0
Severity-aware mutations for S0-S4 stage coverage.
"""

from __future__ import annotations

import dataclasses
import hashlib
from typing import Any, Callable, Dict, List, Tuple

from src.core.models import L0Record, VoteTx


ENGINE_VERSION = "2.0.0"


class OperationContext:
    def __init__(
        self,
        current_record: L0Record,
        previous_records: List[L0Record] | None = None,
        next_records: List[L0Record] | None = None,
        slot_index: int = 0,
    ):
        self.current = current_record
        self.previous = previous_records or []
        self.next = next_records or []
        self.slot_index = slot_index


class OperationIntent:
    def __init__(
        self,
        slot: int,
        operation_name: str,
        params: Dict[str, Any],
        targets: List[str],
        seed: int,
        operation_version: str = "1",
        engine_version: str = ENGINE_VERSION,
    ):
        self.slot = slot
        self.operation_name = operation_name
        self.operation_version = operation_version
        self.engine_version = engine_version
        self.params = params
        self.targets = targets
        self.seed = seed

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot": self.slot,
            "operation_name": self.operation_name,
            "operation_version": self.operation_version,
            "engine_version": self.engine_version,
            "params": self.params,
            "targets": self.targets,
            "seed": self.seed,
        }

    def __repr__(self) -> str:
        return (
            f"OperationIntent(slot={self.slot}, op={self.operation_name}, "
            f"op_ver={self.operation_version}, engine={self.engine_version}, "
            f"targets={len(self.targets)}, seed={self.seed})"
        )


class ProtocolOperation:
    OPERATION_VERSION: str = "2"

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


class VoteLatencyShift(ProtocolOperation):
    SLOT_TIME_MS = 400

    def apply(
        self,
        context: OperationContext,
        targets: List[str],
        params: Dict[str, Any],
    ) -> Tuple[L0Record, OperationIntent]:
        record = context.current
        if record.is_empty or not record.vote_txs:
            return record, OperationIntent(
                slot=record.slot,
                operation_name=self.operation_name,
                params=params,
                targets=[],
                seed=params.get("seed", 0),
                operation_version=self.OPERATION_VERSION,
            )

        delay_slots = params.get("delay_slots", 2)
        if isinstance(delay_slots, list):
            import random
            delay_slots = random.choice(delay_slots)
        target_set = set(targets)

        def map_vote(vt: VoteTx) -> VoteTx:
            if vt.voter_identity not in target_set:
                return vt
            return self._update_vote_tx(
                vt,
                injected_delay_slots=delay_slots
            )

        mutated = self._map_vote_txs(record, map_vote)
        intent = OperationIntent(
            slot=record.slot,
            operation_name=self.operation_name,
            params=params,
            targets=targets,
            seed=params.get("seed", 0),
            operation_version=self.OPERATION_VERSION,
        )
        return mutated, intent


class LeaderFailure(ProtocolOperation):
    """
    v2.0: Reads failure_mode, coverage_pct, consecutive_slots, duration_slots from YAML params.
    """

    def apply(
        self,
        context: OperationContext,
        targets: List[str],
        params: Dict[str, Any],
    ) -> Tuple[L0Record, OperationIntent]:
        record = context.current

        if record.is_empty:
            return record, OperationIntent(
                slot=record.slot,
                operation_name=self.operation_name,
                params=params,
                targets=[],
                seed=params.get("seed", 0),
                operation_version=self.OPERATION_VERSION,
            )

        failure_mode = params.get("failure_mode", "scattered")
        coverage_pct = params.get("coverage_pct", 5)
        consecutive_slots = params.get("consecutive_slots", 1)
        duration_slots = params.get("duration_slots", 100)

        mutated = self._update_record(
            record,
            blockhash=None,
            is_empty=True,
            block_known=False,
            vote_txs=(),
        )

        intent_params = {
            "seed": params.get("seed", 0),
            "failure_mode": failure_mode,
            "coverage_pct": coverage_pct,
            "consecutive_slots": consecutive_slots,
            "duration_slots": duration_slots,
        }

        intent = OperationIntent(
            slot=record.slot,
            operation_name=self.operation_name,
            params=intent_params,
            targets=[],
            seed=params.get("seed", 0),
            operation_version=self.OPERATION_VERSION,
        )
        return mutated, intent


class ValidatorDropout(ProtocolOperation):
    def apply(
        self,
        context: OperationContext,
        targets: List[str],
        params: Dict[str, Any],
    ) -> Tuple[L0Record, OperationIntent]:
        record = context.current
        if record.is_empty or not record.vote_txs:
            return record, OperationIntent(
                slot=record.slot,
                operation_name=self.operation_name,
                params=params,
                targets=[],
                seed=params.get("seed", 0),
                operation_version=self.OPERATION_VERSION,
            )

        target_set = set(targets)
        mutated = self._filter_vote_txs(
            record,
            lambda vt: vt.voter_identity not in target_set,
        )

        intent = OperationIntent(
            slot=record.slot,
            operation_name=self.operation_name,
            params=params,
            targets=targets,
            seed=params.get("seed", 0),
            operation_version=self.OPERATION_VERSION,
        )
        return mutated, intent


class SmallValidatorShutdown(ProtocolOperation):
    def apply(
        self,
        context: OperationContext,
        targets: List[str],
        params: Dict[str, Any],
    ) -> Tuple[L0Record, OperationIntent]:
        record = context.current
        if record.is_empty or not record.vote_txs:
            return record, OperationIntent(
                slot=record.slot,
                operation_name=self.operation_name,
                params=params,
                targets=[],
                seed=params.get("seed", 0),
                operation_version=self.OPERATION_VERSION,
            )

        target_set = set(targets)
        mutated = self._filter_vote_txs(
            record,
            lambda vt: vt.voter_identity not in target_set,
        )

        intent = OperationIntent(
            slot=record.slot,
            operation_name=self.operation_name,
            params=params,
            targets=targets,
            seed=params.get("seed", 0),
            operation_version=self.OPERATION_VERSION,
        )
        return mutated, intent


class MassValidatorDropout(ProtocolOperation):
    """
    v2.0: Reads dropout_pct, target_validators, duration_slots from YAML params.
    """

    def apply(
        self,
        context: OperationContext,
        targets: List[str],
        params: Dict[str, Any],
    ) -> Tuple[L0Record, OperationIntent]:
        record = context.current
        if record.is_empty or not record.vote_txs:
            return record, OperationIntent(
                slot=record.slot,
                operation_name=self.operation_name,
                params=params,
                targets=[],
                seed=params.get("seed", 0),
                operation_version=self.OPERATION_VERSION,
            )

        dropout_pct = params.get("dropout_pct", 10)
        target_validators = params.get("target_validators", None)
        duration_slots = params.get("duration_slots", 100)

        target_set = set(targets)
        mutated = self._filter_vote_txs(
            record,
            lambda vt: vt.voter_identity not in target_set,
        )

        intent_params = {
            "seed": params.get("seed", 0),
            "dropout_pct": dropout_pct,
            "target_validators": target_validators,
            "duration_slots": duration_slots,
            "actual_targets": len(targets),
            "total_votes": len(record.vote_txs),
            "remaining_votes": len(mutated.vote_txs),
        }

        intent = OperationIntent(
            slot=record.slot,
            operation_name=self.operation_name,
            params=intent_params,
            targets=targets,
            seed=params.get("seed", 0),
            operation_version=self.OPERATION_VERSION,
        )
        return mutated, intent


class VoteSplit(ProtocolOperation):
    """
    v2.0: Reads split_ratio, sustained_mode, partition_duration from YAML params.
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
            return record, OperationIntent(
                slot=record.slot,
                operation_name=self.operation_name,
                params=params,
                targets=[],
                seed=params.get("seed", 0),
                operation_version=self.OPERATION_VERSION,
            )

        split_ratio = params.get("split_ratio", 0.5)
        sustained_mode = params.get("sustained_mode", False)
        partition_duration = params.get("partition_duration", 1)

        target_set = set(targets)
        alternative_hash = self._derive_alternative_hash(record.blockhash)

        def map_vote(vt: VoteTx) -> VoteTx:
            if vt.voter_identity not in target_set:
                return vt
            return self._update_vote_tx(vt, vote_hash=alternative_hash)

        mutated = self._map_vote_txs(record, map_vote)

        intent_params = {
            "seed": params.get("seed", 0),
            "split_ratio": split_ratio,
            "sustained_mode": sustained_mode,
            "partition_duration": partition_duration,
            "actual_targets": len(targets),
            "total_votes": len(record.vote_txs),
            "fork_votes": len([vt for vt in mutated.vote_txs if vt.vote_hash == alternative_hash]),
        }

        intent = OperationIntent(
            slot=record.slot,
            operation_name=self.operation_name,
            params=intent_params,
            targets=targets,
            seed=params.get("seed", 0),
            operation_version=self.OPERATION_VERSION,
        )
        return mutated, intent


import random  # Add this at the top of the file if not already present
class TransactionSurge(ProtocolOperation):
    """Transaction surge that ALSO affects votes (congestion cascade)."""

    operation_name = "TransactionSurge"
    supported_versions = ("1.0",)
    OPERATION_VERSION = "2"

    def apply(self, context, targets, params):
        record = context.current
        multiplier = params.get("multiplier", 2.0)
        vote_delay_pct = params.get("vote_delay_pct", 0.0)
        vote_drop_pct = params.get("vote_drop_pct", 0.0)

        # Normalize percentages: YAML may use 60 instead of 0.60
        if vote_delay_pct > 1.0:
            vote_delay_pct = vote_delay_pct / 100.0
        if vote_drop_pct > 1.0:
            vote_drop_pct = vote_drop_pct / 100.0

        # Step 1: Multiply tx_count
        new_tx_count = int(record.tx_count * multiplier)
        mutated = self._update_record(record, tx_count=new_tx_count)

        # Step 2: Drop votes deterministically (first N votes)
        if vote_drop_pct > 0 and mutated.vote_txs:
            num_votes = len(mutated.vote_txs)
            num_to_drop = int(num_votes * vote_drop_pct)
            if num_to_drop > 0:
                indices_to_drop = set(range(min(num_to_drop, num_votes)))
                new_votes = [vt for i, vt in enumerate(mutated.vote_txs) if i not in indices_to_drop]
                mutated = self._update_record(mutated, vote_txs=new_votes)

        # Step 3: Delay votes deterministically (next M votes)
        if vote_delay_pct > 0 and mutated.vote_txs:
            num_votes = len(mutated.vote_txs)
            num_to_delay = int(num_votes * vote_delay_pct)
            if num_to_delay > 0:
                delay_slots = params.get("delay_slots", 5)
                indices_to_delay = set(range(min(num_to_delay, num_votes)))
                new_votes = []
                for i, vt in enumerate(mutated.vote_txs):
                    if i in indices_to_delay:
                        new_votes.append(self._update_vote_tx(vt, injected_delay_slots=delay_slots))
                    else:
                        new_votes.append(vt)
                mutated = self._update_record(mutated, vote_txs=new_votes)

        intent = OperationIntent(
            slot=record.slot,
            operation_name=self.operation_name,
            params=params,
            targets=[],
            seed=params.get("seed", 0),
            operation_version=self.OPERATION_VERSION,
        )
        return mutated, intent


class VoteLatencyIncrease(ProtocolOperation):
    SLOT_TIME_MS = 400

    def apply(
        self,
        context: OperationContext,
        targets: List[str],
        params: Dict[str, Any],
    ) -> Tuple[L0Record, OperationIntent]:
        record = context.current
        if record.is_empty or not record.vote_txs:
            return record, OperationIntent(
                slot=record.slot,
                operation_name=self.operation_name,
                params=params,
                targets=[],
                seed=params.get("seed", 0),
                operation_version=self.OPERATION_VERSION,
            )

        additional_latency_ms = params.get("additional_latency_ms", 400)
        target_set = set(targets)

        def map_vote(vt: VoteTx) -> VoteTx:
            if vt.voter_identity not in target_set:
                return vt
            new_latency = vt.latency_ms + additional_latency_ms
            return self._update_vote_tx(vt, latency_ms=new_latency)

        mutated = self._map_vote_txs(record, map_vote)

        intent = OperationIntent(
            slot=record.slot,
            operation_name=self.operation_name,
            params=params,
            targets=targets,
            seed=params.get("seed", 0),
            operation_version=self.OPERATION_VERSION,
        )
        return mutated, intent


OPERATION_REGISTRY: Dict[str, Dict[str, Any]] = {
    "VoteLatencyShift": {
        "current_version": "2",
        "versions": {"1": VoteLatencyShift, "2": VoteLatencyShift},
    },
    "LeaderFailure": {
        "current_version": "2",
        "versions": {"1": LeaderFailure, "2": LeaderFailure},
    },
    "ValidatorDropout": {
        "current_version": "2",
        "versions": {"1": ValidatorDropout, "2": ValidatorDropout},
    },
    "SmallValidatorShutdown": {
        "current_version": "2",
        "versions": {"1": SmallValidatorShutdown, "2": SmallValidatorShutdown},
    },
    "MassValidatorDropout": {
        "current_version": "2",
        "versions": {"1": MassValidatorDropout, "2": MassValidatorDropout},
    },
    "VoteSplit": {
        "current_version": "2",
        "versions": {"1": VoteSplit, "2": VoteSplit},
    },
    "TransactionSurge": {
        "current_version": "2",
        "versions": {"1": TransactionSurge, "2": TransactionSurge},
    },
    "VoteLatencyIncrease": {
        "current_version": "2",
        "versions": {"1": VoteLatencyIncrease, "2": VoteLatencyIncrease},
    },
}


def create_operation(
    operation_name: str,
    scenario_id: str,
    severity: str,
    operation_version: str | None = None,
) -> ProtocolOperation:
    if operation_name not in OPERATION_REGISTRY:
        raise ValueError(
            f"Unknown operation: {operation_name}. "
            f"Available: {list(OPERATION_REGISTRY.keys())}"
        )

    registry_entry = OPERATION_REGISTRY[operation_name]
    version = operation_version or registry_entry["current_version"]

    if version not in registry_entry["versions"]:
        available = list(registry_entry["versions"].keys())
        raise ValueError(
            f"Unknown version '{version}' for operation '{operation_name}'. "
            f"Available versions: {available}"
        )

    op_class = registry_entry["versions"][version]
    return op_class(scenario_id=scenario_id, severity=severity)