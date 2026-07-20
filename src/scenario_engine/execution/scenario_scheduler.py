"""
SolTwin v9.1 — Scenario Scheduler v2.0
YAML-aware severity params, 9 scenario families, sustained attacks.
"""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.core.models import L0Record

from .protocol_operations import ProtocolOperation, create_operation

logger = logging.getLogger(__name__)

try:
    from ..planning.temporal_profile import TemporalProfile
    _TEMPORAL_PROFILE_AVAILABLE = True
except ImportError:
    _TEMPORAL_PROFILE_AVAILABLE = False
    TemporalProfile = None


class ParameterValidator:
    BOUNDS: Dict[str, tuple] = {
        "shift_slots": (1, 50, "Vote latency shift"),
        "shift_backward_slots": (1, 50, "Vote latency backward shift"),
        "coverage": (0.0, 1.0, "Fraction affected"),
        "coverage_pct": (0, 100, "Percentage affected"),
        "consecutive_slots": (1, 100, "Consecutive leader failure slots"),
        "stake_percentile": (0.0, 1.0, "Stake percentile"),
        "split_ratio": (0.0, 1.0, "Fork split ratio"),
        "drop_fraction": (0.0, 1.0, "Fraction to drop"),
        "dropout_pct": (0, 100, "Percentage to drop"),
        "multiplier": (1.0, 100.0, "Tx surge multiplier"),
        "delay_probability": (0.0, 1.0, "Delay probability"),
        "additional_latency_ms": (0, 10000, "Additional latency ms"),
        "duration_slots": (1, 10000, "Attack duration"),
        "target_validators": (1, 10000, "Target validator count"),
        "partition_duration": (1, 10000, "Partition duration"),
    }

    @classmethod
    def validate(cls, params: Dict[str, Any]) -> List[str]:
        errors = []
        for key, value in params.items():
            if key not in cls.BOUNDS:
                continue
            min_val, max_val, desc = cls.BOUNDS[key]
            
            # Handle lists: validate each element
            if isinstance(value, list):
                for i, v in enumerate(value):
                    if not isinstance(v, (int, float)):
                        errors.append(f"{key}[{i}]: expected numeric, got {type(v).__name__}")
                        continue
                    if v < min_val or v > max_val:
                        errors.append(f"{key}[{i}] ({desc}): {v} out of bounds [{min_val}, {max_val}]")
                continue
            
            if not isinstance(value, (int, float)):
                errors.append(f"{key}: expected numeric, got {type(value).__name__}")
                continue
            if value < min_val or value > max_val:
                errors.append(f"{key} ({desc}): {value} out of bounds [{min_val}, {max_val}]")
        return errors


@dataclass(frozen=True)
class ScenarioDefinition:
    scenario_id: str
    family: str
    severity: str
    start_slot: int
    end_slot: int
    seed: Optional[int] = None
    params: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.params is None:
            object.__setattr__(self, 'params', {})


@dataclass(frozen=True)
class ScheduledOperation:
    operation_name: str
    scenario_id: str
    severity: str
    start_slot: int
    end_slot: int
    target_slots: List[int]
    target_validators: List[str]
    params: Dict[str, Any]
    seed: int

    def create_operation(self) -> ProtocolOperation:
        return create_operation(
            operation_name=self.operation_name,
            scenario_id=self.scenario_id,
            severity=self.severity,
        )


class ScenarioScheduler:
    # v2.0: 9 scenario families
    FAMILY_RECIPES = {
        "vote_delay": [
            {"op": "VoteLatencyShift", "params_from": ["delay_slots", "coverage_pct", "duration_slots"]},
        ],
        "leader_failure": [
            {"op": "LeaderFailure", "params_from": []},
        ],
        "validator_availability": [
            {"op": "SmallValidatorShutdown", "params_from": ["stake_percentile", "coverage"]},
        ],
        "fork_persistence": [
            {"op": "VoteSplit", "params_from": ["split_ratio"]},
        ],
        "participation_loss": [
            {"op": "MassValidatorDropout", "params_from": ["drop_fraction"]},
        ],
        "transaction_congestion": [
            {"op": "TransactionSurge", "params_from": ["tx_multiplier", "vote_delay_pct", "vote_drop_pct", "delay_slots"]},
        ],
        # NEW v2.0: S3/S4 scenarios
        "consensus_stall": [
            {"op": "LeaderFailure", "params_from": ["failure_mode", "coverage_pct", "consecutive_slots", "duration_slots"]},
        ],
        "network_partition": [
            {"op": "VoteSplit", "params_from": ["split_ratio", "sustained_mode", "partition_duration"]},
        ],
        "mass_dropout": [
            {"op": "MassValidatorDropout", "params_from": ["dropout_pct", "target_validators", "duration_slots"]},
        ],
    }

    # v2.0: Default severity configs (used if YAML doesn't provide)
    DEFAULT_SEVERITY_CONFIG = {
        "vote_delay": {
            "mild": {"delay_slots": 2, "coverage_pct": 10, "duration_slots": 200},
            "moderate": {"delay_slots": 5, "coverage_pct": 25, "duration_slots": 500},
            "severe": {"delay_slots": 10, "coverage_pct": 50, "duration_slots": 1000},
        },
        "leader_failure": {
            "mild": {"consecutive_slots": 1, "coverage": 0.05},
            "moderate": {"consecutive_slots": 3, "coverage": 0.15},
            "severe": {"consecutive_slots": 10, "coverage": 0.30},
        },
        "validator_availability": {
            "mild": {"stake_percentile": 0.10, "coverage": 0.20},
            "moderate": {"stake_percentile": 0.25, "coverage": 0.40},
            "severe": {"stake_percentile": 0.50, "coverage": 0.60},
        },
        "fork_persistence": {
            "mild": {"split_ratio": 0.30, "duration_slots": 10},
            "moderate": {"split_ratio": 0.45, "duration_slots": 50},
            "severe": {"split_ratio": 0.50, "duration_slots": 100},
        },
        "participation_loss": {
            "mild": {"drop_fraction": 0.10},
            "moderate": {"drop_fraction": 0.30},
            "severe": {"drop_fraction": 0.50},
        },
        "transaction_congestion": {
            "mild": {"tx_multiplier": 2.0, "vote_delay_pct": 0.20, "vote_drop_pct": 0.05, "delay_slots": 2},
            "moderate": {"tx_multiplier": 5.0, "vote_delay_pct": 0.40, "vote_drop_pct": 0.15, "delay_slots": 5},
            "severe": {"tx_multiplier": 10.0, "vote_delay_pct": 0.60, "vote_drop_pct": 0.30, "delay_slots": 10},
        },
        # NEW v2.0
        "consensus_stall": {
            "mild": {"failure_mode": "consecutive", "coverage_pct": 10, "consecutive_slots": 3, "duration_slots": 200},
            "moderate": {"failure_mode": "consecutive", "coverage_pct": 25, "consecutive_slots": 6, "duration_slots": 500},
            "severe": {"failure_mode": "consecutive", "coverage_pct": 50, "consecutive_slots": 12, "duration_slots": 1000},
        },
        "network_partition": {
            "mild": {"split_ratio": 0.65, "sustained_mode": True, "partition_duration": 25},
            "moderate": {"split_ratio": 0.75, "sustained_mode": True, "partition_duration": 60},
            "severe": {"split_ratio": 0.85, "sustained_mode": True, "partition_duration": 120},
        },
        "mass_dropout": {
            "mild": {"dropout_pct": 30, "target_validators": 200, "duration_slots": 200},
            "moderate": {"dropout_pct": 50, "target_validators": 350, "duration_slots": 500},
            "severe": {"dropout_pct": 70, "target_validators": 500, "duration_slots": 1000},
        },
    }

    CONGESTION_COUPLING = {
        2.0: {"delay_probability": 0.20, "additional_latency_ms": 400},
        5.0: {"delay_probability": 0.40, "additional_latency_ms": 800},
        10.0: {"delay_probability": 0.60, "additional_latency_ms": 1200},
    }

    def __init__(
        self,
        seed: Optional[int] = None,
        severity_config: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
        temporal_profile: Optional[Any] = None,
    ):
        self.rng = random.Random(seed)
        self.severity_config = severity_config or self.DEFAULT_SEVERITY_CONFIG
        self.temporal_profile = temporal_profile
        self._temporal_enabled = (
            _TEMPORAL_PROFILE_AVAILABLE
            and temporal_profile is not None
        )

    def _resolve_list_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Resolve list parameters to single values by random selection.
        
        YAML configs may specify distributions as lists (e.g., delay_slots: [1, 2]).
        This picks one value from each list using the scheduler's RNG.
        """
        resolved = {}
        for key, value in params.items():
            if isinstance(value, list) and len(value) > 0:
                # Pick random value from list
                resolved[key] = self.rng.choice(value)
            else:
                resolved[key] = value
        return resolved

    def schedule(
        self,
        definition: ScenarioDefinition,
        records: List[L0Record],
    ) -> List[ScheduledOperation]:
        if definition.family not in self.severity_config:
            raise ValueError(
                f"Unknown family: {definition.family}. "
                f"Available: {list(self.severity_config.keys())}"
            )

        if definition.severity not in self.severity_config[definition.family]:
            raise ValueError(
                f"Unknown severity '{definition.severity}' for family '{definition.family}'. "
                f"Available: {list(self.severity_config[definition.family].keys())}"
            )

        severity_params = self.severity_config[definition.family][definition.severity].copy()
        params = {**severity_params, **definition.params}

        # Resolve list params to single values BEFORE validation
        params = self._resolve_list_params(params)

        # Convert percentage-based params to fractions for validator
        if "stake_percentile" in params and params["stake_percentile"] > 1.0:
            params["stake_percentile"] = params["stake_percentile"] / 100.0
        if "coverage_pct" in params and params["coverage_pct"] > 1.0:
            params["coverage_pct"] = params["coverage_pct"] / 100.0

        validation_errors = ParameterValidator.validate(params)
        if validation_errors:
            raise ValueError(
                f"Parameter validation failed for '{definition.scenario_id}':"
                + "\n".join(f"  - {e}" for e in validation_errors)
            )

        target_slots = self._select_target_slots(
            all_slots=[r.slot for r in records],
            start_slot=definition.start_slot,
            end_slot=definition.end_slot,
            family=definition.family,
            params=params,
        )

        window_records = [
            r for r in records
            if definition.start_slot <= r.slot <= definition.end_slot
        ]

        target_validators = self._select_target_validators(
            records=window_records,
            family=definition.family,
            params=params,
        )

        recipe = self.FAMILY_RECIPES[definition.family]

        scheduled = []
        for spec in recipe:
            op_params = {k: params[k] for k in spec["params_from"] if k in params}

            if definition.family == "transaction_congestion" and spec["op"] == "VoteLatencyIncrease":
                multiplier = params.get("multiplier", 2.0)
                coupled = self._get_congestion_coupling(multiplier)
                op_params.update(coupled)

            scheduled.append(ScheduledOperation(
                operation_name=spec["op"],
                scenario_id=definition.scenario_id,
                severity=definition.severity,
                start_slot=definition.start_slot,
                end_slot=definition.end_slot,
                target_slots=target_slots,
                target_validators=target_validators,
                params=op_params,
                seed=self.rng.randint(0, 2**31 - 1),
            ))

        return scheduled

    def _get_congestion_coupling(self, multiplier: float) -> Dict[str, Any]:
        sorted_multipliers = sorted(self.CONGESTION_COUPLING.keys())

        if multiplier <= sorted_multipliers[0]:
            return self.CONGESTION_COUPLING[sorted_multipliers[0]].copy()
        if multiplier >= sorted_multipliers[-1]:
            return self.CONGESTION_COUPLING[sorted_multipliers[-1]].copy()

        lower = sorted_multipliers[0]
        upper = sorted_multipliers[-1]
        for i in range(len(sorted_multipliers) - 1):
            if sorted_multipliers[i] <= multiplier <= sorted_multipliers[i + 1]:
                lower = sorted_multipliers[i]
                upper = sorted_multipliers[i + 1]
                break

        lower_config = self.CONGESTION_COUPLING[lower]
        upper_config = self.CONGESTION_COUPLING[upper]

        if lower == upper:
            return lower_config.copy()

        t = (multiplier - lower) / (upper - lower)
        return {
            "delay_probability": (
                lower_config["delay_probability"] * (1 - t)
                + upper_config["delay_probability"] * t
            ),
            "additional_latency_ms": int(
                lower_config["additional_latency_ms"] * (1 - t)
                + upper_config["additional_latency_ms"] * t
            ),
        }

    def _select_target_slots(
        self,
        all_slots: List[int],
        start_slot: int,
        end_slot: int,
        family: str,
        params: Dict[str, Any],
    ) -> List[int]:
        available = sorted([s for s in all_slots if start_slot <= s <= end_slot])

        if not available:
            return []

        if family in ("leader_failure", "consensus_stall"):
            consecutive_slots = params.get("consecutive_slots", 3)
            coverage = params.get("coverage", params.get("coverage_pct", 15) / 100.0)

            total_slots = len(available)
            num_bursts = max(1, int(total_slots * coverage / consecutive_slots))

            target_slots = []
            used_slots = set()

            for _ in range(num_bursts):
                valid_starts = [
                    i for i in range(len(available))
                    if available[i] not in used_slots
                    and all(
                        available[i + j] not in used_slots
                        for j in range(consecutive_slots)
                        if i + j < len(available)
                    )
                ]

                if not valid_starts:
                    break

                start_idx = self.rng.choice(valid_starts)
                burst = [
                    available[start_idx + j]
                    for j in range(consecutive_slots)
                    if start_idx + j < len(available)
                ]
                target_slots.extend(burst)
                used_slots.update(burst)

            return sorted(target_slots)

        elif family == "network_partition":
            partition_duration = params.get("partition_duration", 60)
            if len(available) <= partition_duration:
                return available
            max_start = len(available) - partition_duration
            start_idx = self.rng.randint(0, max(0, max_start))
            return available[start_idx:start_idx + partition_duration]

        elif family == "mass_dropout":
            duration_slots = params.get("duration_slots", 500)
            if len(available) <= duration_slots:
                return available
            max_start = len(available) - duration_slots
            start_idx = self.rng.randint(0, max(0, max_start))
            return available[start_idx:start_idx + duration_slots]

        return available

    def _select_target_validators(
        self,
        records: List[L0Record],
        family: str,
        params: Dict[str, Any],
    ) -> List[str]:
        all_validators = set()
        validator_stakes: Dict[str, int] = {}

        for record in records:
            for vt in record.vote_txs:
                all_validators.add(vt.voter_identity)
                validator_stakes[vt.voter_identity] = vt.stake

        if not all_validators:
            return []

        validators = list(all_validators)

        if family in ("vote_delay", "transaction_congestion"):
            coverage = params.get("coverage", 0.25)
            num_targets = max(1, int(len(validators) * coverage))
            return self.rng.sample(validators, min(num_targets, len(validators)))

        elif family == "validator_availability":
            stake_percentile = params.get("stake_percentile", 0.25)
            # Convert percentage to fraction if > 1.0
            if stake_percentile > 1.0:
                stake_percentile = stake_percentile / 100.0
            sorted_by_stake = sorted(validators, key=lambda v: validator_stakes.get(v, 0))
            threshold_idx = max(1, int(len(sorted_by_stake) * stake_percentile))
            low_stake = sorted_by_stake[:threshold_idx]
            coverage = params.get("coverage", 0.40)
            num_targets = max(1, int(len(low_stake) * coverage))
            return self.rng.sample(low_stake, min(num_targets, len(low_stake)))

        elif family in ("fork_persistence", "network_partition"):
            split_ratio = params.get("split_ratio", 0.45)
            sorted_by_stake = sorted(
                validators, key=lambda v: validator_stakes.get(v, 0), reverse=True
            )
            total_stake = sum(validator_stakes.get(v, 0) for v in validators)
            target_stake = total_stake * split_ratio

            accumulated = 0
            alternative_voters = []
            for v in sorted_by_stake:
                if accumulated >= target_stake:
                    break
                alternative_voters.append(v)
                accumulated += validator_stakes.get(v, 0)

            return alternative_voters

        elif family in ("participation_loss", "mass_dropout"):
            if "target_validators" in params and params["target_validators"]:
                num_targets = min(params["target_validators"], len(validators))
                return self.rng.sample(validators, num_targets)
            fraction = params.get("drop_fraction", params.get("dropout_pct", 30) / 100.0)
            num_targets = max(1, int(len(validators) * fraction))
            return self.rng.sample(validators, min(num_targets, len(validators)))

        return []


######################################################################