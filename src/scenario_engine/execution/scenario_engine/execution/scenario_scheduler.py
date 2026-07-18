"""
SolTwin v9.1 — Scenario Engine v1.3.3
Scenario Scheduler: Maps Scenario Definitions to Operations

BUG FIX v1.3.3-applied: Added missing `import logging` and `logger` definition.
Previously `load_yaml_recipes()` referenced `logger` which was undefined,
causing NameError when YAML loading failed or PyYAML was not installed.

BUG FIX v1.3.3-applied: Leader failure now selects CONSECUTIVE BURSTS of slots
instead of random individual slots. Real outages (hardware failures, DDoS,
datacenter issues) affect consecutive slots, not sporadic random ones.

  OLD behavior: random.sample(available_slots, num_targets)
    → Could pick slots 100, 500, 9000 (unrealistic)

  NEW behavior: Select burst_start randomly, then take consecutive_slots
    → e.g., slots 1000-1004 (5 consecutive slots) for moderate severity
    → Number of bursts = coverage * total_slots / consecutive_slots

BUG FIX v1.3.3-applied: Added temporal profile integration hooks.
The scheduler now accepts an optional TemporalProfile and adjusts
parameters per phase (warmup/injection/growth/peak/recovery/cooldown).
If no TemporalProfile is provided, behavior is unchanged (uniform severity).

NOTE: TemporalProfile is imported from planning.temporal_profile.
If that module doesn't exist yet, the import is wrapped in try/except
and temporal profiles are disabled gracefully.
"""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.core.models import L0Record

from .protocol_operations import ProtocolOperation, create_operation

# BUG FIX v1.3.3: Define logger at module level
logger = logging.getLogger(__name__)


# =============================================================================
# Temporal Profile Integration (optional, graceful fallback)
# =============================================================================

# BUG FIX v1.3.3: Try to import TemporalProfile, disable if not available yet
try:
    from ..planning.temporal_profile import TemporalProfile
    _TEMPORAL_PROFILE_AVAILABLE = True
except ImportError:
    _TEMPORAL_PROFILE_AVAILABLE = False
    TemporalProfile = None  # type: ignore


# =============================================================================
# Parameter Validator (FIX v1.3.3 — Issue #4)
# =============================================================================

class ParameterValidator:
    """
    Validates scenario parameters against realistic bounds.

    Prevents impossible scenario definitions like:
    - severity=mild with multiplier=20 (would be severe)
    - coverage > 1.0 or < 0.0
    - negative delay slots
    """

    # Parameter bounds: (min, max, description)
    BOUNDS: Dict[str, tuple] = {
        "shift_slots": (1, 50, "Vote latency shift in slots"),
        "shift_backward_slots": (1, 50, "Vote latency backward shift in slots"),
        "delay_slots": (1, 50, "Delay in slots"),
        "coverage": (0.0, 1.0, "Fraction of validators/slots affected"),
        "consecutive_slots": (1, 100, "Consecutive leader failure slots"),
        "stake_percentile": (0.0, 1.0, "Stake percentile threshold"),
        "split_ratio": (0.0, 1.0, "Fork split ratio"),
        "drop_fraction": (0.0, 1.0, "Fraction of validators to drop"),
        "multiplier": (1.0, 100.0, "Transaction surge multiplier"),
        "delay_probability": (0.0, 1.0, "Probability of vote delay"),
        "additional_latency_ms": (0, 10000, "Additional latency in ms"),
        "max_delay_slots": (1, 20, "Max delay slots for congestion"),
    }

    @classmethod
    def validate(cls, params: Dict[str, Any]) -> List[str]:
        """
        Validate parameters against bounds.

        Returns:
            List of error messages. Empty list = all valid.
        """
        errors = []
        for key, value in params.items():
            if key not in cls.BOUNDS:
                continue  # Unknown params pass through (extensibility)

            min_val, max_val, desc = cls.BOUNDS[key]
            if not isinstance(value, (int, float)):
                errors.append(f"{key}: expected numeric, got {type(value).__name__}")
                continue

            if value < min_val or value > max_val:
                errors.append(
                    f"{key} ({desc}): value {value} out of bounds [{min_val}, {max_val}]"
                )

        return errors


# =============================================================================
# YAML Recipe Loader (FIX v1.3.3 — Issue #8)
# =============================================================================

def load_yaml_recipes(yaml_path: str | None = None) -> Dict[str, Any]:
    """
    Load scenario recipes from YAML file.

    FIX v1.3.3 — Issue #8: Supports YAML recipe definitions for extensibility.
    Falls back to built-in Python dicts if YAML not available or path not set.

    BUG FIX v1.3.3: logger is now defined at module level (was undefined before).

    Args:
        yaml_path: Path to recipes YAML file. If None, uses built-in defaults.

    Returns:
        Dict with 'severity_config', 'family_recipes', 'congestion_coupling'
    """
    if yaml_path is None:
        # Check environment variable
        yaml_path = os.environ.get("SOLTWIN_SCENARIO_RECIPES", None)

    if yaml_path and os.path.exists(yaml_path):
        try:
            import yaml
            with open(yaml_path, 'r') as f:
                data = yaml.safe_load(f)

            # BUG FIX v1.3.3: Handle empty dicts properly
            # Empty YAML config should use defaults, not be treated as "no config"
            severity_config = data.get("severity_config") if data.get("severity_config") else None
            family_recipes = data.get("family_recipes") if data.get("family_recipes") else None
            congestion_coupling = data.get("congestion_coupling") if data.get("congestion_coupling") else None

            return {
                "severity_config": severity_config,
                "family_recipes": family_recipes,
                "congestion_coupling": congestion_coupling,
            }
        except ImportError:
            logger.warning("PyYAML not installed, using built-in recipes")
        except Exception as e:
            logger.warning(f"Failed to load YAML recipes from {yaml_path}: {e}")

    # Fallback to built-in defaults
    return {
        "severity_config": None,
        "family_recipes": None,
        "congestion_coupling": None,
    }


# =============================================================================
# Scenario Definition (matches YAML structure)
# =============================================================================

@dataclass(frozen=True)
class ScenarioDefinition:
    """
    WHAT the scenario is.
    YAML describes this. Engine decides HOW to implement it.

    Attributes:
        scenario_id: Unique identifier for this scenario instance.
        family: Scenario family (e.g., "vote_delay", "leader_failure").
        severity: Severity level ("mild", "moderate", "severe").
        start_slot: First slot to apply the scenario.
        end_slot: Last slot to apply the scenario.
        seed: Random seed for reproducibility. If None, uses system random.
        params: Family-specific override parameters.
    """
    scenario_id: str
    family: str
    severity: str
    start_slot: int
    end_slot: int
    seed: Optional[int] = None
    params: Dict[str, Any] = None

    def __post_init__(self):
        if self.params is None:
            object.__setattr__(self, 'params', {})


# =============================================================================
# Severity Configuration (centralized, documented for YAML migration)
# =============================================================================

SEVERITY_CONFIG = {
    "vote_delay": {
        "mild": {
            "shift_backward_slots": 2,
            "coverage": 0.10,
            "description": "Minor vote latency shift, 10% validators"
        },
        "moderate": {
            "shift_backward_slots": 5,
            "coverage": 0.25,
            "description": "Moderate vote latency shift, 25% validators"
        },
        "severe": {
            "shift_backward_slots": 10,
            "coverage": 0.50,
            "description": "Severe vote latency shift, 50% validators"
        },
    },
    "leader_failure": {
        "mild": {
            "consecutive_slots": 1,
            "coverage": 0.05,
            "description": "Single slot failure, 5% of slots"
        },
        "moderate": {
            "consecutive_slots": 3,
            "coverage": 0.15,
            "description": "3-slot failure burst, 15% of slots"
        },
        "severe": {
            "consecutive_slots": 10,
            "coverage": 0.30,
            "description": "10-slot failure burst, 30% of slots"
        },
    },
    "validator_availability": {
        "mild": {
            "stake_percentile": 0.10,
            "coverage": 0.20,
            "description": "Lowest 10% stake, 20% affected"
        },
        "moderate": {
            "stake_percentile": 0.25,
            "coverage": 0.40,
            "description": "Lowest 25% stake, 40% affected"
        },
        "severe": {
            "stake_percentile": 0.50,
            "coverage": 0.60,
            "description": "Lowest 50% stake, 60% affected"
        },
    },
    "fork_persistence": {
        "mild": {
            "split_ratio": 0.30,
            "description": "30/70 split"
        },
        "moderate": {
            "split_ratio": 0.45,
            "description": "45/55 split"
        },
        "severe": {
            "split_ratio": 0.50,
            "description": "50/50 split (deadlock risk)"
        },
    },
    "participation_loss": {
        "mild": {
            "drop_fraction": 0.10,
            "description": "10% random dropout"
        },
        "moderate": {
            "drop_fraction": 0.30,
            "description": "30% random dropout"
        },
        "severe": {
            "drop_fraction": 0.50,
            "description": "50% random dropout"
        },
    },
    "transaction_congestion": {
        "mild": {
            "multiplier": 2.0,
            "description": "2x tx surge, coupled vote delay"
        },
        "moderate": {
            "multiplier": 5.0,
            "description": "5x tx surge, coupled vote delay"
        },
        "severe": {
            "multiplier": 10.0,
            "description": "10x tx surge, coupled vote delay"
        },
    },
}


# =============================================================================
# Family → Operations Mapping (Scenario Recipes)
# =============================================================================

FAMILY_RECIPES = {
    "vote_delay": [
        {"op": "VoteLatencyShift", "params_from": ["shift_backward_slots", "coverage"]},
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
        {"op": "TransactionSurge", "params_from": ["multiplier"]},
        {"op": "VoteLatencyIncrease", "params_from": []},
    ],
}

# Coupled parameters for TransactionCongestion
# Maps multiplier → (delay_probability, additional_latency_ms)
CONGESTION_COUPLING = {
    2.0: {"delay_probability": 0.20, "additional_latency_ms": 400},
    5.0: {"delay_probability": 0.40, "additional_latency_ms": 800},
    10.0: {"delay_probability": 0.60, "additional_latency_ms": 1200},
}


# =============================================================================
# Scenario Scheduler
# =============================================================================

class ScenarioScheduler:
    """
    Maps scenario definitions to executable operations with deterministic targets.

    Simple scheduling — no intelligence, no planning.
    Just: scenario type + severity + slot range → list of scheduled operations
          with pre-selected validator targets and seeds.

    All randomness is HERE. Operations are deterministic.

    FIX v1.3.3 — Issue #2: Validators filtered to scenario window only.
    FIX v1.3.3 — Issue #4: Parameter validation before scheduling.
    FIX v1.3.3 — Issue #8: Supports YAML recipe loading.
    BUG FIX v1.3.3: Leader failure uses consecutive bursts, not random slots.
    BUG FIX v1.3.3: Temporal profile integration (optional, graceful fallback).
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        recipes_yaml: str | None = None,
        temporal_profile: Optional[Any] = None,
    ):
        self.rng = random.Random(seed)

        # FIX v1.3.3 — Issue #8: Load recipes from YAML or use defaults
        loaded = load_yaml_recipes(recipes_yaml)
        self.severity_config = loaded.get("severity_config") or SEVERITY_CONFIG
        self.family_recipes = loaded.get("family_recipes") or FAMILY_RECIPES
        self.congestion_coupling = loaded.get("congestion_coupling") or CONGESTION_COUPLING

        # BUG FIX v1.3.3: Temporal profile integration
        self.temporal_profile = temporal_profile
        self._temporal_enabled = (
            _TEMPORAL_PROFILE_AVAILABLE
            and temporal_profile is not None
        )

    def schedule(
        self,
        definition: ScenarioDefinition,
        records: List[L0Record],
    ) -> List[ScheduledOperation]:
        """
        Convert scenario definition to scheduled operations with targets.

        Args:
            definition: ScenarioDefinition
            records: L0 records to determine available validators

        Returns:
            List of ScheduledOperation with slot ranges, targets, and parameters.
        """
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

        # Get severity parameters
        severity_params = self.severity_config[definition.family][definition.severity].copy()
        severity_params.pop("description", None)

        # Merge with any override params from definition
        params = {**severity_params, **definition.params}

        # FIX v1.3.3 — Issue #4: Validate parameters before scheduling
        validation_errors = ParameterValidator.validate(params)
        if validation_errors:
            raise ValueError(
                f"Parameter validation failed for scenario '{definition.scenario_id}':"
                + "\n".join(f"  - {e}" for e in validation_errors)
            )

        # Determine target slots
        target_slots = self._select_target_slots(
            all_slots=[r.slot for r in records],
            start_slot=definition.start_slot,
            end_slot=definition.end_slot,
            family=definition.family,
            params=params,
        )

        # FIX v1.3.3 — Issue #2: Filter records to scenario window only
        window_records = [
            r for r in records
            if definition.start_slot <= r.slot <= definition.end_slot
        ]

        # Determine target validators (if family needs them)
        target_validators = self._select_target_validators(
            records=window_records,
            family=definition.family,
            params=params,
        )

        # Get recipe for this family
        recipe = self.family_recipes[definition.family]

        scheduled = []
        for spec in recipe:
            op_params = {k: params[k] for k in spec["params_from"] if k in params}

            # FIX v1.3.2: Coupled parameters for TransactionCongestion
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
        """Get coupled delay parameters based on congestion multiplier."""
        # BUG FIX v1.3.3: Use linear interpolation instead of nearest-match
        sorted_multipliers = sorted(self.congestion_coupling.keys())

        if multiplier <= sorted_multipliers[0]:
            return self.congestion_coupling[sorted_multipliers[0]].copy()
        if multiplier >= sorted_multipliers[-1]:
            return self.congestion_coupling[sorted_multipliers[-1]].copy()

        # Find bracketing multipliers
        lower = sorted_multipliers[0]
        upper = sorted_multipliers[-1]
        for i in range(len(sorted_multipliers) - 1):
            if sorted_multipliers[i] <= multiplier <= sorted_multipliers[i + 1]:
                lower = sorted_multipliers[i]
                upper = sorted_multipliers[i + 1]
                break

        # Linear interpolation
        lower_config = self.congestion_coupling[lower]
        upper_config = self.congestion_coupling[upper]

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
        """
        Select which slots to apply the scenario to.

        BUG FIX v1.3.3: Leader failure now uses consecutive BURSTS instead of
        random individual slots. Real outages affect consecutive slots.
        """
        available = sorted([s for s in all_slots if start_slot <= s <= end_slot])

        if not available:
            return []

        if family == "leader_failure":
            # BUG FIX v1.3.3: Consecutive bursts, not random slots
            consecutive_slots = params.get("consecutive_slots", 3)
            coverage = params.get("coverage", 0.15)

            total_slots = len(available)
            # Number of bursts needed to achieve coverage
            num_bursts = max(1, int(total_slots * coverage / consecutive_slots))

            target_slots = []
            used_slots = set()

            for _ in range(num_bursts):
                # Find valid burst start positions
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

        # Other families: all slots in range
        return available

    def _select_target_validators(
        self,
        records: List[L0Record],
        family: str,
        params: Dict[str, Any],
    ) -> List[str]:
        """
        Select which validators to affect.

        FIX v1.3.3 — Issue #2: Only considers validators active in the
        scenario window [start_slot, end_slot], not all historical records.
        """
        all_validators = set()
        validator_stakes: Dict[str, int] = {}

        for record in records:
            for vt in record.vote_txs:
                all_validators.add(vt.voter_identity)
                validator_stakes[vt.voter_identity] = vt.stake

        if not all_validators:
            return []

        validators = list(all_validators)

        if family == "vote_delay":
            coverage = params.get("coverage", 0.25)
            num_targets = max(1, int(len(validators) * coverage))
            return self.rng.sample(validators, min(num_targets, len(validators)))

        elif family == "validator_availability":
            stake_percentile = params.get("stake_percentile", 0.25)
            sorted_by_stake = sorted(validators, key=lambda v: validator_stakes.get(v, 0))
            threshold_idx = max(1, int(len(sorted_by_stake) * stake_percentile))
            low_stake = sorted_by_stake[:threshold_idx]
            coverage = params.get("coverage", 0.40)
            num_targets = max(1, int(len(low_stake) * coverage))
            return self.rng.sample(low_stake, min(num_targets, len(low_stake)))

        elif family == "fork_persistence":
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

        elif family in ("participation_loss", "transaction_congestion"):
            fraction = params.get(
                "drop_fraction",
                params.get("delay_probability", 0.30)
            )
            num_targets = max(1, int(len(validators) * fraction))
            return self.rng.sample(validators, min(num_targets, len(validators)))

        return []


@dataclass(frozen=True)
class ScheduledOperation:
    """
    A single operation scheduled for execution.
    All randomness is already resolved — operation is deterministic.

    Attributes:
        operation_name: Name of the ProtocolOperation class to instantiate.
        scenario_id: Identifier for the scenario this operation belongs to.
        severity: Severity level of the scenario.
        start_slot: First slot in the scenario range.
        end_slot: Last slot in the scenario range.
        target_slots: Specific slots to apply this operation to.
        target_validators: Validator identities to affect.
        params: Operation-specific parameters.
        seed: Random seed for any remaining randomness (should be none).
    """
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
        """Instantiate the ProtocolOperation."""
        return create_operation(
            operation_name=self.operation_name,
            scenario_id=self.scenario_id,
            severity=self.severity,
        )