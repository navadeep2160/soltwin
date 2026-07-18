"""
scenario_scheduler_v3.py — Phase-Aware Scenario Scheduler
v3.0.0 — Uses temporal templates from YAML, YAML params as source of truth.

Design:
  - YAML controls magnitude (how much)
  - Scheduler controls timing (where, when, how long)
  - Temporal template defines attack lifecycle phases
  - Each phase has: duration_pct, severity_multiplier, stage mapping
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.core.models import L0Record

from .protocol_operations_v3 import ProtocolOperation, create_operation
from .solana_constants import (
    SLOT_TIME_MS, LEADER_CONSECUTIVE_SLOTS, VOTE_THRESHOLD_DEPTH,
    SUPERMAJORITY_PCT, SWITCH_THRESHOLD_PCT, TURBINE_FANOUT,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes
# =============================================================================

@dataclass(frozen=True)
class AttackPhase:
    """A single phase in the attack temporal template."""
    name: str
    start_slot: int
    end_slot: int
    severity_multiplier: float
    expected_stage: str
    description: str = ""


@dataclass(frozen=True)
class PhaseIntent:
    """Intent for a single slot within a phase."""
    slot: int
    phase_name: str
    severity_multiplier: float
    expected_stage: str


@dataclass(frozen=True)
class ScheduledOperation:
    """Fully scheduled operation with phase context."""
    operation_name: str
    scenario_id: str
    severity: str
    phase_name: str
    phase_intent: PhaseIntent
    target_slots: List[int]
    target_validators: List[str]
    params: Dict[str, Any]
    severity_multiplier: float
    seed: int

    def create_operation(self) -> ProtocolOperation:
        return create_operation(
            operation_name=self.operation_name,
            scenario_id=self.scenario_id,
            severity=self.severity,
        )


@dataclass
class TemporalSchedule:
    """Complete schedule for a scenario run."""
    scenario_id: str
    severity: str
    template_name: str
    phases: List[AttackPhase]
    phase_intents: List[PhaseIntent]
    operations: List[ScheduledOperation]
    total_slots: int
    attack_slots: int
    recovery_slots: int
    baseline_slots: int

    def get_phase_for_slot(self, slot: int) -> Optional[AttackPhase]:
        for phase in self.phases:
            if phase.start_slot <= slot <= phase.end_slot:
                return phase
        return None

    def get_intent_for_slot(self, slot: int) -> Optional[PhaseIntent]:
        for intent in self.phase_intents:
            if intent.slot == slot:
                return intent
        return None


# =============================================================================
# Temporal Template Parser
# =============================================================================

class TemporalTemplateParser:
    """Parse temporal template from severity_profiles.yaml into attack phases."""

    @staticmethod
    def parse(template: Dict[str, Any], total_slots: int) -> List[AttackPhase]:
        """
        Parse temporal template into attack phases with exact slot boundaries.

        Args:
            template: Temporal template dict from severity_profiles.yaml
            total_slots: Total number of slots in the scenario window

        Returns:
            List of AttackPhase with computed slot ranges
        """
        phases = template.get("phases", [])
        if not phases:
            # Fallback: single peak phase covering all slots
            return [AttackPhase(
                name="peak",
                start_slot=0,
                end_slot=total_slots - 1,
                severity_multiplier=1.0,
                expected_stage="S2",
            )]

        result = []
        current_slot = 0

        for i, phase_def in enumerate(phases):
            duration_pct = phase_def.get("duration_pct", 0)
            phase_slots = int(total_slots * duration_pct / 100.0)

            # Ensure at least 1 slot per phase (except possibly last)
            if phase_slots == 0 and duration_pct > 0:
                phase_slots = 1

            # Last phase gets remaining slots
            if i == len(phases) - 1:
                phase_slots = total_slots - current_slot

            start_slot = current_slot
            end_slot = min(current_slot + phase_slots - 1, total_slots - 1)

            # Parse severity multiplier
            multiplier = TemporalTemplateParser._parse_multiplier(
                phase_def.get("severity_multiplier", 0.0)
            )

            result.append(AttackPhase(
                name=phase_def.get("name", f"phase_{i}"),
                start_slot=start_slot,
                end_slot=end_slot,
                severity_multiplier=multiplier,
                expected_stage=phase_def.get("stage", "S0"),
                description=phase_def.get("description", ""),
            ))

            current_slot = end_slot + 1
            if current_slot >= total_slots:
                break

        return result

    @staticmethod
    def _parse_multiplier(value) -> float:
        """Parse severity multiplier from template."""
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            # Handle "linear:0.0->1.0" format
            if value.startswith("linear:"):
                # For ramp templates, we'll interpolate per-slot
                return 0.5  # Placeholder, actual interpolation in scheduler
            try:
                return float(value)
            except ValueError:
                return 0.0
        return 0.0


# =============================================================================
# Scenario Scheduler v3
# =============================================================================

class ScenarioSchedulerV3:
    """
    Phase-aware scenario scheduler.

    Responsibilities:
      1. Parse temporal template from YAML
      2. Compute phase boundaries (start/end slots)
      3. Select target slots per phase (respecting duration limits)
      4. Select target validators per scenario family
      5. Build ScheduledOperation with phase context

    Does NOT:
      - Scale magnitude (YAML is source of truth)
      - Validate physics (ProtocolInvariantChecker does that)
      - Assign stages (StageEngine does that)
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.template_parser = TemporalTemplateParser()

    def schedule(
        self,
        scenario_id: str,
        severity: str,
        temporal_template: Dict[str, Any],
        severity_params: Dict[str, Any],
        records: List[L0Record],
    ) -> TemporalSchedule:
        """
        Build complete temporal schedule for a scenario.

        Args:
            scenario_id: e.g., "vote_delay", "leader_failure"
            severity: "mild", "moderate", "severe"
            temporal_template: Dict from severity_profiles.yaml temporal_templates
            severity_params: Resolved params from scenario YAML severity profile
            records: Healthy L0 records

        Returns:
            TemporalSchedule with phases, intents, and operations
        """
        all_slots = sorted([r.slot for r in records])
        total_slots = len(all_slots)
        start_slot = min(all_slots) if all_slots else 0
        end_slot = max(all_slots) if all_slots else 0

        logger.info(f"[SchedulerV3] Scheduling {scenario_id}/{severity} over {total_slots} slots ({start_slot}-{end_slot})")

        # Step 1: Parse temporal template into phases
        phases = self.template_parser.parse(temporal_template, total_slots)
        logger.info(f"[SchedulerV3]  Template '{temporal_template.get('name', 'unknown')}': {len(phases)} phases")
        for p in phases:
            logger.info(f"[SchedulerV3]    {p.name}: slots {p.start_slot}-{p.end_slot} ({p.end_slot - p.start_slot + 1} slots), mult={p.severity_multiplier:.2f}, stage={p.expected_stage}")

        # Step 2: Build per-slot phase intents
        phase_intents = []
        for slot_idx, slot in enumerate(all_slots):
            phase = self._get_phase_for_slot_idx(phases, slot_idx)
            if phase:
                # Interpolate multiplier for ramp templates
                multiplier = self._interpolate_multiplier(phase, slot_idx, phases)
                phase_intents.append(PhaseIntent(
                    slot=slot,
                    phase_name=phase.name,
                    severity_multiplier=multiplier,
                    expected_stage=phase.expected_stage,
                ))

        # Step 3: Select target validators
        target_validators = self._select_target_validators(
            scenario_id=scenario_id,
            records=records,
            params=severity_params,
        )
        logger.info(f"[SchedulerV3]  Target validators: {len(target_validators)}")

        # Step 4: Select target slots per phase
        operations = self._build_operations(
            scenario_id=scenario_id,
            severity=severity,
            phases=phases,
            all_slots=all_slots,
            target_validators=target_validators,
            params=severity_params,
        )

        # Step 5: Compute schedule statistics
        attack_slots = sum(1 for pi in phase_intents if pi.severity_multiplier > 0)
        recovery_slots = sum(1 for pi in phase_intents if pi.phase_name in ("recovery", "cooldown", "post", "ramp_down"))
        baseline_slots = sum(1 for pi in phase_intents if pi.severity_multiplier == 0)

        return TemporalSchedule(
            scenario_id=scenario_id,
            severity=severity,
            template_name=temporal_template.get("name", "unknown"),
            phases=phases,
            phase_intents=phase_intents,
            operations=operations,
            total_slots=total_slots,
            attack_slots=attack_slots,
            recovery_slots=recovery_slots,
            baseline_slots=baseline_slots,
        )

    def _get_phase_for_slot_idx(self, phases: List[AttackPhase], slot_idx: int) -> Optional[AttackPhase]:
        for phase in phases:
            if phase.start_slot <= slot_idx <= phase.end_slot:
                return phase
        return None

    def _interpolate_multiplier(self, phase: AttackPhase, slot_idx: int, all_phases: List[AttackPhase]) -> float:
        """Interpolate severity multiplier for ramp templates."""
        if phase.name in ("ramp_up",):
            phase_size = phase.end_slot - phase.start_slot + 1
            if phase_size <= 1:
                return 1.0
            progress = (slot_idx - phase.start_slot) / (phase_size - 1)
            return progress
        elif phase.name in ("ramp_down",):
            phase_size = phase.end_slot - phase.start_slot + 1
            if phase_size <= 1:
                return 0.0
            progress = (slot_idx - phase.start_slot) / (phase_size - 1)
            return 1.0 - progress
        return phase.severity_multiplier

    def _build_operations(
        self,
        scenario_id: str,
        severity: str,
        phases: List[AttackPhase],
        all_slots: List[int],
        target_validators: List[str],
        params: Dict[str, Any],
    ) -> List[ScheduledOperation]:
        """Build scheduled operations for each phase."""
        operations = []

        for phase in phases:
            if phase.severity_multiplier == 0:
                # Baseline phase — no attack
                continue

            # Get slots for this phase
            phase_slots = all_slots[phase.start_slot:phase.end_slot + 1]

            # Apply duration limit from YAML if specified
            duration_limit = params.get("duration_slots", None)
            if duration_limit and len(phase_slots) > duration_limit:
                # Randomly select duration_limit slots within phase
                phase_slots = self.rng.sample(phase_slots, duration_limit)
                phase_slots.sort()

            # Build operation params from YAML (source of truth)
            op_params = self._build_operation_params(scenario_id, params, phase)

            # Determine operation name from scenario family
            op_name = self._get_operation_name(scenario_id)

            operations.append(ScheduledOperation(
                operation_name=op_name,
                scenario_id=scenario_id,
                severity=severity,
                phase_name=phase.name,
                phase_intent=PhaseIntent(
                    slot=phase_slots[0] if phase_slots else 0,
                    phase_name=phase.name,
                    severity_multiplier=phase.severity_multiplier,
                    expected_stage=phase.expected_stage,
                ),
                target_slots=phase_slots,
                target_validators=target_validators,
                params=op_params,
                severity_multiplier=phase.severity_multiplier,
                seed=self.rng.randint(0, 2**31 - 1),
            ))

        return operations

    def _build_operation_params(self, scenario_id: str, params: Dict[str, Any], phase: AttackPhase) -> Dict[str, Any]:
        """Build operation params from YAML, applying phase multiplier only to continuous values."""
        op_params = dict(params)

        # Remove scheduler-only params
        for key in ["duration_slots", "dropout_model", "affected_regions",
                    "delay_model", "congestion_source", "partition_cause",
                    "fork_cause", "stall_cause", "skip_pattern", "dropout_cause"]:
            op_params.pop(key, None)

        # Apply phase multiplier to continuous magnitude params only
        # Never multiply discrete params like delay_slots list or failure_mode
        if phase.severity_multiplier > 0 and phase.severity_multiplier != 1.0:
            for key in ["delay_ms_base", "delay_ms_per_slot", "additional_latency_ms",
                        "tx_multiplier", "coverage_pct"]:
                if key in op_params and isinstance(op_params[key], (int, float)):
                    op_params[key] = op_params[key] * phase.severity_multiplier

        return op_params

    def _get_operation_name(self, scenario_id: str) -> str:
        """Map scenario ID to operation name."""
        mapping = {
            "vote_delay": "VoteLatencyShift",
            "leader_failure": "LeaderFailure",
            "validator_availability": "SmallValidatorShutdown",
            "transaction_congestion": "TransactionSurge",
            "fork_persistence": "VoteSplit",
            "mass_dropout": "MassValidatorDropout",
            "consensus_stall": "LeaderFailure",
            "network_partition": "VoteSplit",
        }
        return mapping.get(scenario_id, "UnknownOperation")

    def _select_target_validators(
        self,
        scenario_id: str,
        records: List[L0Record],
        params: Dict[str, Any],
    ) -> List[str]:
        """Select target validators based on scenario family and YAML params."""
        all_validators = set()
        validator_stakes: Dict[str, int] = {}

        for record in records:
            for vt in record.vote_txs:
                all_validators.add(vt.voter_identity)
                validator_stakes[vt.voter_identity] = vt.stake

        if not all_validators:
            return []

        validators = list(all_validators)
        coverage_pct = params.get("coverage_pct", 25)
        num_targets = max(1, int(len(validators) * coverage_pct / 100.0))

        if scenario_id in ("vote_delay", "transaction_congestion"):
            # Random stake-weighted selection
            return self._weighted_sample(validators, validator_stakes, num_targets)

        elif scenario_id == "validator_availability":
            # Select low-stake validators
            stake_percentile = params.get("stake_percentile", 25)
            sorted_by_stake = sorted(validators, key=lambda v: validator_stakes.get(v, 0))
            threshold_idx = max(1, int(len(sorted_by_stake) * stake_percentile / 100.0))
            low_stake = sorted_by_stake[:threshold_idx]
            num_low = max(1, int(len(low_stake) * coverage_pct / 100.0))
            return self.rng.sample(low_stake, min(num_low, len(low_stake)))

        elif scenario_id in ("fork_persistence", "network_partition"):
            # Stake-weighted split
            split_ratio = params.get("split_ratio", 0.5)
            if isinstance(split_ratio, list):
                split_ratio = split_ratio[0] if len(split_ratio) > 0 else 0.5
            return self._weighted_sample(validators, validator_stakes,
                                         int(len(validators) * split_ratio))

        elif scenario_id in ("mass_dropout", "consensus_stall", "leader_failure"):
            # Random selection
            return self.rng.sample(validators, min(num_targets, len(validators)))

        return []

    def _weighted_sample(self, validators: List[str], stakes: Dict[str, int],
                         k: int) -> List[str]:
        """Sample validators weighted by stake."""
        if k >= len(validators):
            return validators
        weights = [stakes.get(v, 1) for v in validators]
        total = sum(weights)
        if total == 0:
            return self.rng.sample(validators, k)
        probs = [w / total for w in weights]
        return self.rng.choices(validators, weights=probs, k=k)