"""Scenario Engine temporal profile.

Defines severity curves across scenario phases. Each curve maps a phase
to a severity multiplier [0.0, 1.0].

The temporal profile answers: "At any given slot, how intense should the
mutation be?" It does NOT decide which validators are affected or which
fields mutate --- that's the planner's job.

Phase Model (7 phases):
    WARMUP    → baseline, no mutation (0%)
    INJECTION → scenario begins (30%)
    GROWTH    → severity ramps up (70%)
    PEAK      → maximum severity (100%)
    RECOVERY  → severity decreases (50%)
    COOLDOWN  → return to baseline (10%)
    POST      → scenario complete (0%)

Slot Timing (Solana-specific):
    - Slot duration: ~400ms (64 ticks @ 6.25ms/tick)
    - Leader window: 4 consecutive slots (~1.6s)
    - Blockhash expiry: 151 slots (~60s)
    - Confirmation: processed ~0.4s, confirmed ~1-2s, finalized ~13s (32 slots)
    - Post-Alpenglow (Q3-Q4 2026): 100-150ms finality, 400ms slot retained

References:
    - Scenario Engine v1.3 Spec: Section 6 (Temporal Evolution)
    - Solana slot timing: 400ms/slot, 64 ticks/slot
    - Alpenglow: SIMD-0326, SIMD-0384 (Anza, 2026)
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from enum import Enum, auto
from math import inf
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from ..version import SCHEMA_VERSION


# ---------------------------------------------------------------------------
# Phase Enum (typed, not strings)
# ---------------------------------------------------------------------------

class Phase(Enum):
    """Named phases of scenario temporal evolution.

    Each phase has a default severity multiplier. The actual
    severity at any slot is computed by the curve function.

    Ordered chronologically: WARMUP → INJECTION → GROWTH → PEAK
    → RECOVERY → COOLDOWN → POST
    """
    WARMUP = ("warmup", 0.0)
    INJECTION = ("injection", 0.3)
    GROWTH = ("growth", 0.7)
    PEAK = ("peak", 1.0)
    RECOVERY = ("recovery", 0.5)
    COOLDOWN = ("cooldown", 0.1)
    POST = ("post", 0.0)

    def __init__(self, label: str, default_multiplier: float):
        self.label = label
        self.default_multiplier = default_multiplier

    @classmethod
    def from_label(cls, label: str) -> Phase:
        """Lookup phase by string label."""
        for phase in cls:
            if phase.label == label:
                return phase
        raise ValueError(
            f"Unknown phase label: {label!r}. "
            f"Valid: {[p.label for p in cls]}"
        )

    @classmethod
    def ordered(cls) -> Tuple[Phase, ...]:
        """Return phases in chronological order."""
        return (
            cls.WARMUP,
            cls.INJECTION,
            cls.GROWTH,
            cls.PEAK,
            cls.RECOVERY,
            cls.COOLDOWN,
            cls.POST,
        )

    @property
    def next_phase(self) -> Optional[Phase]:
        """Get the next phase in chronological order."""
        ordered = self.ordered()
        idx = ordered.index(self)
        return ordered[idx + 1] if idx + 1 < len(ordered) else None

    @property
    def prev_phase(self) -> Optional[Phase]:
        """Get the previous phase in chronological order."""
        ordered = self.ordered()
        idx = ordered.index(self)
        return ordered[idx - 1] if idx > 0 else None


# ---------------------------------------------------------------------------
# InterpolationMode Enum
# ---------------------------------------------------------------------------

class InterpolationMode(Enum):
    """How severity transitions between phase boundaries."""
    STEP = "step"           # Instant jump at phase boundary
    LINEAR = "linear"       # Linear interpolation between phases
    EASE_IN = "ease_in"     # Quadratic ease-in (slow start, fast end)
    EASE_OUT = "ease_out"   # Quadratic ease-out (fast start, slow end)
    EASE_IN_OUT = "ease_in_out"  # Smooth S-curve
    EXPONENTIAL = "exponential"  # Exponential growth/decay


# ---------------------------------------------------------------------------
# PhaseCurve (pure data, no behavior)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class PhaseCurve:
    """Severity curve definition for a single phase.

    Pure data — interpolation and evaluation happen in TemporalProfile.

    Attributes:
        phase: The phase this curve applies to
        start_multiplier: Severity at phase start [0.0, 1.0]
        end_multiplier: Severity at phase end [0.0, 1.0]
        interpolation: How to transition between start and end
        duration_slots: How many slots this phase lasts
    """
    phase: Phase
    start_multiplier: float = 0.0
    end_multiplier: float = 0.0
    interpolation: InterpolationMode = InterpolationMode.LINEAR
    duration_slots: int = 100

    def __post_init__(self):
        """Validate multiplier ranges and phase-specific constraints."""
        for name, value in [
            ("start_multiplier", self.start_multiplier),
            ("end_multiplier", self.end_multiplier),
        ]:
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{name} must be in [0.0, 1.0], got {value}"
                )

        # FIX P0: Phase.POST is a sentinel phase (extends to infinity),
        # so duration_slots=0 is valid and expected in standard templates.
        if self.duration_slots < 0:
            raise ValueError(
                f"duration_slots must be >= 0, got {self.duration_slots}"
            )
        if self.duration_slots == 0 and self.phase != Phase.POST:
            raise ValueError(
                f"duration_slots=0 is only valid for Phase.POST, got {self.phase.label}"
            )

        # FIX P6: Validate monotonicity constraints per phase
        self._validate_monotonicity()

    def _validate_monotonicity(self) -> None:
        """Enforce phase-specific monotonicity constraints.

        Growth must increase, Recovery must decrease, Peak must remain
        constant, Warmup must stay at zero.
        """
        start, end = self.start_multiplier, self.end_multiplier

        if self.phase == Phase.WARMUP:
            if start != 0.0 or end != 0.0:
                raise ValueError(
                    f"WARMUP phase must have start=end=0.0, got start={start}, end={end}"
                )

        elif self.phase == Phase.PEAK:
            if end < start:
                raise ValueError(
                    f"PEAK phase must not decrease, got start={start}, end={end}"
                )

        elif self.phase == Phase.GROWTH:
            if end < start:
                raise ValueError(
                    f"GROWTH phase must have end >= start, got start={start}, end={end}"
                )

        elif self.phase == Phase.RECOVERY:
            if end > start:
                raise ValueError(
                    f"RECOVERY phase must have end <= start, got start={start}, end={end}"
                )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "phase": self.phase.label,
            "start_multiplier": self.start_multiplier,
            "end_multiplier": self.end_multiplier,
            "interpolation": self.interpolation.value,
            "duration_slots": self.duration_slots,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PhaseCurve:
        """Deserialize from dictionary."""
        return cls(
            phase=Phase.from_label(data["phase"]),
            start_multiplier=data.get("start_multiplier", 0.0),
            end_multiplier=data.get("end_multiplier", 0.0),
            interpolation=InterpolationMode(
                data.get("interpolation", "linear")
            ),
            duration_slots=data.get("duration_slots", 100),
        )


# ---------------------------------------------------------------------------
# SeverityCurve (computed, not stored)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SeverityCurve:
    """A point on a severity curve at a specific slot offset.

    Computed by TemporalProfile.evaluate() — not stored directly.

    Attributes:
        slot_offset: Offset from scenario start slot
        phase: Current phase
        phase_progress: Progress within phase [0.0, 1.0]
        severity: Computed severity multiplier [0.0, 1.0]
    """
    slot_offset: int
    phase: Phase
    phase_progress: float
    severity: float

    @property
    def is_active(self) -> bool:
        """Whether mutation is active (severity > 0)."""
        return self.severity > 0.0


# ---------------------------------------------------------------------------
# TemporalProfile (orchestrates curves)
# ---------------------------------------------------------------------------

class TemporalProfile:
    """Orchestrates severity curves across all phases.

    Maps slot offsets to severity multipliers using phase-based
    interpolation. The profile is deterministic and reproducible
    given the same configuration.

    Usage:
        >>> profile = TemporalProfile.from_standard("moderate")
        >>> curve = profile.evaluate(slot_offset=250)
        >>> curve.severity
        0.85

    Standard Profiles:
        mild:     100 slots,  gradual ramp
        moderate: 500 slots,  medium ramp
        severe:   1000 slots, steep ramp

    Solana Timing Context:
        - 100 slots  = ~40 seconds (mild)
        - 500 slots  = ~3.3 minutes (moderate)
        - 1000 slots = ~6.7 minutes (severe)
        - 432000 slots = ~2 days (epoch)
    """

    # Standard profile templates (immutable)
    _STANDARD_TEMPLATES: Dict[str, Dict[Phase, PhaseCurve]] = {
        "mild": {
            Phase.WARMUP: PhaseCurve(
                phase=Phase.WARMUP,
                start_multiplier=0.0,
                end_multiplier=0.0,
                interpolation=InterpolationMode.STEP,
                duration_slots=10,
            ),
            Phase.INJECTION: PhaseCurve(
                phase=Phase.INJECTION,
                start_multiplier=0.0,
                end_multiplier=0.3,
                interpolation=InterpolationMode.LINEAR,
                duration_slots=10,
            ),
            Phase.GROWTH: PhaseCurve(
                phase=Phase.GROWTH,
                start_multiplier=0.3,
                end_multiplier=0.6,
                interpolation=InterpolationMode.LINEAR,
                duration_slots=30,
            ),
            Phase.PEAK: PhaseCurve(
                phase=Phase.PEAK,
                start_multiplier=0.6,
                end_multiplier=0.6,
                interpolation=InterpolationMode.STEP,
                duration_slots=20,
            ),
            Phase.RECOVERY: PhaseCurve(
                phase=Phase.RECOVERY,
                start_multiplier=0.6,
                end_multiplier=0.3,
                interpolation=InterpolationMode.LINEAR,
                duration_slots=20,
            ),
            Phase.COOLDOWN: PhaseCurve(
                phase=Phase.COOLDOWN,
                start_multiplier=0.3,
                end_multiplier=0.0,
                interpolation=InterpolationMode.LINEAR,
                duration_slots=10,
            ),
            Phase.POST: PhaseCurve(
                phase=Phase.POST,
                start_multiplier=0.0,
                end_multiplier=0.0,
                interpolation=InterpolationMode.STEP,
                duration_slots=0,  # Infinite post-phase
            ),
        },
        "moderate": {
            Phase.WARMUP: PhaseCurve(
                phase=Phase.WARMUP,
                start_multiplier=0.0,
                end_multiplier=0.0,
                interpolation=InterpolationMode.STEP,
                duration_slots=50,
            ),
            Phase.INJECTION: PhaseCurve(
                phase=Phase.INJECTION,
                start_multiplier=0.0,
                end_multiplier=0.3,
                interpolation=InterpolationMode.EASE_IN,
                duration_slots=50,
            ),
            Phase.GROWTH: PhaseCurve(
                phase=Phase.GROWTH,
                start_multiplier=0.3,
                end_multiplier=0.8,
                interpolation=InterpolationMode.EASE_IN_OUT,
                duration_slots=150,
            ),
            Phase.PEAK: PhaseCurve(
                phase=Phase.PEAK,
                start_multiplier=0.8,
                end_multiplier=1.0,
                interpolation=InterpolationMode.LINEAR,
                duration_slots=100,
            ),
            Phase.RECOVERY: PhaseCurve(
                phase=Phase.RECOVERY,
                start_multiplier=1.0,
                end_multiplier=0.4,
                interpolation=InterpolationMode.EASE_OUT,
                duration_slots=100,
            ),
            Phase.COOLDOWN: PhaseCurve(
                phase=Phase.COOLDOWN,
                start_multiplier=0.4,
                end_multiplier=0.0,
                interpolation=InterpolationMode.LINEAR,
                duration_slots=50,
            ),
            Phase.POST: PhaseCurve(
                phase=Phase.POST,
                start_multiplier=0.0,
                end_multiplier=0.0,
                interpolation=InterpolationMode.STEP,
                duration_slots=0,
            ),
        },
        "severe": {
            Phase.WARMUP: PhaseCurve(
                phase=Phase.WARMUP,
                start_multiplier=0.0,
                end_multiplier=0.0,
                interpolation=InterpolationMode.STEP,
                duration_slots=100,
            ),
            Phase.INJECTION: PhaseCurve(
                phase=Phase.INJECTION,
                start_multiplier=0.0,
                end_multiplier=0.5,
                interpolation=InterpolationMode.EASE_IN,
                duration_slots=100,
            ),
            Phase.GROWTH: PhaseCurve(
                phase=Phase.GROWTH,
                start_multiplier=0.5,
                end_multiplier=1.0,
                interpolation=InterpolationMode.EXPONENTIAL,
                duration_slots=300,
            ),
            Phase.PEAK: PhaseCurve(
                phase=Phase.PEAK,
                start_multiplier=1.0,
                end_multiplier=1.0,
                interpolation=InterpolationMode.STEP,
                duration_slots=200,
            ),
            Phase.RECOVERY: PhaseCurve(
                phase=Phase.RECOVERY,
                start_multiplier=1.0,
                end_multiplier=0.2,
                interpolation=InterpolationMode.EXPONENTIAL,
                duration_slots=200,
            ),
            Phase.COOLDOWN: PhaseCurve(
                phase=Phase.COOLDOWN,
                start_multiplier=0.2,
                end_multiplier=0.0,
                interpolation=InterpolationMode.LINEAR,
                duration_slots=100,
            ),
            Phase.POST: PhaseCurve(
                phase=Phase.POST,
                start_multiplier=0.0,
                end_multiplier=0.0,
                interpolation=InterpolationMode.STEP,
                duration_slots=0,
            ),
        },
    }

    def __init__(
        self,
        curves: Dict[Phase, PhaseCurve],
        total_duration_slots: Optional[int] = None,
    ):
        """Initialize with phase curves.

        Args:
            curves: Mapping from Phase to PhaseCurve
            total_duration_slots: Optional override for total duration.
                If None, computed from sum of phase durations.
        """
        # Validate all phases present
        for phase in Phase.ordered():
            if phase not in curves and phase != Phase.POST:
                raise ValueError(f"Missing curve for phase: {phase.label}")

        self._curves = dict(curves)
        self._phase_boundaries = self._compute_boundaries()

        if total_duration_slots is not None:
            self._total_duration = total_duration_slots
        else:
            self._total_duration = sum(
                c.duration_slots for c in self._curves.values()
            )

    def __len__(self) -> int:
        """Return total duration in slots (excluding infinite post-phase)."""
        return self._total_duration

    def __repr__(self) -> str:
        """Human-readable representation for debugging."""
        active_phases = sum(1 for c in self._curves.values() if c.duration_slots > 0)
        return (
            f"TemporalProfile("
            f"duration={self._total_duration}, "
            f"phases={active_phases}, "
            f"active_slots={self.active_duration_slots}"
            f")"
        )

    @classmethod
    def from_standard(cls, profile_name: str) -> TemporalProfile:
        """Create from a standard named profile.

        Args:
            profile_name: "mild", "moderate", or "severe"

        Returns:
            TemporalProfile instance
        """
        if profile_name not in cls._STANDARD_TEMPLATES:
            raise ValueError(
                f"Unknown standard profile: {profile_name!r}. "
                f"Valid: {list(cls._STANDARD_TEMPLATES.keys())}"
            )
        # FIX P5: Deep copy to prevent mutation of shared templates
        return cls(copy.deepcopy(cls._STANDARD_TEMPLATES[profile_name]))

    @classmethod
    def from_custom(
        cls,
        curves: Dict[Phase, PhaseCurve],
        total_duration_slots: Optional[int] = None,
    ) -> TemporalProfile:
        """Create from custom phase curves.

        Args:
            curves: Custom phase curve definitions
            total_duration_slots: Optional duration override

        Returns:
            TemporalProfile instance
        """
        return cls(curves, total_duration_slots)

    def _compute_boundaries(self) -> Dict[Phase, Tuple[int, int]]:
        """Compute slot boundaries for each phase.

        Returns:
            Mapping from Phase to (start_slot, end_slot) inclusive.
            POST phase uses (start, inf).
        """
        boundaries: Dict[Phase, Tuple[int, int]] = {}
        current = 0

        for phase in Phase.ordered():
            if phase == Phase.POST:
                # FIX P2: Use math.inf instead of float("inf") with type: ignore
                boundaries[phase] = (current, inf)
                break

            curve = self._curves.get(phase)
            if curve is None:
                continue

            duration = curve.duration_slots
            boundaries[phase] = (current, current + duration - 1)
            current += duration

        return boundaries

    def _resolve_phase(self, slot_offset: int) -> Phase:
        """Determine which phase a slot offset falls into."""
        for phase in Phase.ordered():
            start, end = self._phase_boundaries[phase]
            if start <= slot_offset <= end:
                return phase
        return Phase.POST

    def _interpolate(
        self,
        progress: float,
        start: float,
        end: float,
        mode: InterpolationMode,
    ) -> float:
        """Interpolate between start and end values."""
        if progress <= 0.0:
            return start
        if progress >= 1.0:
            return end

        if mode == InterpolationMode.STEP:
            return start if progress < 1.0 else end

        if mode == InterpolationMode.LINEAR:
            return start + (end - start) * progress

        if mode == InterpolationMode.EASE_IN:
            # Quadratic ease-in: t^2
            t = progress * progress
            return start + (end - start) * t

        if mode == InterpolationMode.EASE_OUT:
            # Quadratic ease-out: 1 - (1-t)^2
            t = 1.0 - (1.0 - progress) * (1.0 - progress)
            return start + (end - start) * t

        if mode == InterpolationMode.EASE_IN_OUT:
            # Smoothstep: 3t^2 - 2t^3
            t = progress * progress * (3.0 - 2.0 * progress)
            return start + (end - start) * t

        if mode == InterpolationMode.EXPONENTIAL:
            # FIX P7: Normalized exponential to eliminate sharp jump near zero
            if end > start:
                # Growth: normalized to [0, 1]
                t = (math.pow(2, 10 * progress) - 1) / (math.pow(2, 10) - 1)
                return start + (end - start) * t
            else:
                # Decay: normalized to [0, 1]
                t = (1.0 - math.pow(2, -10 * progress)) / (1.0 - math.pow(2, -10))
                return start + (end - start) * t

        # Fallback to linear
        return start + (end - start) * progress

    def evaluate(self, slot_offset: int) -> SeverityCurve:
        """Evaluate severity at a specific slot offset.

        Args:
            slot_offset: Offset from scenario start slot

        Returns:
            SeverityCurve with computed severity
        """
        phase = self._resolve_phase(slot_offset)
        start, end = self._phase_boundaries[phase]

        if phase == Phase.POST:
            return SeverityCurve(
                slot_offset=slot_offset,
                phase=phase,
                phase_progress=1.0,
                severity=0.0,
            )

        curve = self._curves[phase]
        phase_duration = end - start + 1

        # FIX P1: Use (duration - 1) so last slot reaches exactly 1.0
        phase_progress = (slot_offset - start) / max(phase_duration - 1, 1)

        severity = self._interpolate(
            phase_progress,
            curve.start_multiplier,
            curve.end_multiplier,
            curve.interpolation,
        )

        # Clamp to [0.0, 1.0]
        severity = max(0.0, min(1.0, severity))

        return SeverityCurve(
            slot_offset=slot_offset,
            phase=phase,
            phase_progress=phase_progress,
            severity=severity,
        )

    def evaluate_range(
        self,
        start_slot: int,
        end_slot: int,
    ) -> Iterator[SeverityCurve]:
        """Evaluate severity across a range of slots.

        Args:
            start_slot: Starting slot offset
            end_slot: Ending slot offset (inclusive)

        Yields:
            SeverityCurve for each slot (generator, memory-efficient).
        """
        for slot_offset in range(start_slot, end_slot + 1):
            yield self.evaluate(slot_offset)

    @property
    def total_duration_slots(self) -> int:
        """Total duration in slots (excluding infinite post-phase)."""
        return self._total_duration

    @property
    def active_duration_slots(self) -> int:
        """Duration where severity > 0 (warmup + post excluded)."""
        active = 0
        for phase in Phase.ordered():
            if phase in (Phase.WARMUP, Phase.POST):
                continue
            curve = self._curves.get(phase)
            if curve and curve.duration_slots > 0:
                active += curve.duration_slots
        return active

    def get_phase_at_slot(self, slot_offset: int) -> Phase:
        """Get the phase at a specific slot offset."""
        return self._resolve_phase(slot_offset)

    def get_phase_duration(self, phase: Phase) -> int:
        """Get duration of a specific phase in slots."""
        curve = self._curves.get(phase)
        return curve.duration_slots if curve else 0

    def hash(self) -> str:
        """Compute SHA-256 hash of deterministic serialization.

        Returns:
            Hex digest string for inclusion in manifest.json.
        """
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "schema_version": SCHEMA_VERSION,
            "total_duration_slots": self._total_duration,
            "curves": {
                phase.label: curve.to_dict()
                for phase, curve in self._curves.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TemporalProfile:
        """Deserialize from dictionary.

        Raises:
            ValueError: If schema_version does not match SCHEMA_VERSION.
        """
        # FIX P12: Validate schema version on deserialization
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"Schema version mismatch: expected {SCHEMA_VERSION!r}, got {version!r}"
            )

        curves = {
            Phase.from_label(phase_label): PhaseCurve.from_dict(curve_data)
            for phase_label, curve_data in data.get("curves", {}).items()
        }
        return cls(
            curves=curves,
            total_duration_slots=data.get("total_duration_slots"),
        )