"""Scenario Engine scenario catalog.

Hardcoded registry of 6 scenario families with real incident references.
Metadata only — no generation logic, no execution code.

Each CatalogEntry documents real-world grounding. Validation methods
moved to ScenarioCatalog to keep CatalogEntry as pure data.

References:
    - Scenario Engine v1.3 Spec: Section 4 (Scenario Families)
    - SolTwin v9.1 Bible v2.1: FROZEN SCHEMA 2 (Scenario Catalog)
    - Alpenglow: SIMD-0326, SIMD-0384 (Anza, 2026)
    - Firedancer: Jump Crypto mainnet Dec 2025, 20%+ stake Q2 2026
    - SIMD-0411: Inflation adjustment proposal (Mert Mumtaz, Nov 2025)
    - SIMD-0133: Timely Vote Credits (activated Aug 2025)
    - SIMD-0096: 100% Priority Fees to Leader (activated)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Tuple

from ..version import SCHEMA_VERSION


# ---------------------------------------------------------------------------
# ReferenceType Enum (Fix #8: typed instead of raw strings)
# ---------------------------------------------------------------------------

class ReferenceType(Enum):
    """Types of external references for catalog entries."""
    SIMD = "simd"           # Solana Improvement Document
    INCIDENT = "incident"   # Real-world network incident
    PAPER = "paper"         # Academic research paper
    DOCS = "docs"           # Official documentation
    FORUM = "forum"         # Community forum post
    PROPOSAL = "proposal"   # Governance proposal


# ---------------------------------------------------------------------------
# Reference (typed, not raw strings — Fix #5)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Reference:
    """A structured reference to external documentation.

    Replaces raw strings with typed, renderable references.
    Supports URL validation and categorization.

    Attributes:
        title: Human-readable title
        url: Optional URL (may be empty for offline references)
        ref_type: Categorized reference type
        date: Optional date of the reference (ISO 8601 or freeform)
    """
    title: str
    url: str = ""
    ref_type: ReferenceType = ReferenceType.DOCS
    date: str = ""

    def to_dict(self) -> Dict[str, str]:
        """Serialize to dictionary."""
        return {
            "title": self.title,
            "url": self.url,
            "ref_type": self.ref_type.value,
            "date": self.date,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Reference:
        """Deserialize from dictionary."""
        ref_type_str = data.get("ref_type", "docs")
        # Handle both enum values and raw strings for backward compatibility
        try:
            ref_type = ReferenceType(ref_type_str)
        except ValueError:
            ref_type = ReferenceType.DOCS
        return cls(
            title=data["title"],
            url=data.get("url", ""),
            ref_type=ref_type,
            date=data.get("date", ""),
        )


# ---------------------------------------------------------------------------
# CatalogFilter (Fix #6: filter object for scalable search)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class CatalogFilter:
    """Composable filter criteria for catalog search.

    All fields are optional — unset fields match everything.
    Multiple set fields are AND-combined.

    Example:
        >>> filter = CatalogFilter(query="latency", ref_type=ReferenceType.SIMD)
        >>> results = catalog.search(filter)
    """
    query: Optional[str] = None
    ref_type: Optional[ReferenceType] = None
    primitive: Optional[str] = None
    feature: Optional[str] = None
    version: Optional[str] = None
    severity: Optional[str] = None
    honest_label: Optional[str] = None
    schema_version: Optional[str] = None

    def matches(self, entry: CatalogEntry) -> bool:
        """Check if a catalog entry matches this filter."""
        if self.query is not None:
            q = self.query.lower()
            if q not in entry.description.lower() and q not in entry.family.lower():
                return False

        if self.ref_type is not None:
            if not any(r.ref_type == self.ref_type for r in entry.references):
                return False

        if self.primitive is not None:
            if self.primitive not in entry.primitives:
                return False

        if self.feature is not None:
            if self.feature not in entry.expected_features:
                return False

        if self.version is not None:
            if entry.version != self.version:
                return False

        if self.severity is not None:
            if self.severity not in entry.supported_severities:
                return False

        if self.honest_label is not None:
            if entry.honest_label != self.honest_label:
                return False

        if self.schema_version is not None:
            if entry.schema_version != self.schema_version:
                return False

        return True


# ---------------------------------------------------------------------------
# CatalogEntry (pure data, no validation methods — Fix #1, #2)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class CatalogEntry:
    """Metadata for a single scenario family — pure data only.

    All validation methods moved to ScenarioCatalog class.
    This dataclass contains only fields and serialization.

    Attributes:
        family_id: Immutable machine-readable ID (e.g., "SCN001")
        family: Human-readable family name (e.g., "vote_delay")
        primitives: Required L0 field names
        expected_features: L1 features that should respond
        supported_severities: Valid severity levels
        honest_label: Classification label
        description: Human-readable description
        limitations: Behavioral approximations
        references: Structured Reference objects
        version: Catalog entry version
        schema_version: Frozen schema version
    """
    family_id: str
    family: str
    primitives: Tuple[str, ...]
    expected_features: Tuple[str, ...]
    supported_severities: Tuple[str, ...] = ("mild", "moderate", "severe")
    honest_label: str = "HIGH"
    description: str = ""
    limitations: Tuple[str, ...] = field(default_factory=tuple)
    references: Tuple[Reference, ...] = field(default_factory=tuple)
    version: str = "1.3.0"
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "schema_version": self.schema_version,
            "family_id": self.family_id,
            "family": self.family,
            "primitives": list(self.primitives),
            "expected_features": list(self.expected_features),
            "supported_severities": list(self.supported_severities),
            "honest_label": self.honest_label,
            "description": self.description,
            "limitations": list(self.limitations),
            "references": [r.to_dict() for r in self.references],
            "version": self.version,
        }
    def supports_feature(self, feature: str) -> bool: return feature in self.expected_features

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CatalogEntry:
        """Deserialize from dictionary."""
        refs = tuple(
            Reference.from_dict(r) for r in data.get("references", [])
        )
        return cls(
            family_id=data["family_id"],
            family=data["family"],
            primitives=tuple(data.get("primitives", [])),
            expected_features=tuple(data.get("expected_features", [])),
            supported_severities=tuple(
                data.get("supported_severities", ("mild", "moderate", "severe"))
            ),
            honest_label=data.get("honest_label", "HIGH"),
            description=data.get("description", ""),
            limitations=tuple(data.get("limitations", [])),
            references=refs,
            version=data.get("version", "1.3.0"),
        )


# ---------------------------------------------------------------------------
# ScenarioCatalog (validation methods live here, not in CatalogEntry)
# ---------------------------------------------------------------------------

class ScenarioCatalog:
    """Hardcoded registry of all 6 scenario families.

    Validation methods (supports_feature, supports_primitive, etc.) live here.
    CatalogEntry remains pure data.

    Immutable family IDs:
        SCN001: vote_delay
        SCN002: leader_failure
        SCN003: validator_availability
        SCN004: fork_persistence
        SCN005: participation_loss
        SCN006: transaction_congestion

    Research-backed references:
        - Alpenglow consensus: 150ms finality, VAT 1.6 SOL/epoch, 20% fault tolerance
        - Firedancer: 20%+ mainnet stake Q2 2026, C/C++ client, 600K+ TPS
        - SIMD-0411: 30% disinflation, ~47 validators at risk
        - SIMD-0133: TVC activated, grace period 2 slots
        - SIMD-0096: 100% priority fees to leader
    """

    _ENTRIES: Dict[str, CatalogEntry] = {
        "vote_delay": CatalogEntry(
            family_id="SCN001",
            family="vote_delay",
            primitives=(
                "vote_slots",
                "latency_ms",
                "voter_identity",
                "stake",
            ),
            expected_features=(
                "vote_delay_variance",
                "vote_count",
                "validator_participation",
            ),
            description=(
                "Models intentional or network-induced vote latency. "
                "Post-TVC (SIMD-0133, activated Aug 2025), latency > 2 slots reduces "
                "vote credits. Pre-TVC, ~2% of stake used intentional lagging. "
                "Post-Alpenglow (SIMD-0326): Votor off-chain voting changes latency "
                "dynamics — vote credits mechanism may be replaced by VAT penalties."
            ),
            limitations=(
                "Does not model packet-level network behavior",
                "Does not simulate Turbine/Rotor propagation delays",
                "Assumes uniform latency distribution per validator",
                "Does not model geographic clustering effects",
                "Network latency and consensus latency are conflated",
                "Alpenglow-era Votor latency dynamics not yet characterized",
            ),
            references=(
                Reference(
                    title="SIMD-0133: Timely Vote Credits",
                    url="https://github.com/solana-foundation/solana-improvement-documents/blob/main/proposals/0133-timely-vote-credits.md",
                    ref_type=ReferenceType.SIMD,
                    date="2025-08",
                ),
                Reference(
                    title="SIMD-0326: Alpenglow Consensus",
                    url="https://github.com/solana-foundation/solana-improvement-documents/blob/main/proposals/0326-alpenglow.md",
                    ref_type=ReferenceType.SIMD,
                    date="2025-09",
                ),
                Reference(
                    title="Grape Protocol IDO Incident",
                    url="",
                    ref_type=ReferenceType.INCIDENT,
                    date="2021-09",
                ),
                Reference(
                    title="Candy Machine Spam",
                    url="",
                    ref_type=ReferenceType.INCIDENT,
                    date="2022-04",
                ),
            ),
        ),

        "leader_failure": CatalogEntry(
            family_id="SCN002",
            family="leader_failure",
            primitives=(
                "slot",
                "leader",
                "is_empty",
                "tx_count",
            ),
            expected_features=(
                "empty_slot",
                "leader_diversity",
                "consecutive_empty",
                "leader_failure_rate",
            ),
            description=(
                "Models leader failure (no block produced). Single failure "
                "auto-recovers. Sustained failure requires correlated failures. "
                "~6% of slots naturally empty on mainnet. Note: empty slot "
                "≠ leader crash (may be intentional skip, duplicate, late shred, repair). "
                "Post-Alpenglow: Rotor data dissemination may change failure recovery "
                "dynamics, but leader rotation schedule remains epoch-bound."
            ),
            limitations=(
                "Does not model leader schedule re-computation",
                "Does not simulate stake-weighted leader election",
                "Assumes deterministic leader rotation",
                "Does not model Jito bundle auction failures",
                "Empty slot conflates multiple root causes",
                "Firedancer vs Agave client behavior differences not modeled",
            ),
            references=(
                Reference(
                    title="Solana Docs: Leader Rotation",
                    url="https://docs.solana.com/consensus/leader-rotation",
                    ref_type=ReferenceType.DOCS,
                ),
                Reference(
                    title="Turbine Bug",
                    url="",
                    ref_type=ReferenceType.INCIDENT,
                    date="2020-12",
                ),
                Reference(
                    title="Large Block Overwhelm",
                    url="",
                    ref_type=ReferenceType.INCIDENT,
                    date="2023-02",
                ),
                Reference(
                    title="SIMD-0326: Alpenglow — Rotor Data Dissemination",
                    url="",
                    ref_type=ReferenceType.SIMD,
                    date="2025-09",
                ),
            ),
        ),

        "validator_availability": CatalogEntry(
            family_id="SCN003",
            family="validator_availability",
            primitives=(
                "voter_identity",
                "vote_account",
                "stake",
                "validator_participation",
            ),
            expected_features=(
                "validator_participation",
                "stake_concentration",
                "network_stake_concentration",
                "stake_gini",
            ),
            description=(
                "Models small validator shutdown from economic pressure. "
                "Break-even: ~4,850 SOL pre-Alpenglow, ~450 SOL post-Alpenglow "
                "(SIMD-0411: 30% disinflation accelerates margin compression). "
                "Monthly churn ~5%. Vote cost ~1 SOL/day pre-Alpenglow. "
                "Post-Alpenglow VAT (1.6 SOL/epoch) + reduced vote costs may "
                "shift economics significantly. SIMD-0411 estimates ~47 of 870 "
                "validators (5%) become unprofitable within 3 years."
            ),
            limitations=(
                "Does not model validator re-entry after shutdown",
                "Does not simulate stake delegation changes",
                "Assumes immediate shutdown (no gradual degradation)",
                "Does not model MEV reward effects on profitability",
                "Stake concentration is an indirect effect",
                "SIMD-0411 disinflation impact not fully characterized",
                "Alpenglow VAT cost model preliminary",
            ),
            references=(
                Reference(
                    title="Solana Validator Economics Report 2024",
                    url="",
                    ref_type=ReferenceType.PAPER,
                    date="2024",
                ),
                Reference(
                    title="SIMD-0326: Alpenglow — VAT 1.6 SOL/epoch",
                    url="",
                    ref_type=ReferenceType.SIMD,
                    date="2025-12",
                ),
                Reference(
                    title="SIMD-0411: 30% Disinflation Proposal",
                    url="",
                    ref_type=ReferenceType.SIMD,
                    date="2025-11",
                ),
                Reference(
                    title="Validator Monthly Churn Analysis: ~5% turnover",
                    url="",
                    ref_type=ReferenceType.PAPER,
                    date="2024",
                ),
            ),
        ),

        "fork_persistence": CatalogEntry(
            family_id="SCN004",
            family="fork_persistence",
            primitives=(
                "vote_hash",
                "vote_slots",
                "parent_slot",
                "blockhash",
                "tower_lockout",
                "fork_depth",
            ),
            expected_features=(
                "vote_hash_diversity",
                "largest_fork_stake_share",
                "fork_count",
                "nakamoto_33",
                "nakamoto_66",
            ),
            description=(
                "Models fork persistence with competing hashes. Switch "
                "threshold: >38% stake on competing fork (TowerBFT era). "
                "Post-Alpenglow: fault tolerance drops from 33% → 20%, "
                "meaning fork resolution requires stronger supermajority. "
                "Votor's DAG-based consensus may reduce fork persistence "
                "duration vs TowerBFT lockouts."
            ),
            limitations=(
                "Does not simulate fork choice rule edge cases",
                "Assumes binary fork (not multi-way)",
                "Does not model slashing conditions",
                "Tower lockout is simplified",
                "Alpenglow Votor fork dynamics preliminary",
                "Firedancer block production differences not modeled",
            ),
            references=(
                Reference(
                    title="Solana Tower BFT Paper",
                    url="",
                    ref_type=ReferenceType.PAPER,
                ),
                Reference(
                    title="Duplicate Block Bug",
                    url="",
                    ref_type=ReferenceType.INCIDENT,
                    date="2022-09",
                ),
                Reference(
                    title="Durable Nonce Bug",
                    url="",
                    ref_type=ReferenceType.INCIDENT,
                    date="2022-06",
                ),
                Reference(
                    title="SIMD-0033: Switch Threshold",
                    url="",
                    ref_type=ReferenceType.SIMD,
                ),
                Reference(
                    title="SIMD-0326: Alpenglow — 20% Fault Tolerance",
                    url="",
                    ref_type=ReferenceType.SIMD,
                    date="2025-09",
                ),
            ),
        ),

        "participation_loss": CatalogEntry(
            family_id="SCN005",
            family="participation_loss",
            primitives=(
                "voter_identity",
                "stake",
                "validator_participation",
                "vote_count",
            ),
            expected_features=(
                "validator_participation",
                "vote_count",
                "stake_concentration",
                "network_stake_concentration",
            ),
            description=(
                "Models mass validator dropout from client bugs or datacenter "
                "outages. JIT cache loop (Feb 2024): 5h outage from Agave client "
                "infinite recompile. Turbine bug (Dec 2020): network-wide halt. "
                "Post-Firedancer (Dec 2025+): client diversity reduces monoculture "
                "risk — Agave bug would affect <80% of stake if Firedancer at 20%+. "
                "Target: 50% Firedancer stake for resilience against single-client "
                "failure."
            ),
            limitations=(
                "Does not model validator restart behavior",
                "Does not simulate client version diversity",
                "Assumes uniform dropout probability",
                "Does not model gossip protocol effects",
                "Firedancer-specific failure modes not characterized",
                "Alpenglow-era validator admission changes not modeled",
            ),
            references=(
                Reference(
                    title="JIT Cache Loop Incident",
                    url="",
                    ref_type=ReferenceType.INCIDENT,
                    date="2024-02",
                ),
                Reference(
                    title="Turbine Bug",
                    url="",
                    ref_type=ReferenceType.INCIDENT,
                    date="2020-12",
                ),
                Reference(
                    title="Client Monoculture Risk Analysis",
                    url="",
                    ref_type=ReferenceType.PAPER,
                    date="2024",
                ),
                Reference(
                    title="Firedancer Mainnet Launch",
                    url="",
                    ref_type=ReferenceType.INCIDENT,
                    date="2025-12",
                ),
            ),
        ),

        "transaction_congestion": CatalogEntry(
            family_id="SCN006",
            family="transaction_congestion",
            primitives=(
                "tx_count",
                "vote_txs",
                "latency_ms",
                "slot",
                "priority_fee",
                "compute_units",
                "banking_stage_queue",
            ),
            expected_features=(
                "vote_to_tx_ratio",
                "vote_delay_variance",
                "vote_count",
                "empty_slot_rate",
            ),
            description=(
                "Models transaction congestion where non-vote txs delay vote "
                "processing. Grape IDO (Sep 2021): 300K+ TPS bot traffic. "
                "Post-SIMD-0096: 100% fees to leader. Post-SIMD-0525: slot times "
                "reducing from 400ms → 200ms may change congestion dynamics. "
                "Post-Alpenglow: vote transactions removed from blocks (off-chain "
                "via Votor), fundamentally changing congestion model — vote "
                "delay no longer caused by block space competition."
            ),
            limitations=(
                "Does not model fee market dynamics fully",
                "Does not simulate QUIC stream limits",
                "Assumes uniform tx arrival rate",
                "Banking stage queue is approximated",
                "SIMD-0525 slot time reduction not characterized",
                "Alpenglow Votor removes vote txs from blocks — model becomes "
                "obsolete post-upgrade",
            ),
            references=(
                Reference(
                    title="Grape Protocol IDO",
                    url="",
                    ref_type=ReferenceType.INCIDENT,
                    date="2021-09",
                ),
                Reference(
                    title="SIMD-0096: 100% Transaction Fees to Leader",
                    url="",
                    ref_type=ReferenceType.SIMD,
                    date="2025-02",
                ),
                Reference(
                    title="SIMD-0525: Reduce Slot Times to 200ms",
                    url="",
                    ref_type=ReferenceType.SIMD,
                    date="2026-06",
                ),
                Reference(
                    title="Solana Fee Market Analysis 2024",
                    url="",
                    ref_type=ReferenceType.PAPER,
                    date="2024",
                ),
                Reference(
                    title="Alpenglow: Vote Transactions Removed from Blocks",
                    url="",
                    ref_type=ReferenceType.SIMD,
                    date="2025-09",
                ),
            ),
        ),
    }

    # Reverse lookup: family_id -> family name
    _ID_TO_FAMILY: Dict[str, str] = {
        entry.family_id: family
        for family, entry in _ENTRIES.items()
    }

    def __init__(self):
        """Initialize catalog. No state — pure lookup."""
        self._families = frozenset(self._ENTRIES.keys())

    def list(self) -> Tuple[str, ...]:
        """Get all registered family names."""
        return tuple(self._ENTRIES.keys())

    def list_ids(self) -> Tuple[str, ...]:
        """Get all registered family IDs."""
        return tuple(self._ID_TO_FAMILY.keys())

    def get(self, family: str) -> CatalogEntry:
        """Get metadata for a specific family."""
        if family not in self._ENTRIES:
            raise KeyError(
                f"Unknown scenario family: {family!r}. "
                f"Valid families: {sorted(self._ENTRIES.keys())}"
            )
        return self._ENTRIES[family]

    def get_by_id(self, family_id: str) -> CatalogEntry:
        """Get metadata by immutable family ID."""
        family = self._ID_TO_FAMILY.get(family_id)
        if family is None:
            raise KeyError(
                f"Unknown family_id: {family_id!r}. "
                f"Valid IDs: {sorted(self._ID_TO_FAMILY.keys())}"
            )
        return self._ENTRIES[family]

    def exists(self, family: str) -> bool:
        """Check if a family exists in the catalog."""
        return family in self._ENTRIES

    def exists_id(self, family_id: str) -> bool:
        """Check if a family ID exists."""
        return family_id in self._ID_TO_FAMILY

    # --- Validation methods (Fix #2: centralized in catalog, not duplicated) ---

    def validate_primitive(self, family: str, primitive: str) -> Tuple[bool, Optional[str]]:
        """Validate that a primitive is required by a family.

        Returns:
            Tuple of (is_valid, error_message_or_None)
        """
        entry = self.get(family)
        if primitive in entry.primitives:
            return True, None
        return False, (
            f"Primitive {primitive!r} not in {family} primitives: "
            f"{sorted(entry.primitives)}"
        )

    def validate_feature(self, family: str, feature: str) -> Tuple[bool, Optional[str]]:
        """Validate that a feature is expected to respond for a family.

        Returns:
            Tuple of (is_valid, error_message_or_None)
        """
        entry = self.get(family)
        if feature in entry.expected_features:
            return True, None
        return False, (
            f"Feature {feature!r} not in {family} expected_features: "
            f"{sorted(entry.expected_features)}"
        )

    def validate_direction(
        self, direction: str, valid: Tuple[str, ...] = ("increase", "decrease", "change", "stable")
    ) -> Tuple[bool, Optional[str]]:
        """Validate an expected direction string.

        Returns:
            Tuple of (is_valid, error_message_or_None)
        """
        if direction in valid:
            return True, None
        return False, (
            f"Invalid direction {direction!r}. Valid: {valid}"
        )

    def validate_severity(self, family: str, severity: str) -> Tuple[bool, Optional[str]]:
        """Validate that a severity level is supported by a family.

        Returns:
            Tuple of (is_valid, error_message_or_None)
        """
        entry = self.get(family)
        if severity in entry.supported_severities:
            return True, None
        return False, (
            f"Severity {severity!r} not supported by {family}. "
            f"Valid: {entry.supported_severities}"
        )

    # --- Search methods (Fix #6: filter object for scalability) ---

    def search(self, filter_obj: Optional[CatalogFilter] = None, **kwargs) -> List[CatalogEntry]:
        """Search catalog by filter object or keyword arguments.

        Args:
            filter_obj: CatalogFilter instance (preferred)
            **kwargs: Shorthand for CatalogFilter fields (deprecated, for convenience)

        Returns:
            Matching CatalogEntry objects
        """
        if filter_obj is None:
            filter_obj = CatalogFilter(**kwargs)

        return [
            entry for entry in self._ENTRIES.values()
            if filter_obj.matches(entry)
        ]

    def get_by_primitive(self, primitive: str) -> List[CatalogEntry]:
        """Find all families that require a specific L0 primitive."""
        return self.search(CatalogFilter(primitive=primitive))

    def get_by_feature(self, feature: str) -> List[CatalogEntry]:
        """Find all families that should affect a specific L1 feature."""
        return self.search(CatalogFilter(feature=feature))

    def get_by_ref_type(self, ref_type: ReferenceType) -> List[CatalogEntry]:
        """Find all families with references of a specific type."""
        return self.search(CatalogFilter(ref_type=ref_type))

    # --- Serialization ---

    def validate_family(self, family: str) -> Tuple[bool, Optional[str]]:
        """Quick validation that a family name is valid."""
        if self.exists(family):
            return True, None
        return False, (
            f"Unknown family: {family!r}. "
            f"Valid: {sorted(self._ENTRIES.keys())}"
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize entire catalog to dictionary."""
        return {
            "schema_version": SCHEMA_VERSION,
            "families": {
                family: entry.to_dict()
                for family, entry in self._ENTRIES.items()
            },
        }

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=2, default=str)

    def fingerprint(self) -> str:
        """Compute deterministic SHA256 hash of entire catalog.

        Fix #10: Self-contained hashing — no external dependency.
        Uses canonical JSON serialization for determinism.
        """
        data = json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(data.encode("utf-8")).hexdigest()