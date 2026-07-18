"""Scenario Engine causal trace.

Tracks the full provenance chain from raw dataset → L0 → plan → scheduled
operations → overlays → mutated L0 → L1 features → stage labels → validation → export.

Implemented as a DAG (not a simple chain) to support branching, merging, and
multiple artifact types. Each node is independently hashable and verifiable.

References:
    - Scenario Engine v1.3 Spec: Section 5.2 (Reconstruction)
    - SolTwin v9.1 Bible v2.1: FROZEN SCHEMA 4 (Graph Snapshot Provenance)
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Set, Tuple

from ..version import SCHEMA_VERSION
from .scenario_context import canonical_hash

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ArtifactType (Enum — type-safe)
# ---------------------------------------------------------------------------

class ArtifactType(Enum):
    """Types of artifacts that can appear in a causal trace."""
    RAW_DATASET = "raw_dataset"
    L0_RECORD = "l0_record"
    L1_FEATURE = "l1_feature"
    L2_GRAPH = "l2_graph"
    RULE_STAGE = "rule_stage"
    SCENARIO_PLAN = "scenario_plan"
    SCHEDULED_OPERATION = "scheduled_operation"
    L0_OVERLAY = "l0_overlay"
    MUTATED_L0 = "mutated_l0"
    MUTATED_L1 = "mutated_l1"
    MUTATED_L2 = "mutated_l2"
    MUTATED_STAGE = "mutated_stage"
    VALIDATION_REPORT = "validation_report"
    EXPORTED_DATASET = "exported_dataset"
    MANIFEST = "manifest"
    REPORT = "report"


# ---------------------------------------------------------------------------
# CausalTraceNode
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CausalTraceNode:
    """A single node in the causal trace DAG.

    Each node represents a transformation step in the pipeline. Nodes are
    connected via parent references, forming a DAG that captures the full
    provenance chain.

    Attributes:
        node_id: Unique identifier for this node
        parent_nodes: Tuple of parent node IDs (empty for source nodes)
        artifact_type: Type of artifact (from ArtifactType Enum)
        artifact_name: Human-readable name
        sha256: SHA256 hash of the artifact at this step
        metadata: Key-value metadata for this step
        timestamp: ISO 8601 timestamp when this node was created
        schema_version: Frozen schema version
    """
    node_id: str
    parent_nodes: Tuple[str, ...]
    artifact_type: ArtifactType
    artifact_name: str
    sha256: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        """Validate node invariants."""
        if not self.node_id:
            raise ValueError("node_id cannot be empty")
        if not self.sha256:
            raise ValueError("sha256 cannot be empty")

    @property
    def artifact_type_label(self) -> str:
        """Human-readable artifact type label."""
        return self.artifact_type.value

    def is_source(self) -> bool:
        """Check if this is a source node (no parents)."""
        return len(self.parent_nodes) == 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "schema_version": self.schema_version,
            "node_id": self.node_id,
            "parent_nodes": list(self.parent_nodes),
            "artifact_type": self.artifact_type.value,
            "artifact_name": self.artifact_name,
            "sha256": self.sha256,
            "metadata": self.metadata,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CausalTraceNode:
        """Deserialize from dictionary."""
        return cls(
            node_id=data["node_id"],
            parent_nodes=tuple(data.get("parent_nodes", [])),
            artifact_type=ArtifactType(data["artifact_type"]),
            artifact_name=data["artifact_name"],
            sha256=data["sha256"],
            metadata=data.get("metadata", {}),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )


# ---------------------------------------------------------------------------
# CausalTrace
# ---------------------------------------------------------------------------

@dataclass
class CausalTrace:
    """DAG-based causal trace for a scenario run.

    Tracks the full provenance chain from raw data to final export. Each node
    is independently verifiable via SHA256. The DAG structure supports branching
    and merging.
    """
    nodes: Dict[str, CausalTraceNode] = field(default_factory=dict)
    scenario_id: str = ""
    schema_version: str = SCHEMA_VERSION

    def add_node(self, node: CausalTraceNode) -> None:
        """Add a node to the trace.

        Args:
            node: CausalTraceNode to add

        Raises:
            ValueError: If a node with the same ID already exists
        """
        if node.node_id in self.nodes:
            raise ValueError(f"Node {node.node_id} already exists in trace")
        self.nodes[node.node_id] = node
        logger.debug(
            f"CausalTrace [{self.scenario_id}]: Added node {node.node_id} "
            f"({node.artifact_type_label}: {node.artifact_name})"
        )

    def get_node(self, node_id: str) -> Optional[CausalTraceNode]:
        """Get a node by ID."""
        return self.nodes.get(node_id)

    def get_source_nodes(self) -> List[CausalTraceNode]:
        """Get all source nodes (no parents)."""
        return [n for n in self.nodes.values() if n.is_source()]

    def get_sink_nodes(self) -> List[CausalTraceNode]:
        """Get all sink nodes (no children)."""
        all_parents = set()
        for node in self.nodes.values():
            all_parents.update(node.parent_nodes)
        return [
            n for n in self.nodes.values()
            if n.node_id not in all_parents
        ]

    def get_children(self, node_id: str) -> List[CausalTraceNode]:
        """Get all direct children of a node."""
        return [
            n for n in self.nodes.values()
            if node_id in n.parent_nodes
        ]

    def get_ancestors(self, node_id: str) -> Set[str]:
        """Get all ancestor node IDs (recursive parents)."""
        ancestors = set()
        node = self.nodes.get(node_id)
        if not node:
            return ancestors

        to_visit = list(node.parent_nodes)
        while to_visit:
            parent_id = to_visit.pop()
            if parent_id not in ancestors:
                ancestors.add(parent_id)
                parent = self.nodes.get(parent_id)
                if parent:
                    to_visit.extend(parent.parent_nodes)
        return ancestors

    def get_descendants(self, node_id: str) -> Set[str]:
        """Get all descendant node IDs (recursive children)."""
        descendants = set()
        to_visit = [node_id]
        while to_visit:
            current_id = to_visit.pop()
            children = self.get_children(current_id)
            for child in children:
                if child.node_id not in descendants:
                    descendants.add(child.node_id)
                    to_visit.append(child.node_id)
        return descendants

    def get_path_to_node(self, node_id: str) -> List[CausalTraceNode]:
        """Get the longest path from a source node to the specified node."""
        node = self.nodes.get(node_id)
        if not node:
            return []
        if node.is_source():
            return [node]

        longest_path: List[str] = []

        def dfs(current_id: str, current_path: List[str]):
            nonlocal longest_path
            current_path = current_path + [current_id]
            current = self.nodes.get(current_id)
            if not current:
                return
            if current.is_source():
                if len(current_path) > len(longest_path):
                    longest_path = current_path
                return
            for parent_id in current.parent_nodes:
                dfs(parent_id, current_path)

        dfs(node_id, [])
        return [self.nodes[nid] for nid in longest_path]

    def verify_chain(self, node_id: str) -> Tuple[bool, List[str]]:
        """Verify the integrity of a chain leading to a node.

        Checks:
            - All parent references are valid
            - No cycles
            - Parent timestamps <= child timestamps (parsed as datetime)
        """
        errors = []
        node = self.nodes.get(node_id)
        if not node:
            return False, [f"Node {node_id} not found"]

        ancestors = self.get_ancestors(node_id)
        for ancestor_id in ancestors:
            if ancestor_id not in self.nodes:
                errors.append(f"Ancestor {ancestor_id} referenced but not found")

        if node_id in ancestors:
            errors.append(f"Cycle detected: node {node_id} is its own ancestor")

        try:
            child_time = datetime.fromisoformat(node.timestamp)
        except (ValueError, TypeError):
            errors.append(f"Node {node_id}: invalid timestamp {node.timestamp!r}")
            child_time = None

        if child_time is not None:
            for parent_id in node.parent_nodes:
                parent = self.nodes.get(parent_id)
                if not parent:
                    continue
                try:
                    parent_time = datetime.fromisoformat(parent.timestamp)
                except (ValueError, TypeError):
                    errors.append(f"Node {parent_id}: invalid timestamp {parent.timestamp!r}")
                    continue

                if parent_time > child_time:
                    errors.append(
                        f"Timestamp violation: parent {parent_id} "
                        f"({parent.timestamp}) > child {node_id} ({node.timestamp})"
                    )

        return len(errors) == 0, errors

    def compute_trace_hash(self) -> str:
        """Compute a global hash of the entire trace.

        Incorporates complete node contents:
        - node_id
        - parent_nodes (sorted)
        - artifact_type
        - artifact_name
        - sha256
        - metadata
        """
        node_hashes = []
        for node_id in sorted(self.nodes.keys()):
            node = self.nodes[node_id]
            complete_data = {
                "node_id": node.node_id,
                "parent_nodes": sorted(node.parent_nodes),
                "artifact_type": node.artifact_type.value,
                "artifact_name": node.artifact_name,
                "sha256": node.sha256,
                "metadata": dict(node.metadata),
            }
            node_hashes.append(canonical_hash(complete_data))

        combined = "".join(sorted(node_hashes))
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for JSON storage."""
        return {
            "schema_version": self.schema_version,
            "scenario_id": self.scenario_id,
            "trace_hash": self.compute_trace_hash(),
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "summary": {
                "total_nodes": len(self.nodes),
                "source_nodes": len(self.get_source_nodes()),
                "sink_nodes": len(self.get_sink_nodes()),
            },
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CausalTrace:
        """Deserialize from dictionary."""
        nodes = {
            nid: CausalTraceNode.from_dict(n)
            for nid, n in data.get("nodes", {}).items()
        }
        return cls(
            nodes=nodes,
            scenario_id=data.get("scenario_id", ""),
        )

    @classmethod
    def from_json(cls, json_str: str) -> CausalTrace:
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(json_str))