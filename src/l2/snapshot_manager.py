"""SolTwin v9.1 — Graph Snapshot Manager
Versioned, canonical graph snapshots.
MEDIUM FIX: Node type validation uses configurable registry, not hardcoded list.
"""

import hashlib
import json
import logging
import pickle
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GraphSnapshot:
    """Canonical graph snapshot per Bible v9.1 Schema 2."""
    snapshot_id: str
    snapshot_type: str
    slot_range: Tuple[int, int]
    epoch_range: Tuple[int, int]
    timestamp: datetime
    graph_schema_version: str
    feature_registry_version: str
    l1_schema_version: str
    graph: Any
    node_counts: Dict[str, int]
    edge_counts: Dict[str, int]
    node_features: Dict[str, List[str]]
    edge_features: Dict[str, List[str]]
    l1_summary: Dict[str, Any]
    source_snapshots: List[str]
    l0_provenance: str
    l1_provenance: str
    validation_status: str
    validation_errors: List[str]
    checksum: str


class SnapshotManager:
    """Manages versioned graph snapshots."""

    # MEDIUM FIX: Configurable node type registry
    # Can be extended with new types without code changes
    DEFAULT_NODE_TYPES = {"validator", "fork", "block", "cluster", "asn", "region"}

    def __init__(self, store_dir: Path, graph_schema_version: str = "l2_v2.1",
                 allowed_node_types: Optional[Set[str]] = None):
        self._store_dir = Path(store_dir)
        self._store_dir.mkdir(parents=True, exist_ok=True)
        self._snapshots_dir = self._store_dir / "snapshots"
        self._snapshots_dir.mkdir(exist_ok=True)
        self._timeline_path = self._store_dir / "timeline.json"
        self._manifest_path = self._store_dir / "manifest.json"
        self._graph_schema_version = graph_schema_version
        self._allowed_node_types = allowed_node_types or self.DEFAULT_NODE_TYPES
        self._timeline: List[Dict] = []
        self._manifest: Dict[str, Any] = {"snapshots": []}
        self._load_index()

    def _load_index(self) -> None:
        if self._timeline_path.exists():
            with open(self._timeline_path, "r") as f:
                self._timeline = json.load(f).get("timeline", [])
        if self._manifest_path.exists():
            with open(self._manifest_path, "r") as f:
                self._manifest = json.load(f)

    def _save_index(self) -> None:
        with open(self._timeline_path, "w") as f:
            json.dump({"timeline": self._timeline}, f, indent=2)
        with open(self._manifest_path, "w") as f:
            json.dump(self._manifest, f, indent=2)

    def create_snapshot(
        self,
        slot: int,
        graph: nx.Graph,
        snapshot_type: str = "fast",
        l1_summary: Optional[Dict] = None,
        source_snapshots: Optional[List[str]] = None,
        l0_provenance: str = "",
        l1_provenance: str = "",
    ) -> GraphSnapshot:
        snapshot_id = f"snap_{uuid.uuid4().hex[:12]}"

        node_counts = {}
        for n in graph.nodes():
            node_type = graph.nodes[n].get("type", "unknown")
            node_counts[node_type] = node_counts.get(node_type, 0) + 1

        edge_counts = {"total": graph.number_of_edges()}

        graph_bytes = pickle.dumps(graph)
        metadata = {
            "snapshot_id": snapshot_id,
            "slot": slot,
            "type": snapshot_type,
            "node_counts": node_counts,
            "edge_counts": edge_counts,
        }
        checksum = self._compute_checksum(graph_bytes, metadata)

        validation_status, validation_errors = self._validate_snapshot(graph, metadata)

        snapshot = GraphSnapshot(
            snapshot_id=snapshot_id,
            snapshot_type=snapshot_type,
            slot_range=(slot, slot),
            epoch_range=(slot // 432000, slot // 432000),
            timestamp=datetime.now(timezone.utc),
            graph_schema_version=self._graph_schema_version,
            feature_registry_version="features_v1.0",
            l1_schema_version="l1_v1.0",
            graph=graph,
            node_counts=node_counts,
            edge_counts=edge_counts,
            node_features={},
            edge_features={},
            l1_summary=l1_summary or {},
            source_snapshots=source_snapshots or [],
            l0_provenance=l0_provenance,
            l1_provenance=l1_provenance,
            validation_status=validation_status,
            validation_errors=validation_errors,
            checksum=checksum,
        )

        self._store_snapshot(snapshot, graph_bytes)

        self._timeline.append({
            "slot": slot,
            "snapshot_id": snapshot_id,
            "type": snapshot_type,
        })
        self._manifest["snapshots"].append({
            "snapshot_id": snapshot_id,
            "slot": slot,
            "type": snapshot_type,
            "timestamp": snapshot.timestamp.isoformat(),
            "checksum": checksum,
            "validation_status": validation_status,
        })
        self._save_index()

        logger.info("Snapshot created: %s (slot=%s, nodes=%s, edges=%s, status=%s)",
                    snapshot_id, slot, node_counts, edge_counts, validation_status)

        return snapshot

    def _store_snapshot(self, snapshot: GraphSnapshot, graph_bytes: bytes) -> None:
        base = self._snapshots_dir / snapshot.snapshot_id

        with open(f"{base}.pkl", "wb") as f:
            f.write(graph_bytes)

        metadata = {
            "snapshot_id": snapshot.snapshot_id,
            "snapshot_type": snapshot.snapshot_type,
            "slot_range": list(snapshot.slot_range),
            "epoch_range": list(snapshot.epoch_range),
            "timestamp": snapshot.timestamp.isoformat(),
            "graph_schema_version": snapshot.graph_schema_version,
            "feature_registry_version": snapshot.feature_registry_version,
            "l1_schema_version": snapshot.l1_schema_version,
            "node_counts": snapshot.node_counts,
            "edge_counts": snapshot.edge_counts,
            "node_features": snapshot.node_features,
            "edge_features": snapshot.edge_features,
            "l1_summary": snapshot.l1_summary,
            "source_snapshots": snapshot.source_snapshots,
            "l0_provenance": snapshot.l0_provenance,
            "l1_provenance": snapshot.l1_provenance,
            "validation_status": snapshot.validation_status,
            "validation_errors": snapshot.validation_errors,
            "checksum": snapshot.checksum,
        }
        with open(f"{base}.json", "w") as f:
            json.dump(metadata, f, indent=2)

        with open(f"{base}.checksum", "w") as f:
            f.write(snapshot.checksum)

    def _compute_checksum(self, graph_bytes: bytes, metadata: Dict) -> str:
        h = hashlib.sha256()
        h.update(graph_bytes)
        h.update(json.dumps(metadata, sort_keys=True).encode())
        return h.hexdigest()

    def _validate_snapshot(self, graph: nx.Graph, metadata: Dict) -> Tuple[str, List[str]]:
        """Validate snapshot before storage (strengthened per reviewer)."""
        errors = []

        if graph.number_of_nodes() == 0:
            errors.append("Graph has no nodes")

        # Check edge connectivity
        for edge in graph.edges():
            u, v = edge
            if not graph.has_node(u):
                errors.append(f"Edge references missing node: {u}")
            if not graph.has_node(v):
                errors.append(f"Edge references missing node: {v}")

        # MEDIUM FIX: Use configurable node type registry
        for n in graph.nodes():
            node_type = graph.nodes[n].get("type")
            if node_type not in self._allowed_node_types:
                errors.append(f"Node {n} has unregistered type: {node_type}")

        # Check edge weights
        for u, v, data in graph.edges(data=True):
            if "weight" not in data:
                errors.append(f"Edge ({u}, {v}) missing weight")

        status = "VALID" if not errors else "INVALID"
        return status, errors

    def get_snapshot(self, snapshot_id: str) -> Optional[GraphSnapshot]:
        base = self._snapshots_dir / snapshot_id
        if not base.with_suffix(".json").exists():
            return None

        with open(f"{base}.json", "r") as f:
            metadata = json.load(f)

        with open(f"{base}.pkl", "rb") as f:
            graph = pickle.load(f)

        return GraphSnapshot(
            snapshot_id=metadata["snapshot_id"],
            snapshot_type=metadata["snapshot_type"],
            slot_range=tuple(metadata["slot_range"]),
            epoch_range=tuple(metadata["epoch_range"]),
            timestamp=datetime.fromisoformat(metadata["timestamp"]),
            graph_schema_version=metadata["graph_schema_version"],
            feature_registry_version=metadata["feature_registry_version"],
            l1_schema_version=metadata["l1_schema_version"],
            graph=graph,
            node_counts=metadata["node_counts"],
            edge_counts=metadata["edge_counts"],
            node_features=metadata.get("node_features", {}),
            edge_features=metadata.get("edge_features", {}),
            l1_summary=metadata.get("l1_summary", {}),
            source_snapshots=metadata.get("source_snapshots", []),
            l0_provenance=metadata.get("l0_provenance", ""),
            l1_provenance=metadata.get("l1_provenance", ""),
            validation_status=metadata["validation_status"],
            validation_errors=metadata.get("validation_errors", []),
            checksum=metadata["checksum"],
        )

    def get_snapshot_at_slot(self, slot: int) -> Optional[GraphSnapshot]:
        candidates = [t for t in self._timeline if t["slot"] <= slot]
        if not candidates:
            return None
        latest = max(candidates, key=lambda x: x["slot"])
        return self.get_snapshot(latest["snapshot_id"])

    def get_temporal_chain(self, start_slot: int, end_slot: int) -> List[GraphSnapshot]:
        ids = [t["snapshot_id"] for t in self._timeline
               if start_slot <= t["slot"] <= end_slot]
        return [s for s in (self.get_snapshot(sid) for sid in ids) if s is not None]

    def list_snapshots(self, slot_range: Optional[Tuple[int, int]] = None,
                       snapshot_type: Optional[str] = None) -> List[str]:
        results = []
        for entry in self._manifest.get("snapshots", []):
            if slot_range and not (slot_range[0] <= entry["slot"] <= slot_range[1]):
                continue
            if snapshot_type and entry["type"] != snapshot_type:
                continue
            results.append(entry["snapshot_id"])
        return results