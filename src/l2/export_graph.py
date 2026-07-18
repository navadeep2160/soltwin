"""SolTwin v9.1 — Production Graph Exporter v1.0

NetworkX → PyG HeteroData with:
- Raw protocol values (no normalization)
- Reverse edges (votes_for + voted_by)
- Separate metadata JSON
- Extensible edge type registry
- Schema versioning
"""

import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import HeteroData

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GraphSchema:
    """Frozen graph schema for versioning."""
    version: str = "v1.0"
    node_types: Tuple[str, ...] = ("validator", "fork")
    edge_types: Tuple[Tuple[str, str, str], ...] = (
        ("validator", "votes_for", "fork"),
        ("fork", "voted_by", "validator"),
    )
    validator_features: Tuple[str, ...] = ("stake", "degree", "participation", "vote_delay", "skip_rate")
    fork_features: Tuple[str, ...] = ("slot", "vote_count", "fork_depth", "age")
    edge_features: Tuple[str, ...] = ("stake", "vote_latency", "vote_count")


class GraphExporter:
    """Export NetworkX graphs to PyG HeteroData. Model-agnostic."""

    SCHEMA = GraphSchema()

    def __init__(self, schema: Optional[GraphSchema] = None):
        self.schema = schema or self.SCHEMA

    def export(
        self,
        nx_graph: nx.Graph,
        slot: int,
        output_dir: Path,
        protocol_features: Optional[Dict] = None,
    ) -> Tuple[Path, Path]:
        """
        Convert NetworkX to HeteroData.

        Returns:
            (pt_path, metadata_path)
        """
        data = HeteroData()

        # --- Node extraction ---
        validators = [n for n, d in nx_graph.nodes(data=True) if d.get("type") == "validator"]
        forks = [n for n, d in nx_graph.nodes(data=True) if d.get("type") == "fork"]

        val_to_idx = {v: i for i, v in enumerate(validators)}
        fork_to_idx = {f: i for i, f in enumerate(forks)}

        # --- Validator node features ---
        # Placeholder: [stake, degree, 0, 0, 0] — protocol features filled later
        val_stakes = np.array([nx_graph.nodes[v].get("stake", 0) for v in validators], dtype=np.float32)
        val_degrees = np.array([nx_graph.degree(v) for v in validators], dtype=np.float32)

        # Placeholder zeros for protocol features not yet available
        num_protocol_features = len(self.schema.validator_features) - 2  # stake, degree already set
        val_placeholder = np.zeros((len(validators), num_protocol_features), dtype=np.float32)

        val_features = np.column_stack([val_stakes, val_degrees, val_placeholder])
        data["validator"].x = torch.from_numpy(val_features)

        # --- Fork node features ---
        # Placeholder: [slot, degree, 0, 0] — protocol features filled later
        fork_slot = np.full(len(forks), slot, dtype=np.float32)
        fork_degrees = np.array([nx_graph.degree(f) for f in forks], dtype=np.float32)
        fork_placeholder = np.zeros((len(forks), len(self.schema.fork_features) - 2), dtype=np.float32)

        fork_features = np.column_stack([fork_slot, fork_degrees, fork_placeholder])
        data["fork"].x = torch.from_numpy(fork_features)

        # --- Forward edges: validator -> fork (votes_for) ---
        forward_edges = []
        forward_attrs = []

        for u, v, d in nx_graph.edges(data=True):
            # Determine direction (validator -> fork)
            if u in val_to_idx and v in fork_to_idx:
                src, dst = val_to_idx[u], fork_to_idx[v]
            elif v in val_to_idx and u in fork_to_idx:
                src, dst = val_to_idx[v], fork_to_idx[u]
            else:
                continue

            forward_edges.append([src, dst])
            # Raw stake weight (NOT normalized)
            raw_stake = float(d.get("weight", 1.0))
            forward_attrs.append([raw_stake, 0.0, 0.0])  # [stake, latency_placeholder, count_placeholder]

        if forward_edges:
            edge_index = torch.tensor(forward_edges, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(forward_attrs, dtype=torch.float32)

            data["validator", "votes_for", "fork"].edge_index = edge_index
            data["validator", "votes_for", "fork"].edge_attr = edge_attr

            # --- Reverse edges: fork -> validator (voted_by) ---
            reverse_edges = [[dst, src] for src, dst in forward_edges]
            reverse_index = torch.tensor(reverse_edges, dtype=torch.long).t().contiguous()

            data["fork", "voted_by", "validator"].edge_index = reverse_index
            data["fork", "voted_by", "validator"].edge_attr = edge_attr.clone()

        # --- Save .pt file ---
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        pt_path = output_dir / f"{slot}.pt"
        torch.save(data, pt_path)

        # --- Save metadata JSON (separate from tensor) ---
        metadata = {
            "schema_version": self.schema.version,
            "exporter_version": "graph_exporter_v1.0",
            "slot": slot,
            "num_validators": len(validators),
            "num_forks": len(forks),
            "num_edges": len(forward_edges),
            "node_types": {nt: data[nt].num_nodes for nt in self.schema.node_types if nt in data.node_types},
            "edge_types": {
                f"{et[0]}__{et[1]}__{et[2]}": data[et].num_edges 
                for et in self.schema.edge_types 
                if et in data.edge_types
            },
            "validator_feature_dim": val_features.shape[1] if val_features.size > 0 else 0,
            "fork_feature_dim": fork_features.shape[1] if fork_features.size > 0 else 0,
            "edge_feature_dim": len(self.schema.edge_features),
            "protocol_features_available": protocol_features is not None,
        }
        meta_path = output_dir / f"{slot}.metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2))

        logger.info(
            "Exported slot=%s: validators=%s forks=%s edges=%s -> %s",
            slot, len(validators), len(forks), len(forward_edges), pt_path
        )

        return pt_path, meta_path


def integrate_into_pipeline(
    pkl_path: Path,
    dataset_output_dir: Path,
    slot: int,
    protocol_features: Optional[Dict] = None,
) -> Tuple[Path, Path]:
    """Hook for dataset pipeline: convert .pkl to .pt inside dataset dir."""
    with open(pkl_path, "rb") as f:
        nx_graph = pickle.load(f)

    graph_dir = Path(dataset_output_dir) / "graph_snapshots"
    exporter = GraphExporter()
    return exporter.export(nx_graph, slot, graph_dir, protocol_features)


def batch_export(
    input_dir: Path,
    output_dir: Path,
    pattern: str = "checkpoint_*.pkl",
) -> List[Tuple[Path, Path]]:
    """Export all .pkl checkpoints in a directory."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    exported = []

    for pkl_file in sorted(input_dir.glob(pattern)):
        try:
            slot = int(pkl_file.stem.split("_")[-1])
            with open(pkl_file, "rb") as f:
                nx_graph = pickle.load(f)
            exporter = GraphExporter()
            paths = exporter.export(nx_graph, slot, output_dir)
            exported.append(paths)
        except Exception as e:
            logger.error("Failed to export %s: %s", pkl_file, e)

    logger.info("Batch export complete: %s/%s files exported", len(exported), len(list(input_dir.glob(pattern))))
    return exported


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) >= 3:
        batch_export(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        batch_export(Path("store/graphs"), Path("data/graph_store"))