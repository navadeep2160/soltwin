"""
SolTwin v9.1 — Subgraph Builder (Per-Slot Graphs for GIN)

Replaces the old global 64K-node padded graph with clean per-slot subgraphs.
Each subgraph contains only validators that voted in that slot.

Output: PyTorch Geometric Data object per slot, or a plain dict if PyG
is not installed.

Graph structure:
- Nodes = validators that voted in the slot
- Edges = complete graph (all voters connected to each other)
  Rationale: consensus is a collective decision; every voter influences
  every other voter through the gossip network.
- Node features = [stake_norm, latency_norm, skip_rate, voted_dominant_hash]
- Graph features = vector of L1 features for graph-level classification
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.core.models import L0Record, L1Record

logger = logging.getLogger(__name__)

# Try to import PyG; fall back to dict output if unavailable
try:
    import torch
    from torch_geometric.data import Data
    HAS_PYG = True
except ImportError:
    HAS_PYG = False
    logger.warning("PyTorch Geometric not installed. SubgraphBuilder returns dicts.")


class SubgraphBuilder:
    """Builds one graph per slot for GIN training/inference."""

    def __init__(self, max_latency_ms: float = 5000.0):
        """
        Args:
            max_latency_ms: Cap for latency normalization (default 5s).
        """
        self.max_latency_ms = max_latency_ms

    def build(
        self,
        l0: L0Record,
        l1: L1Record,
        label: Optional[int] = None,
    ) -> Dict:
        """
        Build a per-slot subgraph.

        Args:
            l0: L0 record for the slot.
            l1: L1 record for the slot.
            label: Optional attack label (0=normal, 1=attack).

        Returns:
            PyG Data object if available, else a plain dict with the same
            fields (x, edge_index, graph_features, slot, num_nodes, label).
        """
        vote_txs = l0.vote_txs
        num_nodes = len(vote_txs)

        if num_nodes == 0:
            # Empty slot: return minimal graph with 1 dummy node
            return self._build_empty_graph(l0.slot, l1, label)

        # Determine dominant hash for binary node feature
        dominant_hash = ""
        if l1.stake_weighted_votes:
            dominant_hash = max(
                l1.stake_weighted_votes,
                key=l1.stake_weighted_votes.get,
            )

        # Build node features and mapping
        node_features: List[List[float]] = []
        node_map: Dict[str, int] = {}  # vote_account -> node_idx

        # Normalize stake by total voting stake in this slot
        total_voter_stake = sum(tx.stake for tx in vote_txs)

        for i, tx in enumerate(vote_txs):
            node_map[tx.vote_account] = i

            # Feature 1: stake normalized by total voting stake
            stake_norm = tx.stake / total_voter_stake if total_voter_stake > 0 else 0.0

            # Feature 2: latency normalized (capped)
            latency_norm = min(tx.latency_ms / self.max_latency_ms, 1.0)

            # Feature 3: skip rate (already 0-1)
            skip_rate = tx.skip_rate

            # Feature 4: voted for dominant hash (binary)
            voted_dominant = 1.0 if tx.vote_hash == dominant_hash else 0.0

            node_features.append([stake_norm, latency_norm, skip_rate, voted_dominant])

        # Build edges: complete graph among all voters
        edge_list: List[Tuple[int, int]] = []
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                edge_list.append((i, j))
                edge_list.append((j, i))

        if not edge_list:
            # Single voter: self-loop
            edge_list = [(0, 0)]

        # Build graph-level feature vector from L1
        graph_features = self._build_graph_features(l1)

        # Convert to tensors if PyG available
        if HAS_PYG:
            x = torch.tensor(node_features, dtype=torch.float)
            edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
            g_feat = torch.tensor(graph_features, dtype=torch.float)
            y = torch.tensor([label if label is not None else 0], dtype=torch.long)

            return Data(
                x=x,
                edge_index=edge_index,
                graph_features=g_feat,
                slot=l0.slot,
                num_nodes=num_nodes,
                vote_accounts=list(node_map.keys()),
                y=y,
            )
        else:
            return {
                "x": np.array(node_features, dtype=np.float32),
                "edge_index": np.array(edge_list, dtype=np.int64).T,
                "graph_features": np.array(graph_features, dtype=np.float32),
                "slot": l0.slot,
                "num_nodes": num_nodes,
                "vote_accounts": list(node_map.keys()),
                "label": label if label is not None else 0,
            }

    def _build_empty_graph(
        self, slot: int, l1: L1Record, label: Optional[int]
    ) -> Dict:
        """Build a minimal graph for empty slots (no votes)."""
        node_features = [[0.0, 0.0, 0.0, 0.0]]  # 1 dummy node
        edge_list = [(0, 0)]  # self-loop
        graph_features = self._build_graph_features(l1)

        if HAS_PYG:
            return Data(
                x=torch.tensor(node_features, dtype=torch.float),
                edge_index=torch.tensor(edge_list, dtype=torch.long).t().contiguous(),
                graph_features=torch.tensor(graph_features, dtype=torch.float),
                slot=slot,
                num_nodes=1,
                vote_accounts=[],
                y=torch.tensor([label if label is not None else 0], dtype=torch.long),
            )
        else:
            return {
                "x": np.array(node_features, dtype=np.float32),
                "edge_index": np.array(edge_list, dtype=np.int64).T,
                "graph_features": np.array(graph_features, dtype=np.float32),
                "slot": slot,
                "num_nodes": 1,
                "vote_accounts": [],
                "label": label if label is not None else 0,
            }

    @staticmethod
    def _build_graph_features(l1: L1Record) -> List[float]:
        """Build a fixed-length vector of graph-level features from L1."""
        # All features normalized to roughly 0-1 range
        return [
            l1.vote_count / 1000.0,
            l1.validator_participation,
            l1.voting_set_gini,
            l1.latency_mean / 1000.0,
            l1.latency_p95 / 5000.0,
            l1.leader_share,
            l1.skip_rate_mean,
            l1.vote_effectiveness_proxy,
            l1.missing_validator_count / 1000.0,
            l1.vote_to_tx_ratio,
            l1.largest_fork_stake_share,
            l1.empty_slot_rate,
            min(l1.consecutive_empty / 10.0, 1.0),
            l1.vote_hash_diversity / 100.0,
            l1.vote_count_zscore,
            l1.participation_zscore,
            l1.latency_zscore,
        ]

    def build_batch(
        self,
        l0_records: List[L0Record],
        l1_records: List[L1Record],
        labels: Optional[List[int]] = None,
    ) -> List[Dict]:
        """Build a batch of subgraphs."""
        if labels is None:
            labels = [None] * len(l0_records)
        return [
            self.build(l0, l1, label)
            for l0, l1, label in zip(l0_records, l1_records, labels)
        ]