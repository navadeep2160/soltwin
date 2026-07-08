"""
SolTwin v8.1 — L2 Fast Builder
Builds PyG HeteroData graphs every N slots from L1 records.
"""

import logging
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from src.core.models import L1Record, L2Record
from src.utils.config_loader import get_config

logger = logging.getLogger(__name__)


class L2FastBuilder:
    """Build consensus graphs at configurable intervals."""

    def __init__(self, interval: Optional[int] = None):
        self.config = get_config()
        self.interval = interval or self.config.features.l2_graph_interval
        self._validator_index: Dict[str, int] = {}
        self._next_validator_idx: int = 0

    def _get_validator_idx(self, validator: str) -> int:
        """Get or create numeric index for validator."""
        if validator not in self._validator_index:
            self._validator_index[validator] = self._next_validator_idx
            self._next_validator_idx += 1
        return self._validator_index[validator]

    def _build_vote_graph(self, l1_records: List[L1Record]) -> nx.DiGraph:
        """Build directed vote graph from L1 records in window."""
        G = nx.DiGraph()

        for l1 in l1_records:
            # Add slot node
            slot_node = f"slot_{l1.slot}"
            G.add_node(slot_node, node_type="slot", slot=l1.slot)

            # Add edges from validators to their voted hashes
            for vote_hash, stake in l1.stake_weighted_votes.items():
                hash_node = f"hash_{vote_hash[:16]}"
                if not G.has_node(hash_node):
                    G.add_node(hash_node, node_type="hash", hash=vote_hash)

                # Edge: slot -> hash (weighted by stake)
                if G.has_edge(slot_node, hash_node):
                    G[slot_node][hash_node]["weight"] += stake
                else:
                    G.add_edge(slot_node, hash_node, weight=stake)

        return G

    def _compute_vote_concentration(self, l1: L1Record) -> float:
        """Max stake on single hash / total voting stake."""
        if not l1.stake_weighted_votes:
            return 0.0
        total = sum(l1.stake_weighted_votes.values())
        if total == 0:
            return 0.0
        return max(l1.stake_weighted_votes.values()) / total

    def _compute_vote_entropy(self, l1: L1Record) -> float:
        """Shannon entropy of vote distribution, bits."""
        if not l1.stake_weighted_votes:
            return 0.0
        total = sum(l1.stake_weighted_votes.values())
        if total == 0:
            return 0.0
        probs = np.array(list(l1.stake_weighted_votes.values())) / total
        probs = probs[probs > 0]  # Remove zeros
        return float(-np.sum(probs * np.log2(probs)))

    def _compute_fork_depth(self, l1_records: List[L1Record]) -> int:
        """Max fork count in window."""
        return max((l1.fork_count for l1 in l1_records), default=0)

    def _compute_fork_lifetime(self, l1_records: List[L1Record]) -> int:
        """Slots from first fork emergence to resolution."""
        fork_slots = [l1.slot for l1 in l1_records if l1.fork_count > 1]
        if not fork_slots:
            return 0
        return max(fork_slots) - min(fork_slots) + 1

    def _compute_dominant_fork_ratio(self, l1: L1Record) -> float:
        """Stake on dominant hash / total voting stake."""
        return self._compute_vote_concentration(l1)

    def _compute_validator_influence(self, G: nx.DiGraph) -> Dict[str, float]:
        """Eigenvector centrality for validator nodes."""
        try:
            centrality = nx.eigenvector_centrality_numpy(G, weight="weight", max_iter=100)
            # Extract validator scores (slot nodes represent validator activity)
            return {
                node: score for node, score in centrality.items()
                if node.startswith("slot_")
            }
        except (nx.PowerIterationFailedConvergence, nx.AmbiguousSolution):
            logger.warning("Eigenvector centrality failed, using degree centrality")
            centrality = nx.degree_centrality(G)
            return {
                node: score for node, score in centrality.items()
                if node.startswith("slot_")
            }

    def build_l2(self, slot: int, l1_window: List[L1Record]) -> L2Record:
        """Build L2 metrics for a slot from L1 window."""
        if not l1_window:
            raise ValueError("Empty L1 window")

        # Current slot L1 (last in window, assuming sorted)
        current_l1 = l1_window[-1]

        # Vote graph for structural metrics
        G = self._build_vote_graph(l1_window)

        # Compute metrics
        vote_concentration = self._compute_vote_concentration(current_l1)
        vote_entropy = self._compute_vote_entropy(current_l1)
        fork_lifetime = self._compute_fork_lifetime(l1_window)
        fork_depth = self._compute_fork_depth(l1_window)
        dominant_fork_ratio = self._compute_dominant_fork_ratio(current_l1)
        validator_influence = self._compute_validator_influence(G)

        # Geographic concentration: placeholder (requires ASN data)
        geographic_concentration = 0.0  # Filled by slow engine

        # Version clustering: placeholder (requires version data)
        version_clustering = 0.0  # Filled by slow engine

        return L2Record(
            slot=slot,
            vote_concentration=vote_concentration,
            vote_entropy=vote_entropy,
            fork_lifetime=fork_lifetime,
            fork_depth=fork_depth,
            dominant_fork_ratio=dominant_fork_ratio,
            validator_influence=validator_influence,
            geographic_concentration=geographic_concentration,
            version_clustering=version_clustering,
        )

    def to_hetero_data(self, l1_window: List[L1Record]) -> HeteroData:
        """Convert L1 window to PyG HeteroData."""
        data = HeteroData()

        # Collect unique validators, hashes, slots
        validators: set = set()
        hashes: set = set()
        slots: set = set()

        for l1 in l1_window:
            slots.add(l1.slot)
            for vh in l1.stake_weighted_votes.keys():
                hashes.add(vh[:16])

        # Node features: simple embeddings (will be learned by VGAE/HGT)
        data["slot"].x = torch.randn(len(slots), 16)
        data["hash"].x = torch.randn(len(hashes), 16)

        # Edge index: slot -> hash (vote relationships)
        slot_idx = {s: i for i, s in enumerate(sorted(slots))}
        hash_idx = {h: i for i, h in enumerate(sorted(hashes))}

        edge_list = []
        edge_weights = []

        for l1 in l1_window:
            s_idx = slot_idx[l1.slot]
            for vh, stake in l1.stake_weighted_votes.items():
                h_idx = hash_idx.get(vh[:16])
                if h_idx is not None:
                    edge_list.append([s_idx, h_idx])
                    edge_weights.append(float(stake))

        if edge_list:
            data["slot", "votes_for", "hash"].edge_index = torch.tensor(edge_list).t().contiguous()
            data["slot", "votes_for", "hash"].edge_weight = torch.tensor(edge_weights)

        return data

    def build_batch(self, l1_records: List[L1Record]) -> List[L2Record]:
        """Build L2 records at intervals from sorted L1 records."""
        sorted_l1 = sorted(l1_records, key=lambda r: r.slot)
        l2_records = []

        for i in range(0, len(sorted_l1), self.interval):
            window = sorted_l1[i:i + self.interval]
            slot = window[-1].slot
            try:
                l2 = self.build_l2(slot, window)
                l2_records.append(l2)
            except Exception as e:
                logger.error(f"L2 build failed at slot {slot}: {e}")
                continue

        logger.info(f"Built {len(l2_records)} L2 records from {len(sorted_l1)} L1 records")
        return l2_records