"""SolTwin v9.1 — L2 Fast Builder
Graph construction with PageRank, window management, checkpoints.

CRITICAL FIX: Window eviction now tracks slot->edges for precise removal.
Previously: edge_refs decremented globally, corrupting graph over time.
Now: Each slot remembers exactly which edges it added. Only those edges removed.
"""

import logging
import math
import pickle
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

from src.core.models import L1Record, L2Record

logger = logging.getLogger(__name__)


@dataclass
class _EdgeRef:
    count: int
    stake: int


@dataclass
class _SlotEdges:
    """Tracks all edges added by a specific slot."""
    slot: int
    edges: Set[Tuple[str, str]] = field(default_factory=set)
    validators: Set[str] = field(default_factory=set)
    forks: Set[str] = field(default_factory=set)


class L2FastBuilder:
    """Fast graph builder with sliding window and PageRank.

    CRITICAL FIX: Window eviction is now slot-accurate.
    Each slot's edges are tracked separately. Eviction removes only that slot's edges.
    """

    def __init__(
        self,
        window_size: int = 64,
        pagerank_interval: int = 64,
        checkpoint_interval: int = 1000,
        output_dir: str = "store/graphs",
    ):
        self._window_size = window_size
        self._pagerank_interval = pagerank_interval
        self._checkpoint_interval = checkpoint_interval
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

        self._graph: nx.Graph = nx.Graph()

        # CRITICAL FIX: Track edges per slot for precise eviction
        self._slot_edge_map: Dict[int, _SlotEdges] = {}
        self._window_slots: deque = deque()

        # Global edge reference counting (for multi-slot edges)
        self._edge_refs: Dict[Tuple[str, str], _EdgeRef] = {}
        self._forks_global: set = set()

        self._slot_counter = 0
        self._pr_recomputes = 0
        self._graph_dirty = True

        # PageRank cache
        self._pagerank: Dict[str, float] = {}
        self._last_pr_slot = -1

        # Checkpoint rotation
        self._checkpoints: deque = deque(maxlen=5)

    def init_validators(self, stake_map: Dict[str, int]) -> None:
        """Initialize graph with known validators."""
        for validator, stake in stake_map.items():
            if not self._graph.has_node(validator):
                self._graph.add_node(validator, type="validator", stake=stake)
        logger.info("Initialized %s validator nodes", len(stake_map))

    def compute(self, l1: L1Record) -> L2Record:
        """Compute L2 metrics from L1 record."""
        self._slot_counter += 1
        current_slot = l1.slot

        # CRITICAL FIX: Create slot edge tracker BEFORE adding edges
        slot_edges = _SlotEdges(slot=current_slot)
        self._slot_edge_map[current_slot] = slot_edges
        self._window_slots.append(current_slot)

        # Add to graph
        self._add_slot_to_graph(l1, slot_edges)

        # Evict old slots
        def _evict_old_slots(self) -> None:
            print(
                f"[EVICT] window_slots={len(self._window_slots)}, "
                f"edge_map={len(self._slot_edge_map)}, "
                f"graph_nodes={self._graph.number_of_nodes()}, "
                f"graph_edges={self._graph.number_of_edges()}"
            )
    # ... rest of existing code ...
        self._evict_old_slots()

        # Compute PageRank if dirty
        if self._graph_dirty and (self._slot_counter % self._pagerank_interval == 0 or self._slot_counter == 1):
            self._compute_pagerank()

        # Checkpoint
        if self._slot_counter % self._checkpoint_interval == 0:
            self._checkpoint(current_slot)

        # Compute metrics
        return self._compute_metrics(l1)

    def compute_batch(self, l1_records: List[L1Record]) -> List[L2Record]:
        """Compute L2 metrics for a batch."""
        return [self.compute(l1) for l1 in l1_records]

    def _add_slot_to_graph(self, l1: L1Record, slot_edges: _SlotEdges) -> None:
        """Add slot's votes to graph with precise edge tracking.

        CRITICAL FIX: Every edge is recorded in slot_edges for later eviction.
        """
        validator_votes = l1.validator_votes

        for validator, hash_stake in validator_votes.items():
            for hash_val, stake in hash_stake.items():
                key = (validator, hash_val)

                # Track in slot_edges for precise eviction
                slot_edges.edges.add(key)
                slot_edges.validators.add(validator)
                slot_edges.forks.add(hash_val)

                # Add nodes WITH type BEFORE edge
                if not self._graph.has_node(validator):
                    self._graph.add_node(validator, type="validator")
                    self._graph_dirty = True

                if not self._graph.has_node(hash_val):
                    self._graph.add_node(hash_val, type="fork")
                    self._graph_dirty = True
                    self._forks_global.add(hash_val)

                # Add or update edge
                if key not in self._edge_refs:
                    self._edge_refs[key] = _EdgeRef(count=1, stake=stake)
                    self._graph.add_edge(validator, hash_val, weight=stake)
                    self._graph_dirty = True
                else:
                    ref = self._edge_refs[key]
                    if ref.stake != stake:
                        self._graph[validator][hash_val]["weight"] = stake
                        self._graph_dirty = True
                    self._edge_refs[key] = _EdgeRef(count=ref.count + 1, stake=stake)

    def _evict_old_slots(self) -> None:
        """Evict slots outside window using precise slot->edge mapping.

        CRITICAL FIX: Only removes edges that were added by the evicted slot.
        Previously: decremented all edge_refs globally, corrupting graph.
        """
        while len(self._window_slots) > self._window_size:
            old_slot = self._window_slots.popleft()

            if old_slot not in self._slot_edge_map:
                continue

            slot_edges = self._slot_edge_map[old_slot]

            # Remove only edges that THIS slot added
            for key in slot_edges.edges:
                validator, hash_val = key

                if key in self._edge_refs:
                    ref = self._edge_refs[key]
                    if ref.count <= 1:
                        # Last reference - remove edge
                        if self._graph.has_edge(validator, hash_val):
                            self._graph.remove_edge(validator, hash_val)
                            self._graph_dirty = True
                        del self._edge_refs[key]
                    else:
                        # Decrement reference count
                        self._edge_refs[key] = _EdgeRef(count=ref.count - 1, stake=ref.stake)

            # Remove isolated fork nodes
            for fork_hash in slot_edges.forks:
                if (self._graph.has_node(fork_hash) and 
                    self._graph.degree(fork_hash) == 0):
                    self._graph.remove_node(fork_hash)
                    self._forks_global.discard(fork_hash)
                    self._graph_dirty = True

            # Remove isolated validator nodes (only if no other slots use them)
            for validator in slot_edges.validators:
                if (self._graph.has_node(validator) and 
                    self._graph.degree(validator) == 0):
                    # Check if validator appears in any remaining slot
                    still_used = any(
                        validator in self._slot_edge_map[s].validators
                        for s in self._window_slots
                        if s in self._slot_edge_map
                    )
                    if not still_used:
                        self._graph.remove_node(validator)
                        self._graph_dirty = True

            # Clean up slot tracker
            del self._slot_edge_map[old_slot]

    def _compute_pagerank(self) -> None:
        """Compute PageRank with scipy fallback."""
        if not self._graph_dirty:
            return

        try:
            self._pagerank = nx.pagerank(self._graph, weight="weight")
        except ImportError:
            logger.warning("scipy not available, using pure Python PageRank")
            self._pagerank = nx.pagerank(self._graph, weight="weight", tol=1e-3)
        except Exception as e:
            logger.error("PageRank failed: %s", e)
            self._pagerank = {}

        self._last_pr_slot = self._slot_counter
        self._pr_recomputes += 1
        self._graph_dirty = False

        logger.debug("PageRank recomputed: %s nodes", len(self._pagerank))

    def _compute_metrics(self, l1: L1Record) -> L2Record:
        """Compute L2 metrics from graph state."""
        total_stake = sum(l1.stake_weighted_votes.values()) or 1

        vote_concentration = max(l1.stake_weighted_votes.values(), default=0) / total_stake
        vote_entropy = self._compute_entropy(l1.stake_weighted_votes, total_stake)
        fork_entropy = vote_entropy if l1.fork_count > 1 else 0.0
        fork_lifetime = len(self._forks_global)
        chain_depth = l1.parent_slot or 0
        dominant_fork_ratio = vote_concentration

        validator_influence = {
            n: self._pagerank.get(n, 0.0)
            for n in self._graph.nodes()
            if self._graph.nodes[n].get("type") == "validator"
        }

        influence_gini = self._compute_gini(list(validator_influence.values()))
        max_influence = max(validator_influence.values(), default=0.0)
        connected_components = nx.number_connected_components(self._graph) if self._graph.nodes() else 0
        largest_component_ratio = self._compute_largest_component_ratio()

        n = self._graph.number_of_nodes()
        graph_density = (2 * self._graph.number_of_edges()) / (n * (n - 1)) if n > 1 else 0.0
        average_degree = sum(dict(self._graph.degree()).values()) / n if n > 0 else 0.0

        return L2Record(
            slot=l1.slot,
            vote_concentration=vote_concentration,
            vote_entropy=vote_entropy,
            fork_entropy=fork_entropy,
            fork_lifetime=fork_lifetime,
            chain_depth=chain_depth,
            dominant_fork_ratio=dominant_fork_ratio,
            validator_influence=validator_influence,
            influence_gini=influence_gini,
            max_influence=max_influence,
            connected_components=connected_components,
            largest_component_ratio=largest_component_ratio,
            graph_density=graph_density,
            average_degree=average_degree,
            geographic_concentration=0.0,
            version_clustering=0.0,
        )

    @staticmethod
    def _compute_entropy(weights: Dict[str, int], total: int) -> float:
        if total == 0 or not weights:
            return 0.0
        entropy = 0.0
        for w in weights.values():
            if w > 0:
                p = w / total
                entropy -= p * math.log2(p)
        return entropy

    @staticmethod
    def _compute_gini(values: List[float]) -> float:
        if not values or len(values) < 2:
            return 0.0
        n = len(values)
        sorted_vals = sorted(values)
        total = sum(sorted_vals)
        if total == 0:          # <-- ADD THIS LINE
            return 0.0          # <-- ADD THIS LINE
        cumsum = sum((i + 1) * v for i, v in enumerate(sorted_vals))
        return (2 * cumsum) / (n * total) - (n + 1) / n

    def _compute_largest_component_ratio(self) -> float:
        if not self._graph.nodes():
            return 0.0
        components = list(nx.connected_components(self._graph))
        if not components:
            return 0.0
        largest = max(len(c) for c in components)
        return largest / self._graph.number_of_nodes()

    def _checkpoint(self, slot: int) -> None:
        try:
            path = self._output_dir / f"checkpoint_{slot}.pkl"
            with open(path, "wb") as f:
                pickle.dump(self._graph, f)
            self._checkpoints.append(slot)
            for old_slot in list(self._checkpoints)[:-5]:
                old_path = self._output_dir / f"checkpoint_{old_slot}.pkl"
                if old_path.exists():
                    old_path.unlink()
            logger.info("Graph checkpoint: slot=%s, nodes=%s, edges=%s",
                       slot, self._graph.number_of_nodes(), self._graph.number_of_edges())
        except Exception as e:
            logger.error("Checkpoint failed: %s", e)

    def reset(self) -> None:
        self._graph.clear()
        self._slot_edge_map.clear()
        self._window_slots.clear()
        self._edge_refs.clear()
        self._forks_global.clear()
        self._slot_counter = 0
        self._pr_recomputes = 0
        self._graph_dirty = True
        self._pagerank.clear()
        self._last_pr_slot = -1
        logger.info("L2FastBuilder reset complete")