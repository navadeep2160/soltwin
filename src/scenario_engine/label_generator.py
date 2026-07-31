"""
SolTwin v10 — Label Generator
Orchestrator: healthy L0Record → mutate → invariant check → L1 → subgraph → label.

Produces labeled graphs for Tier 1 (healthy-only) and Tier 2 (mixed) training.
"""

import random
import logging
from typing import Iterator, List, Tuple, Optional

from src.core.models import L0Record, L1Record
from src.l1.engine import L1Engine
from src.graph.subgraph_builder import SubgraphBuilder

from src.scenario_engine.attack_catalog import CATALOG, FAMILY_NAMES, SEVERITIES
from src.scenario_engine.mutation_ops import apply_mutation
from src.scenario_engine.invariant_checker import check_invariants

logger = logging.getLogger(__name__)


class LabelGenerator:
    """
    Generates labeled training graphs from healthy L0 records.

    Usage:
        gen = LabelGenerator(l1_engine, subgraph_builder)
        for graph, label, severity, slot in gen.generate_tier2_batch(healthy_records, 100):
            ...
    """

    def __init__(
        self,
        l1_engine: L1Engine,
        subgraph_builder: SubgraphBuilder,
    ):
        self.l1_engine = l1_engine
        self.builder = subgraph_builder

    # --------------------------------------------------------------------------
    # Tier 1: Healthy graphs only (unsupervised autoencoder training)
    # --------------------------------------------------------------------------
    def generate_tier1_batch(
        self,
        healthy_records: List[L0Record],
    ) -> Iterator[Tuple[object, str, str, int]]:
        """
        Yield healthy graphs with label "NORMAL" and severity "none".

        Yields: (graph, label, severity, slot)
        """
        for l0 in healthy_records:
            l1 = self.l1_engine.compute(l0)
            graph = self.builder.build(l0, l1)
            # Attach metadata to graph object if possible
            if hasattr(graph, "slot"):
                graph.slot = l0.slot
            yield graph, "NORMAL", "none", l0.slot

    # --------------------------------------------------------------------------
    # Tier 2: Mixed healthy + attack (supervised classification)
    # --------------------------------------------------------------------------
    def generate_tier2_batch(
        self,
        healthy_records: List[L0Record],
        n_attack_per_family: int,
        seed: int = 42,
    ) -> Iterator[Tuple[object, str, str, int]]:
        """
        Yield a balanced mix of healthy and attack graphs.

        Args:
            healthy_records: Pool of healthy L0Records.
            n_attack_per_family: Number of attack graphs per family per severity.
            seed: RNG seed for reproducibility.

        Yields: (graph, label, severity, slot)
        """
        rng = random.Random(seed)
        record_pool = list(healthy_records)

        # --- Healthy subset (downsampled to match attack volume) ---
        n_attack_total = n_attack_per_family * len(FAMILY_NAMES) * len(SEVERITIES)
        n_healthy = n_attack_total  # 50/50 balance
        healthy_sample = rng.sample(record_pool, min(n_healthy, len(record_pool)))

        for l0 in healthy_sample:
            l1 = self.l1_engine.compute(l0)
            graph = self.builder.build(l0, l1)
            if hasattr(graph, "slot"):
                graph.slot = l0.slot
            yield graph, "NORMAL", "none", l0.slot

        # --- Attack graphs ---
        for family in FAMILY_NAMES:
            for severity in SEVERITIES:
                for i in range(n_attack_per_family):
                    l0 = rng.choice(record_pool)
                    seed_i = seed + hash(f"{family}_{severity}_{i}_{l0.slot}") % 1_000_000

                    # Apply mutation
                    mutated = apply_mutation(l0, family, severity, seed_i)

                    # Check invariants (allow stake changes for STAKE_CONCENTRATION)
                    allow_stake = (family == "STAKE_CONCENTRATION")
                    passed, reason = check_invariants(l0, mutated, allow_stake_changes=allow_stake)
                    if not passed:
                        logger.warning(
                            "Invariant failed for %s/%s on slot %s: %s",
                            family, severity, l0.slot, reason
                        )
                        continue

                    # Compute L1 and build graph
                    l1 = self.l1_engine.compute(mutated)
                    graph = self.builder.build(mutated, l1)
                    if hasattr(graph, "slot"):
                        graph.slot = mutated.slot
                    if hasattr(graph, "scenario_id"):
                        graph.scenario_id = f"{family}_{severity}_{l0.slot}"

                    yield graph, family, severity, mutated.slot

    # --------------------------------------------------------------------------
    # Single-slot attack (for testing / unit tests)
    # --------------------------------------------------------------------------
    def generate_single_attack(
        self,
        l0: L0Record,
        family: str,
        severity: str,
        seed: int = 42,
    ) -> Optional[Tuple[object, str, str, int]]:
        """Generate one labeled attack graph from a single healthy L0Record."""
        mutated = apply_mutation(l0, family, severity, seed)
        allow_stake = (family == "STAKE_CONCENTRATION")
        passed, reason = check_invariants(l0, mutated, allow_stake_changes=allow_stake)
        if not passed:
            logger.warning("Single attack invariant failed: %s", reason)
            return None

        l1 = self.l1_engine.compute(mutated)
        graph = self.builder.build(mutated, l1)
        if hasattr(graph, "slot"):
            graph.slot = mutated.slot
        return graph, family, severity, mutated.slot