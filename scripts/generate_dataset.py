"""
SolTwin v10 — Integration Script
Wires the new scenario engine into your existing L0→L1→L2 pipeline.

This is NOT a module to import. It is a runnable script demonstrating
the exact integration points with your working code.

Prerequisites (your existing code, verified working):
  - src.l0.extractor.L0Extractor
  - src.l1.engine.L1Engine
  - src.graph.subgraph_builder.SubgraphBuilder
  - src.core.models.L0Record, L1Record

New code (the 6 files you just saved):
  - src.scenario_engine.attack_catalog
  - src.scenario_engine.mutation_ops
  - src.scenario_engine.invariant_checker
  - src.scenario_engine.label_generator
  - src.scenario_engine.training_exporter
"""

import sys
import logging
from pathlib import Path

# Ensure ~/solana is on path (adjust if your analytics layer lives elsewhere)
PROJECT_ROOT = Path("/home/navadeep2160/solana")
sys.path.insert(0, str(PROJECT_ROOT))

from src.l0.extractor import L0Extractor
from src.l1.engine import L1Engine
from src.graph.subgraph_builder import SubgraphBuilder

from src.scenario_engine.label_generator import LabelGenerator
from src.scenario_engine.training_exporter import TrainingExporter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("integration")


def main():
    # --------------------------------------------------------------------------
    # STEP 1: Extract healthy L0 records from live data
    # --------------------------------------------------------------------------
    logger.info("STEP 1: Extracting healthy L0 records...")
    extractor = L0Extractor(use_paths_yaml=False)

    # Use the same safe query range as your verification script
    bounds = extractor.get_vote_bounds()
    safe_end = bounds[1] - 50
    safe_start = safe_end - 500  # 500 slots = ~3.3 minutes of data

    healthy_records = []
    for chunk in extractor.extract_slot_range(safe_start, safe_end, chunk_size=50):
        healthy_records.extend(chunk)

    logger.info("Extracted %s healthy L0 records (slots %s - %s)",
                len(healthy_records), safe_start, safe_end)

    # --------------------------------------------------------------------------
    # STEP 2: Initialize L1 engine and SubgraphBuilder
    # --------------------------------------------------------------------------
    logger.info("STEP 2: Initializing L1 engine and SubgraphBuilder...")
    tv = extractor.get_total_validators()
    ts = extractor.get_total_network_stake()
    l1_engine = L1Engine(total_validators=tv, total_network_stake=ts)
    builder = SubgraphBuilder()

    # --------------------------------------------------------------------------
    # STEP 3: Generate Tier 1 graphs (healthy only, unsupervised)
    # --------------------------------------------------------------------------
    logger.info("STEP 3: Generating Tier 1 graphs (healthy only)...")
    gen = LabelGenerator(l1_engine, builder)

    tier1_graphs = []
    tier1_slots = []
    for graph, label, severity, slot in gen.generate_tier1_batch(healthy_records[:100]):
        tier1_graphs.append(graph)
        tier1_slots.append(slot)

    logger.info("Tier 1: %s healthy graphs", len(tier1_graphs))

    # --------------------------------------------------------------------------
    # STEP 4: Generate Tier 2 graphs (mixed healthy + attack, supervised)
    # --------------------------------------------------------------------------
    logger.info("STEP 4: Generating Tier 2 graphs (mixed)...")
    # n_attack_per_family=10 × 6 families × 3 severities = 180 attack graphs
    # + 180 healthy = 360 total Tier 2 graphs
    tier2_graphs = []
    tier2_labels = []
    tier2_severities = []
    tier2_slots = []

    for graph, label, severity, slot in gen.generate_tier2_batch(
        healthy_records,
        n_attack_per_family=10,
        seed=42,
    ):
        tier2_graphs.append(graph)
        tier2_labels.append(label)
        tier2_severities.append(severity)
        tier2_slots.append(slot)

    logger.info("Tier 2: %s total graphs", len(tier2_graphs))

    # --------------------------------------------------------------------------
    # STEP 5: Export to training_dataset.pt
    # --------------------------------------------------------------------------
    logger.info("STEP 5: Exporting dataset...")
    exporter = TrainingExporter()
    exporter.add_tier1_graphs(tier1_graphs, tier1_slots)
    exporter.add_tier2_graphs(tier2_graphs, tier2_labels, tier2_severities, tier2_slots)

    output_path = "/mnt/d/soltwin-data/processed/training_dataset.pt"
    exporter.save(output_path)

    # --------------------------------------------------------------------------
    # STEP 6: Verify load
    # --------------------------------------------------------------------------
    logger.info("STEP 6: Verifying saved dataset...")
    loaded = TrainingExporter.load(output_path)
    meta = loaded["metadata"]
    logger.info("Verification: Tier1=%s, Tier2=%s (train=%s, val=%s, test=%s)",
                meta["tier1_count"],
                meta["tier2_count"],
                meta["tier2_train"],
                meta["tier2_val"],
                meta["tier2_test"])

    extractor.close()
    logger.info("Integration complete. Dataset saved to: %s", output_path)


if __name__ == "__main__":
    main()