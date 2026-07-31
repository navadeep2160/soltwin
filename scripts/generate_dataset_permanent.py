"""
SolTwin v10 — Permanent Integration Script
Uses DuckDB to find actual slots with votes. No range guessing.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path("/home/navadeep2160/solana")
sys.path.insert(0, str(PROJECT_ROOT))

import logging
from src.l0.extractor import L0Extractor
from src.l1.engine import L1Engine
from src.graph.subgraph_builder import SubgraphBuilder
from src.scenario_engine.label_generator import LabelGenerator
from src.scenario_engine.training_exporter import TrainingExporter
from src.scenario_engine.slot_finder import find_latest_slots_with_votes

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("integration")


def main():
    logger.info("STEP 0: Finding actual latest slots with vote data...")
    start_slot, end_slot, total_votes = find_latest_slots_with_votes(window_size=500)

    if total_votes == 0:
        logger.error("CRITICAL: No vote data found in any parquet files.")
        return

    logger.info("STEP 1: Extracting healthy L0 records from slots %s-%s...", start_slot, end_slot)
    extractor = L0Extractor(use_paths_yaml=False)

    healthy_records = []
    for chunk in extractor.extract_slot_range(start_slot, end_slot, chunk_size=50):
        healthy_records.extend(chunk)

    extracted_votes = sum(len(r.vote_txs) for r in healthy_records)
    logger.info("Extracted %s L0 records with %s total votes", len(healthy_records), extracted_votes)

    if extracted_votes == 0:
        logger.error("CRITICAL: 0 votes after extraction. Slot finder and extractor disagree.")
        extractor.close()
        return

    logger.info("STEP 2: Initializing L1 engine and SubgraphBuilder...")
    tv = extractor.get_total_validators()
    ts = extractor.get_total_network_stake()
    l1_engine = L1Engine(total_validators=tv, total_network_stake=ts)
    builder = SubgraphBuilder()

    logger.info("STEP 3: Generating Tier 1 graphs...")
    gen = LabelGenerator(l1_engine, builder)
    tier1_graphs, tier1_slots = [], []
    for graph, label, severity, slot in gen.generate_tier1_batch(healthy_records[:100]):
        tier1_graphs.append(graph)
        tier1_slots.append(slot)
    logger.info("Tier 1: %s healthy graphs", len(tier1_graphs))

    logger.info("STEP 4: Generating Tier 2 graphs...")
    tier2_graphs, tier2_labels, tier2_severities, tier2_slots = [], [], [], []
    for graph, label, severity, slot in gen.generate_tier2_batch(
        healthy_records, n_attack_per_family=10, seed=42
    ):
        tier2_graphs.append(graph)
        tier2_labels.append(label)
        tier2_severities.append(severity)
        tier2_slots.append(slot)
    logger.info("Tier 2: %s total graphs", len(tier2_graphs))

    logger.info("STEP 5: Exporting dataset...")
    exporter = TrainingExporter()
    exporter.add_tier1_graphs(tier1_graphs, tier1_slots)
    exporter.add_tier2_graphs(tier2_graphs, tier2_labels, tier2_severities, tier2_slots)

    output_path = "/mnt/d/soltwin-data/processed/training_dataset.pt"
    exporter.save(output_path)

    logger.info("STEP 6: Verifying...")
    loaded = TrainingExporter.load(output_path)
    meta = loaded["metadata"]
    logger.info("Verification: Tier1=%s, Tier2=%s (train=%s, val=%s, test=%s)",
                meta["tier1_count"], meta["tier2_count"],
                meta["tier2_train"], meta["tier2_val"], meta["tier2_test"])

    extractor.close()
    logger.info("Complete. Dataset: %s", output_path)


if __name__ == "__main__":
    main()