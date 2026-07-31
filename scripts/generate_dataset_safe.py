"""
SolTwin v10 — Integration Script (Robust Version)
Verifies vote data exists before building graphs. Falls back to known range.
"""

import sys
import glob
import logging
from pathlib import Path

PROJECT_ROOT = Path("/home/navadeep2160/solana")
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.l0.extractor import L0Extractor
from src.l1.engine import L1Engine
from src.graph.subgraph_builder import SubgraphBuilder
from src.scenario_engine.label_generator import LabelGenerator
from src.scenario_engine.training_exporter import TrainingExporter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("integration")

RAW_DIR = "/mnt/d/soltwin-data/raw/votes"

# Known working range from verify_pipeline.py
FALLBACK_START = 436001578
FALLBACK_END = 436001678


def find_slot_range_with_votes():
    """
    Find a slot range that DEFINITELY has vote data.
    Strategy: Check recent batch files, fall back to known range.
    """
    files = glob.glob(f"{RAW_DIR}/*.parquet")
    files.sort(key=lambda x: Path(x).stat().st_mtime, reverse=True)

    # Check 30 most recent files for one with >1000 rows (batch file, not vote_stream)
    for f in files[:30]:
        try:
            df = pd.read_parquet(f)
            if len(df) > 1000 and 'slot' in df.columns:
                max_slot = int(df['slot'].max())
                min_slot = int(df['slot'].min())
                # Batch files span ~750 slots
                if max_slot - min_slot >= 100:
                    return max_slot - 150, max_slot - 50
        except Exception:
            continue

    logger.warning("No recent batch files found, using fallback range")
    return FALLBACK_START, FALLBACK_END


def main():
    logger.info("STEP 0: Finding slot range with verified vote data...")
    safe_start, safe_end = find_slot_range_with_votes()
    logger.info("Query range: %s - %s", safe_start, safe_end)

    logger.info("STEP 1: Extracting healthy L0 records...")
    extractor = L0Extractor(use_paths_yaml=False)

    healthy_records = []
    for chunk in extractor.extract_slot_range(safe_start, safe_end, chunk_size=50):
        healthy_records.extend(chunk)

    total_votes = sum(len(r.vote_txs) for r in healthy_records)
    logger.info("Extracted %s L0 records with %s total votes", len(healthy_records), total_votes)

    # CRITICAL: If 0 votes, abort and use fallback
    if total_votes == 0:
        logger.warning("0 votes in primary range. Using fallback range %s-%s", FALLBACK_START, FALLBACK_END)
        healthy_records = []
        for chunk in extractor.extract_slot_range(FALLBACK_START, FALLBACK_END, chunk_size=50):
            healthy_records.extend(chunk)
        total_votes = sum(len(r.vote_txs) for r in healthy_records)
        logger.info("Fallback: %s L0 records with %s total votes", len(healthy_records), total_votes)

    if total_votes == 0:
        logger.error("CRITICAL: 0 votes in fallback range too. Collectors may be broken.")
        extractor.close()
        return

    avg_votes = total_votes / len(healthy_records) if healthy_records else 0
    logger.info("Average votes per slot: %.0f", avg_votes)

    logger.info("STEP 2: Initializing L1 engine and SubgraphBuilder...")
    tv = extractor.get_total_validators()
    ts = extractor.get_total_network_stake()
    l1_engine = L1Engine(total_validators=tv, total_network_stake=ts)
    builder = SubgraphBuilder()

    logger.info("STEP 3: Generating Tier 1 graphs (healthy only)...")
    gen = LabelGenerator(l1_engine, builder)

    tier1_graphs = []
    tier1_slots = []
    for graph, label, severity, slot in gen.generate_tier1_batch(healthy_records[:100]):
        tier1_graphs.append(graph)
        tier1_slots.append(slot)
    logger.info("Tier 1: %s healthy graphs", len(tier1_graphs))

    logger.info("STEP 4: Generating Tier 2 graphs (mixed)...")
    tier2_graphs = []
    tier2_labels = []
    tier2_severities = []
    tier2_slots = []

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
