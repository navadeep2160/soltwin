"""SolTwin v9.1 — L1 Feature Diagnostic
Inspects vote_delay_variance and consecutive_empty computation.
Run this to find the bug.
"""

import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("l1_diag")

# ------------------------------------------------------------------
# STEP 1: Find feature definitions
# ------------------------------------------------------------------
logger.info("=" * 70)
logger.info("STEP 1: Searching for feature definitions")
logger.info("=" * 70)

import subprocess

def grep_search(pattern: str, path: str = "src"):
    """Run grep to find pattern in codebase."""
    try:
        result = subprocess.run(
            ["grep", "-rn", pattern, path],
            capture_output=True, text=True, cwd=Path(__file__).parent
        )
        return result.stdout.strip().split("\n") if result.stdout.strip() else []
    except Exception as e:
        return [f"Error: {e}"]

# Search for vote_delay_variance
logger.info("\n--- vote_delay_variance ---")
lines = grep_search("vote_delay_variance", "src/l1")
for line in lines[:20]:
    logger.info(f"  {line}")

# Search for consecutive_empty
logger.info("\n--- consecutive_empty ---")
lines = grep_search("consecutive_empty", "src/l1")
for line in lines[:20]:
    logger.info(f"  {line}")

# Search for is_empty usage
logger.info("\n--- is_empty usage ---")
lines = grep_search("is_empty", "src/l1")
for line in lines[:20]:
    logger.info(f"  {line}")

# Search for vote_slots usage
logger.info("\n--- vote_slots usage ---")
lines = grep_search("vote_slots", "src/l1")
for line in lines[:20]:
    logger.info(f"  {line}")

# ------------------------------------------------------------------
# STEP 2: Inspect L1Record fields
# ------------------------------------------------------------------
logger.info("\n" + "=" * 70)
logger.info("STEP 2: Inspecting L1Record dataclass")
logger.info("=" * 70)

try:
    from src.l1.engine import L1Record
    import inspect

    sig = inspect.signature(L1Record.__init__)
    fields = [p for p in sig.parameters if p not in ("self", "args", "kwargs")]
    logger.info(f"L1Record fields ({len(fields)}):")
    for f in fields:
        logger.info(f"  {f}")
except Exception as e:
    logger.error(f"Cannot inspect L1Record: {e}")

# ------------------------------------------------------------------
# STEP 3: Compute a single slot and inspect
# ------------------------------------------------------------------
logger.info("\n" + "=" * 70)
logger.info("STEP 3: Computing single slot for inspection")
logger.info("=" * 70)

from src.dataset_builder.l0_layer_loader import load_l0_layer
from src.l1.engine import L1Engine

records, stake_map, leader_map = load_l0_layer("data/training_datasets/healthy_v1.0_10k", max_slots=10)

l1_engine = L1Engine()
l1_engine.set_total_validators(len(stake_map))

l1_records = l1_engine.compute_batch(records)

# Inspect first record
if l1_records:
    l1 = l1_records[0]
    logger.info(f"\nL1Record for slot {l1.slot}:")

    # Check vote_delay_variance
    if hasattr(l1, "vote_delay_variance"):
        logger.info(f"  vote_delay_variance = {l1.vote_delay_variance}")
    else:
        logger.warning("  vote_delay_variance: NOT FOUND")

    # Check consecutive_empty
    if hasattr(l1, "consecutive_empty"):
        logger.info(f"  consecutive_empty = {l1.consecutive_empty}")
    else:
        logger.warning("  consecutive_empty: NOT FOUND")

    # Check vote_count
    if hasattr(l1, "vote_count"):
        logger.info(f"  vote_count = {l1.vote_count}")

    # Check validator_participation
    if hasattr(l1, "validator_participation"):
        logger.info(f"  validator_participation = {l1.validator_participation}")

    # Check is_empty
    if hasattr(l1, "is_empty"):
        logger.info(f"  is_empty = {l1.is_empty}")
    else:
        logger.info("  is_empty: not in L1Record (expected, it's L0)")

# ------------------------------------------------------------------
# STEP 4: Check if L1 engine reads vote_slots
# ------------------------------------------------------------------
logger.info("\n" + "=" * 70)
logger.info("STEP 4: Checking L1 engine source for vote_slots access")
logger.info("=" * 70)

lines = grep_search("vote_slots", "src/l1/engine.py")
if lines:
    logger.info("Found vote_slots references in engine.py:")
    for line in lines:
        logger.info(f"  {line}")
else:
    logger.warning("NO vote_slots references found in engine.py!")
    logger.info("This confirms vote_delay_variance is NOT reading vote_slots.")

lines = grep_search("latency_ms", "src/l1/engine.py")
if lines:
    logger.info("\nFound latency_ms references in engine.py:")
    for line in lines:
        logger.info(f"  {line}")
else:
    logger.warning("NO latency_ms references found in engine.py!")

# ------------------------------------------------------------------
# STEP 5: Check if L1 engine reads is_empty
# ------------------------------------------------------------------
logger.info("\n" + "=" * 70)
logger.info("STEP 5: Checking L1 engine source for is_empty access")
logger.info("=" * 70)

lines = grep_search("is_empty", "src/l1/engine.py")
if lines:
    logger.info("Found is_empty references in engine.py:")
    for line in lines:
        logger.info(f"  {line}")
else:
    logger.warning("NO is_empty references found in engine.py!")
    logger.info("This confirms consecutive_empty is NOT reading is_empty.")

lines = grep_search("block_known", "src/l1/engine.py")
if lines:
    logger.info("\nFound block_known references in engine.py:")
    for line in lines:
        logger.info(f"  {line}")
else:
    logger.warning("NO block_known references found in engine.py!")

logger.info("\n" + "=" * 70)
logger.info("DIAGNOSTIC COMPLETE")
logger.info("=" * 70)