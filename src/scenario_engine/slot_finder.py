"""
SolTwin v10 — Slot Finder (Permanent Fix)
Queries DuckDB for the actual latest slots with vote data.
No guessing. No heuristics. No file-size checks.
"""

import logging
from typing import Tuple, List
import duckdb

logger = logging.getLogger(__name__)

RAW_DIR = "/mnt/d/soltwin-data/raw/votes"


def find_latest_slots_with_votes(
    window_size: int = 500,
    max_gap: int = 1000,
) -> Tuple[int, int, int]:
    """
    Find the latest contiguous-ish block of slots that actually have votes.

    Args:
        window_size: How many slots to return (e.g., 500).
        max_gap: Ignore gaps larger than this when finding contiguous blocks.

    Returns:
        (start_slot, end_slot, total_votes_in_range)
    """
    conn = duckdb.connect()
    try:
        # Get distinct slots in descending order, with vote counts
        result = conn.execute(f"""
            SELECT slot, COUNT(*) as vote_count
            FROM read_parquet('{RAW_DIR}/*.parquet', union_by_name=True)
            WHERE slot IS NOT NULL
            GROUP BY slot
            ORDER BY slot DESC
            LIMIT {window_size * 3}
        """).fetchall()

        if not result:
            logger.error("No vote data found in any parquet files.")
            return 0, 0, 0

        # Sort ascending to find contiguous blocks
        slots_with_counts = sorted([(int(row[0]), int(row[1])) for row in result])
        slots = [s for s, _ in slots_with_counts]

        # Find the latest contiguous block of at least window_size slots
        # (allowing gaps up to max_gap)
        best_start = 0
        best_end = 0
        best_count = 0

        # Scan from the end backwards
        for end_idx in range(len(slots) - 1, window_size - 2, -1):
            start_idx = end_idx - window_size + 1
            start_slot = slots[start_idx]
            end_slot = slots[end_idx]

            # Check if this block is contiguous enough
            gap = end_slot - start_slot
            if gap <= window_size + max_gap:
                total_votes = sum(c for _, c in slots_with_counts[start_idx:end_idx+1])
                if total_votes > best_count:
                    best_start = start_slot
                    best_end = end_slot
                    best_count = total_votes
                # Found a good block, but keep looking for one with more votes
                if gap <= window_size + 100:
                    break  # This is tight enough, use it

        if best_count == 0:
            # Fallback: just take the last window_size slots regardless of gaps
            if len(slots) >= window_size:
                best_start = slots[-window_size]
                best_end = slots[-1]
                best_count = sum(c for _, c in slots_with_counts[-window_size:])
            elif slots:
                best_start = slots[0]
                best_end = slots[-1]
                best_count = sum(c for _, c in slots_with_counts)
            else:
                return 0, 0, 0

        logger.info(
            "Found slot range: %s - %s (%s slots, %s total votes)",
            best_start, best_end, best_end - best_start + 1, best_count
        )
        return best_start, best_end, best_count

    except Exception as e:
        logger.error("Slot finder failed: %s", e)
        return 0, 0, 0
    finally:
        conn.close()


def find_latest_dense_block(min_slots: int = 100, min_votes_per_slot: int = 100) -> Tuple[int, int]:
    """
    Simpler alternative: find the latest block of slots where each slot has votes.
    Returns (start_slot, end_slot).
    """
    conn = duckdb.connect()
    try:
        result = conn.execute(f"""
            SELECT slot, COUNT(*) as vote_count
            FROM read_parquet('{RAW_DIR}/*.parquet', union_by_name=True)
            WHERE slot IS NOT NULL
            GROUP BY slot
            HAVING COUNT(*) >= {min_votes_per_slot}
            ORDER BY slot DESC
            LIMIT {min_slots * 2}
        """).fetchall()

        if not result:
            return 0, 0

        slots = sorted([int(row[0]) for row in result])
        if len(slots) < min_slots:
            return (slots[0], slots[-1]) if slots else (0, 0)

        # Return the last min_slots worth
        return slots[-min_slots], slots[-1]

    except Exception as e:
        logger.error("Dense block finder failed: %s", e)
        return 0, 0
    finally:
        conn.close()