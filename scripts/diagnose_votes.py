#!/usr/bin/env python3
"""Diagnose why L0 extractor returns 0 votes."""

import glob
import pandas as pd
import duckdb
from pathlib import Path

RAW_DIR = "/mnt/d/soltwin-data/raw/votes"

print("=" * 60)
print("DIAGNOSTIC: Vote Parquet Files")
print("=" * 60)

# 1. List files
files = glob.glob(f"{RAW_DIR}/*.parquet")
files.sort(key=lambda x: Path(x).stat().st_mtime, reverse=True)
print(f"\nTotal parquet files: {len(files)}")
print(f"Most recent 5 files:")
for f in files[:5]:
    size = Path(f).stat().st_size
    print(f"  {Path(f).name}  ({size:,} bytes)")

# 2. Read schema from most recent file
print("\n" + "=" * 60)
print("Schema of most recent file:")
print("=" * 60)
df_sample = pd.read_parquet(files[0])
print(f"Columns: {list(df_sample.columns)}")
print(f"Rows: {len(df_sample)}")
print(f"Dtypes:")
for col in df_sample.columns:
    print(f"  {col}: {df_sample[col].dtype}")

# 3. Check slot range in recent 20 files
print("\n" + "=" * 60)
print("Slot range in 20 most recent files:")
print("=" * 60)
all_slots = []
for f in files[:20]:
    try:
        df = pd.read_parquet(f)
        if 'slot' in df.columns and len(df) > 0:
            all_slots.extend(df['slot'].tolist())
    except Exception as e:
        print(f"  ERROR reading {f}: {e}")

if all_slots:
    print(f"  Min slot: {min(all_slots)}")
    print(f"  Max slot: {max(all_slots)}")
    print(f"  Total rows: {len(all_slots)}")
else:
    print("  No slots found!")

# 4. Test DuckDB read_parquet on recent files
print("\n" + "=" * 60)
print("DuckDB read_parquet test:")
print("=" * 60)
conn = duckdb.connect()

# Test with union_by_name=True (like block indices)
try:
    result = conn.execute(f"""
        SELECT COUNT(*) as cnt, MIN(slot) as mn, MAX(slot) as mx
        FROM read_parquet('{RAW_DIR}/*.parquet', union_by_name=True)
        WHERE slot IS NOT NULL
    """).fetchone()
    print(f"  WITH union_by_name=True: count={result[0]}, min={result[1]}, max={result[2]}")
except Exception as e:
    print(f"  WITH union_by_name=True FAILED: {e}")

# Test WITHOUT union_by_name (like _stream_deduped_votes)
try:
    result = conn.execute(f"""
        SELECT COUNT(*) as cnt, MIN(slot) as mn, MAX(slot) as mx
        FROM read_parquet('{RAW_DIR}/*.parquet')
        WHERE slot IS NOT NULL
    """).fetchone()
    print(f"  WITHOUT union_by_name: count={result[0]}, min={result[1]}, max={result[2]}")
except Exception as e:
    print(f"  WITHOUT union_by_name FAILED: {e}")

# 5. Check if vote_account_pubkey exists
print("\n" + "=" * 60)
print("Column name check:")
print("=" * 60)
try:
    result = conn.execute(f"""
        SELECT *
        FROM read_parquet('{RAW_DIR}/*.parquet', union_by_name=True)
        LIMIT 1
    """).fetchone()
    # Get column names from description
    desc = conn.execute(f"""
        DESCRIBE SELECT * FROM read_parquet('{RAW_DIR}/*.parquet', union_by_name=True) LIMIT 1
    """).fetchall()
    cols = [row[0] for row in desc]
    print(f"  DuckDB sees columns: {cols}")
    has_vap = 'vote_account_pubkey' in cols
    has_va = 'vote_account' in cols
    print(f"  Has 'vote_account_pubkey': {has_vap}")
    print(f"  Has 'vote_account': {has_va}")
except Exception as e:
    print(f"  Column check FAILED: {e}")

conn.close()
print("\n" + "=" * 60)
print("DIAGNOSTIC COMPLETE")
print("=" * 60)