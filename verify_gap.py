import duckdb

conn = duckdb.connect()

# Check if these specific slots exist in blocks.parquet AT ALL
result = conn.execute("""
    SELECT slot, blockhash, leader 
    FROM read_parquet('/mnt/d/solana-data/clean/blocks.parquet')
    WHERE slot BETWEEN 430710430 AND 430710455
    ORDER BY slot
""").fetchall()

print(f'Found {len(result)} rows in blocks.parquet')
for row in result:
    print(f'  slot={row[0]} hash={row[1][:20] if row[1] else None} leader={row[2]}')

# Also check if they exist in votes
result2 = conn.execute("""
    SELECT slot, COUNT(*) as vote_count
    FROM read_parquet('/mnt/d/solana-data/clean/votes_valid.parquet')
    WHERE slot BETWEEN 430710430 AND 430710455
    GROUP BY slot
    ORDER BY slot
""").fetchall()

print(f'\nVotes per slot:')
for row in result2:
    print(f'  slot={row[0]} votes={row[1]}')