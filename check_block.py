import duckdb

conn = duckdb.connect()
result = conn.execute("""
    SELECT slot, blockhash, leader, tx_count 
    FROM read_parquet('/mnt/d/solana-data/clean/blocks.parquet')
    WHERE slot BETWEEN 430709900 AND 430709960
    ORDER BY slot
""").fetchall()

print(f'Total rows: {len(result)}')
for row in result[:30]:
    print(f'  slot={row[0]} hash={row[1][:20] if row[1] else None} leader={row[2]} txs={row[3]}')
if len(result) > 30:
    print(f'  ... and {len(result)-30} more')