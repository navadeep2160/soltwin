import duckdb

conn = duckdb.connect()
result = conn.execute("""
    SELECT block_status, COUNT(*) 
    FROM read_parquet('/mnt/d/solana-data/clean/blocks.parquet') 
    GROUP BY block_status
""").fetchall()

for row in result:
    print(f'{row[0]}: {row[1]}')