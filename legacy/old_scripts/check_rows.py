import polars as pl
df = pl.scan_parquet('data/X_train_processed.parquet')
print(f"Train rows: {df.select(pl.len()).collect().item()}")
print(f"Train schema: {df.collect_schema()}")
