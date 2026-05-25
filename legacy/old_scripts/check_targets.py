import polars as pl

target = pl.read_parquet('data/train_target.parquet')
target_columns = [col for col in target.columns if col.startswith("target")]

stats = []
for col in target_columns:
    counts = target[col].value_counts()
    n_ones = target.filter(pl.col(col) == 1).shape[0]
    n_zeros = target.filter(pl.col(col) == 0).shape[0]
    stats.append({
        "target": col,
        "ones": n_ones,
        "zeros": n_zeros,
        "ratio": n_ones / (n_ones + n_zeros)
    })

df_stats = pl.DataFrame(stats).sort("ratio")
print(df_stats)
