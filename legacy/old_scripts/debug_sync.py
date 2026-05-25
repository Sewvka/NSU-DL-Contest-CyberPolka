import polars as pl
import numpy as np
import os

def debug_data():
    train_meta_path = 'data/train_meta_hybrid.parquet'
    train_target_path = 'data/train_target.parquet'
    
    meta = pl.read_parquet(train_meta_path)
    target = pl.read_parquet(train_target_path)
    
    print(f"Meta rows: {meta.height}")
    print(f"Target rows: {target.height}")
    
    # Проверяем join
    joined = meta.join(target, on="customer_id", how="inner")
    print(f"Joined rows: {joined.height}")
    
    if joined.height == 0:
        print("!!! ERROR: Join returned 0 rows. Check customer_id types!")
        print(f"Meta ID type: {meta['customer_id'].dtype}")
        print(f"Target ID type: {target['customer_id'].dtype}")
        return

    # Проверяем корреляцию между CB и LGBM на первом таргете
    t1 = "target_1_1"
    cb = joined[f"meta_cb_{t1}"].to_numpy()
    lgbm = joined[f"meta_lgbm_{t1}"].to_numpy()
    
    corr = np.corrcoef(cb, lgbm)[0, 1]
    print(f"Correlation between CB and LGBM for {t1}: {corr:.4f}")
    
    print(f"Sample CB values: {cb[:5]}")
    print(f"Sample LGBM values: {lgbm[:5]}")

if __name__ == "__main__":
    debug_data()
