import polars as pl
import numpy as np
import gc
import os
import json
from sklearn.decomposition import TruncatedSVD

def preprocess_v4(n_chunks=10):
    print("--- Preprocessing v4: Feature Selection & Null PCA (Fixed) ---")
    
    # 1. Загружаем список мусорных признаков
    removal_path = 'data/features_to_remove.json'
    if not os.path.exists(removal_path):
        print(f"Error: {removal_path} not found. Run analyze_importance.py first!")
        return
    
    with open(removal_path, 'r') as f:
        garbage_features = set(json.load(f))
    print(f"Loaded {len(garbage_features)} features to remove.")

    # 2. Подготовка Null PCA
    print("Fitting Null PCA model on a sample...")
    sample_df = pl.read_parquet('data/train_main_features.parquet', n_rows=100000)
    num_cols = [c for c in sample_df.columns if "num_feature" in c.lower()]
    
    null_matrix = sample_df.select(num_cols).to_numpy()
    null_matrix = np.isnan(null_matrix).astype(np.float32)
    
    svd = TruncatedSVD(n_components=15, random_state=42)
    svd.fit(null_matrix)
    print(f"Null PCA explained variance: {svd.explained_variance_ratio_.sum():.4f}")
    
    del sample_df, null_matrix
    gc.collect()

    # 3. Группировка ID
    train_ids = pl.read_parquet('data/train_main_features.parquet', columns=["customer_id"])["customer_id"].unique()
    test_ids = pl.read_parquet('data/test_main_features.parquet', columns=["customer_id"])["customer_id"].unique()
    
    def get_chunks(ids, n):
        ids = ids.shuffle(seed=42)
        size = len(ids) // n
        return [ids[i*size:(i+1)*size] if i < n-1 else ids[i*size:] for i in range(n)]

    train_groups = get_chunks(train_ids, n_chunks)
    test_groups = get_chunks(test_ids, n_chunks)

    def process_and_save_v4(id_list, mode, idx):
        main_lazy = pl.scan_parquet(f'data/{mode}_main_features.parquet').filter(pl.col("customer_id").is_in(id_list))
        extra_lazy = pl.scan_parquet(f'data/{mode}_extra_features.parquet').filter(pl.col("customer_id").is_in(id_list))
        df = main_lazy.join(extra_lazy, on="customer_id", how="left").collect()
        
        # --- ФАЗА ФИЧ ---
        # 1. Статистики строк (Fixed: replaced std with min/max)
        df = df.with_columns([
            pl.sum_horizontal(pl.col(num_cols).is_null()).cast(pl.Int32).alias("row_null_count"),
            pl.mean_horizontal(pl.col(num_cols)).cast(pl.Float32).alias("row_num_mean"),
            pl.min_horizontal(pl.col(num_cols)).cast(pl.Float32).alias("row_num_min"),
            pl.max_horizontal(pl.col(num_cols)).cast(pl.Float32).alias("row_num_max"),
        ])
        
        # 2. Null PCA
        chunk_nulls = np.isnan(df.select(num_cols).to_numpy()).astype(np.float32)
        pca_features = svd.transform(chunk_nulls)
        for i in range(15):
            df = df.with_columns(pl.Series(f"null_pca_{i}", pca_features[:, i].astype(np.float32)))
            
        # 3. Diff Features
        if "num_feature_7" in df.columns and "num_feature_42" in df.columns:
            df = df.with_columns((pl.col("num_feature_7") - pl.col("num_feature_42")).alias("diff_7_42"))
        
        # --- ФАЗА ОЧИСТКИ ---
        cols_to_drop = [c for c in df.columns if c in garbage_features]
        df = df.drop(cols_to_drop)
        
        cast_exprs = []
        for col, dtype in df.schema.items():
            if col == "customer_id": continue
            if "cat_feature" in col.lower():
                cast_exprs.append(pl.col(col).fill_null(-1).cast(pl.Int32))
            elif dtype == pl.Float64:
                cast_exprs.append(pl.col(col).cast(pl.Float32))
        
        df = df.with_columns(cast_exprs)
        
        out_path = f'data/X_{mode}_v4_part_{idx}.parquet'
        df.write_parquet(out_path)
        print(f"Saved {mode} v4 chunk {idx+1}/{n_chunks}. Columns: {len(df.columns)}")

    print("\nProcessing TRAIN v4...")
    for i, g in enumerate(train_groups): process_and_save_v4(g, "train", i)
    
    print("\nProcessing TEST v4...")
    for i, g in enumerate(test_groups): process_and_save_v4(g, "test", i)

    print("\n--- Preprocessing v4 Finished Successfully! ---")

if __name__ == "__main__":
    preprocess_v4(n_chunks=10)
