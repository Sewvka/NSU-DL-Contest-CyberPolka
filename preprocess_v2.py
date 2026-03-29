import polars as pl
import gc
import os

def preprocess_and_save(n_chunks=10):
    def get_cast_exprs(schema):
        exprs = []
        for col, dtype in schema.items():
            if col == "customer_id": continue
            if "cat_feature" in col.lower():
                exprs.append(pl.col(col).fill_null(-1).cast(pl.Int32))
            elif dtype == pl.Float64:
                exprs.append(pl.col(col).cast(pl.Float32))
            elif dtype == pl.Int64:
                exprs.append(pl.col(col).cast(pl.Int32))
        return exprs

    print("--- Optimized Preprocessing v2 (Memory Efficient) ---")
    
    # 1. Processing TRAIN
    print("Scanning train datasets...")
    train_main = pl.scan_parquet('data/train_main_features.parquet')
    train_extra = pl.scan_parquet('data/train_extra_features.parquet')
    df_train = train_main.join(train_extra, on="customer_id", how="left")
    
    schema_train = df_train.collect_schema()
    num_cols = [c for c in schema_train.names() if "num_feature" in c.lower()]
    
    print("Applying transformations (stats + casting)...")
    df_train = df_train.with_columns([
        pl.sum_horizontal(pl.all().is_null()).cast(pl.Int32).alias("row_null_count"),
        pl.sum_horizontal(pl.col(num_cols).fill_null(0)).alias("row_num_sum"),
        pl.mean_horizontal(pl.col(num_cols)).alias("row_num_mean"),
        *get_cast_exprs(schema_train)
    ])
    
    temp_train_path = 'data/X_train_full_v2_temp.parquet'
    print(f"Sinking full processed train to {temp_train_path}...")
    df_train.sink_parquet(temp_train_path)
    
    # Chunking TRAIN
    full_train = pl.scan_parquet(temp_train_path)
    total_rows = full_train.select(pl.len()).collect().item()
    chunk_size = total_rows // n_chunks
    
    for i in range(n_chunks):
        start = i * chunk_size
        length = chunk_size if i < n_chunks - 1 else total_rows - start
        chunk_path = f'data/X_train_processed_part_{i}-V2.parquet'
        print(f"Saving train chunk {i} to {chunk_path}...")
        full_train.slice(start, length).sink_parquet(chunk_path)
    
    if os.path.exists(temp_train_path):
        os.remove(temp_train_path)
    
    gc.collect()

    # 2. Processing TEST
    print("\nScanning test datasets...")
    test_main = pl.scan_parquet('data/test_main_features.parquet')
    test_extra = pl.scan_parquet('data/test_extra_features.parquet')
    df_test = test_main.join(test_extra, on="customer_id", how="left")
    
    schema_test = df_test.collect_schema()
    
    print("Applying transformations (stats + casting)...")
    df_test = df_test.with_columns([
        pl.sum_horizontal(pl.all().is_null()).cast(pl.Int32).alias("row_null_count"),
        pl.sum_horizontal(pl.col(num_cols).fill_null(0)).alias("row_num_sum"),
        pl.mean_horizontal(pl.col(num_cols)).alias("row_num_mean"),
        *get_cast_exprs(schema_test)
    ])
    
    temp_test_path = 'data/X_test_full_v2_temp.parquet'
    print(f"Sinking full processed test to {temp_test_path}...")
    df_test.sink_parquet(temp_test_path)
    
    # Chunking TEST
    full_test = pl.scan_parquet(temp_test_path)
    test_total_rows = full_test.select(pl.len()).collect().item()
    
    for i in range(n_chunks):
        t_chunk_size = test_total_rows // n_chunks
        t_start = i * t_chunk_size
        t_length = t_chunk_size if i < n_chunks - 1 else test_total_rows - t_start
        chunk_path = f'data/X_test_processed_part_{i}-V2.parquet'
        print(f"Saving test chunk {i} to {chunk_path}...")
        full_test.slice(t_start, t_length).sink_parquet(chunk_path)
        
    if os.path.exists(temp_test_path):
        os.remove(temp_test_path)
        
    print("Done!")

if __name__ == "__main__":
    preprocess_and_save()
