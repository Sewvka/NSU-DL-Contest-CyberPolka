import polars as pl
import gc
import os

def preprocess_and_save():
    def get_cast_exprs(schema):
        exprs = []
        for col, dtype in schema.items():
            if "cat_feature" in col:
                exprs.append(pl.col(col).fill_null(-999).cast(pl.Int32))
            elif dtype == pl.Float64:
                exprs.append(pl.col(col).cast(pl.Float32))
            elif dtype == pl.Int64 and col != "customer_id":
                exprs.append(pl.col(col).cast(pl.Int32))
        return exprs

    print("--- Advanced Preprocessing (Optimized) ---")
    train_main = pl.scan_parquet('data/train_main_features.parquet')
    train_extra = pl.scan_parquet('data/train_extra_features.parquet')
    test_main = pl.scan_parquet('data/test_main_features.parquet')
    test_extra = pl.scan_parquet('data/test_extra_features.parquet')
    
    df_train = train_main.join(train_extra, on="customer_id")
    df_test = test_main.join(test_extra, on="customer_id")
    
    print("Resolving schema...")
    schema = df_train.collect_schema()
    num_cols = [c for c in schema.names() if "num_feature" in c.lower()]
    cat_cols = [c for c in schema.names() if "cat_feature" in c.lower()]
    top_cat_cols = cat_cols[:30] # Берем топ-30 для частотного кодирования
    
    # 1. Row-wise Stats (Safe)
    print("Adding row-wise statistics and casting...")
    def add_row_stats(lf):
        return lf.with_columns(
            pl.sum_horizontal(pl.all().is_null()).alias("null_count").cast(pl.Int32),
            pl.mean_horizontal(num_cols).alias("num_mean").cast(pl.Float32),
            pl.max_horizontal(num_cols).alias("num_max").cast(pl.Float32),
            pl.min_horizontal(num_cols).alias("num_min").cast(pl.Float32),
            *get_cast_exprs(schema)
        )

    df_train = add_row_stats(df_train)
    df_test = add_row_stats(df_test)

    # 2. Frequency Encoding (One-pass collect to avoid "freezing")
    print("Pre-calculating frequency counts...")
    # Собираем данные для частот ОДНИМ вызовом collect
    train_cat_data = df_train.select(top_cat_cols).collect()
    
    print("Joining frequency features...")
    for col in top_cat_cols:
        counts_df = train_cat_data.get_column(col).value_counts()
        counts_lazy = counts_df.lazy().rename({"count": f"{col}_freq"}).with_columns(pl.col(f"{col}_freq").cast(pl.Int32))
        
        df_train = df_train.join(counts_lazy, on=col, how="left")
        df_test = df_test.join(counts_lazy, on=col, how="left").with_columns(pl.col(f"{col}_freq").fill_null(0))

    # --- Saving Train Chunks ---
    print("Executing and saving processed train data (Streaming Chunks)...")
    temp_train_path = 'data/X_train_full_temp.parquet'
    df_train.sink_parquet(temp_train_path)
    
    # Освобождаем память перед нарезкой
    del train_cat_data
    gc.collect()
    
    full_train = pl.scan_parquet(temp_train_path)
    total_rows = full_train.select(pl.len()).collect().item()
    n_chunks = 10
    chunk_size = total_rows // n_chunks
    
    for i in range(n_chunks):
        start = i * chunk_size
        length = chunk_size if i < n_chunks - 1 else total_rows - start
        chunk_path = f'data/X_train_processed_part_{i}.parquet'
        print(f"Saving train chunk {i} to {chunk_path}...")
        full_train.slice(start, length).sink_parquet(chunk_path)
    
    if os.path.exists(temp_train_path):
        os.remove(temp_train_path)

    # --- Saving Test Chunks ---
    print("\nExecuting and saving processed test data (Streaming Chunks)...")
    temp_test_path = 'data/X_test_full_temp.parquet'
    df_test.sink_parquet(temp_test_path)
    
    full_test = pl.scan_parquet(temp_test_path)
    test_total_rows = full_test.select(pl.len()).collect().item()
    
    for i in range(n_chunks):
        t_chunk_size = test_total_rows // n_chunks
        t_start = i * t_chunk_size
        t_length = t_chunk_size if i < n_chunks - 1 else test_total_rows - t_start
        
        chunk_path = f'data/X_test_processed_part_{i}.parquet'
        print(f"Saving test chunk {i} to {chunk_path}...")
        full_test.slice(t_start, t_length).sink_parquet(chunk_path)
        
    if os.path.exists(temp_test_path):
        os.remove(temp_test_path)
    print("Done!")

if __name__ == "__main__":
    preprocess_and_save()
