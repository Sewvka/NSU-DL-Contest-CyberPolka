import polars as pl
import numpy as np
import gc
import os

def preprocess_v3(n_chunks=10):
    """
    Продвинутый препроцессинг:
    1. Разбивает данные на чанки по customer_id (минимальный RAM).
    2. Добавляет статистики строк (mean, null_count, min, max).
    3. Добавляет разности ключевых признаков (diffs).
    4. Оптимизирует типы до Float32 для обучения.
    """
    print("--- Starting Preprocessing v3: Memory-Safe & Fixed Horizontal Functions ---")
    
    os.makedirs('data', exist_ok=True)

    # 1. Получаем список уникальных ID
    print("Loading unique customer IDs...")
    train_ids = pl.read_parquet('data/train_main_features.parquet', columns=["customer_id"])["customer_id"].unique()
    test_ids = pl.read_parquet('data/test_main_features.parquet', columns=["customer_id"])["customer_id"].unique()
    
    def get_id_chunks(ids, n):
        ids = ids.shuffle(seed=42)
        size = len(ids) // n
        return [ids[i*size:(i+1)*size] if i < n-1 else ids[i*size:] for i in range(n)]

    train_groups = get_id_chunks(train_ids, n_chunks)
    test_groups = get_id_chunks(test_ids, n_chunks)

    # Опеределяем колонки заранее
    sample_schema = pl.scan_parquet('data/train_main_features.parquet').schema
    num_cols = [c for c, t in sample_schema.items() if "num_feature" in c.lower()]

    def process_and_save_part(id_list, mode, idx):
        # Читаем чанк: фильтруем по ID до джойна
        main_lazy = pl.scan_parquet(f'data/{mode}_main_features.parquet').filter(pl.col("customer_id").is_in(id_list))
        extra_lazy = pl.scan_parquet(f'data/{mode}_extra_features.parquet').filter(pl.col("customer_id").is_in(id_list))
        
        df = main_lazy.join(extra_lazy, on="customer_id", how="left")
        
        # Добавляем фичи (исправленные функции horizontal)
        df = df.with_columns([
            pl.sum_horizontal(pl.col(num_cols).is_null()).cast(pl.Int32).alias("row_null_count"),
            pl.mean_horizontal(pl.col(num_cols)).cast(pl.Float32).alias("row_num_mean"),
            pl.min_horizontal(pl.col(num_cols)).cast(pl.Float32).alias("row_num_min"),
            pl.max_horizontal(pl.col(num_cols)).cast(pl.Float32).alias("row_num_max"),
            
            # Разности признаков
            (pl.col("num_feature_7") - pl.col("num_feature_42")).cast(pl.Float32).alias("diff_7_42"),
            (pl.col("num_feature_33") - pl.col("num_feature_29")).cast(pl.Float32).alias("diff_33_29"),
        ])

        # Оптимизация типов
        cast_exprs = []
        for col, dtype in df.schema.items():
            if col == "customer_id": continue
            if "cat_feature" in col.lower():
                cast_exprs.append(pl.col(col).fill_null(-1).cast(pl.Int32))
            elif dtype == pl.Float64:
                cast_exprs.append(pl.col(col).cast(pl.Float32))
            elif dtype == pl.Int64:
                cast_exprs.append(pl.col(col).cast(pl.Int32))
        
        out_path = f'data/X_{mode}_processed_part_{idx}.parquet'
        df.with_columns(cast_exprs).collect(streaming=True).write_parquet(out_path)
        print(f"Done: {mode} part {idx+1}/{n_chunks}")

    print("\nProcessing TRAIN chunks...")
    for i, group in enumerate(train_groups):
        process_and_save_part(group, "train", i)
        gc.collect()

    print("\nProcessing TEST chunks...")
    for i, group in enumerate(test_groups):
        process_and_save_part(group, "test", i)
        gc.collect()

    print("\nSuccess! Files saved to data/")

if __name__ == "__main__":
    preprocess_v3(n_chunks=10)
