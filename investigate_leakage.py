import polars as pl
import numpy as np
import pandas as pd
from catboost import Pool, CatBoostClassifier
import gc

def check_leakage(target_name="target_8_1"):
    print(f"\nInvestigating leakage for {target_name}...")
    
    train_main = pl.read_parquet('data/train_main_features.parquet', n_rows=100000)
    train_extra = pl.read_parquet('data/train_extra_features.parquet', n_rows=100000)
    targets = pl.read_parquet('data/train_target.parquet', n_rows=100000)
    
    df = train_main.join(train_extra, on="customer_id")
    df = df.join(targets.select(["customer_id", target_name]), on="customer_id")
    
    # Добавим те же фичи, что в main.py
    num_cols_all = [c for c in df.columns if "num_feature" in c.lower()]
    df = df.with_columns(
        pl.sum_horizontal(pl.all().is_null()).alias("null_count").cast(pl.Int32),
        pl.sum_horizontal(pl.col(num_cols_all).fill_null(0)).alias("num_feature_sum").cast(pl.Float32)
    )
    
    del train_main, train_extra, targets
    gc.collect()
    
    feature_cols = [c for c in df.columns if c not in ["customer_id", target_name]]
    cat_features = [c for c in feature_cols if "cat_feature" in c]
    
    # Исправляем типы для CatBoost
    for col in cat_features:
        df = df.with_columns(pl.col(col).fill_null(-999).cast(pl.Int32).cast(pl.Utf8))
    
    X = df.select(feature_cols).to_pandas()
    y = df.select(target_name).to_pandas()
    
    model = CatBoostClassifier(iterations=100, depth=4, verbose=False, random_seed=42)
    model.fit(X, y, cat_features=cat_features)
    
    importances = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.get_feature_importance()
    }).sort_values('importance', ascending=False)
    
    print("\nTop 20 Important Features:")
    print(importances.head(20))

if __name__ == "__main__":
    check_leakage("target_8_1")
    check_leakage("target_1_1")
