import polars as pl
import numpy as np
import os

def run_ensemble():
    print("--- Phase 1: High-Level Ensembling ---")
    
    cb_path = 'data/sample_submit.parquet'
    lgbm_path = 'data/sample_submit_lgbm.parquet'
    
    # 1. Проверка наличия файлов
    if not os.path.exists(cb_path) or not os.path.exists(lgbm_path):
        print(f"Error: Wait for training to finish. Files needed:\n - {cb_path}\n - {lgbm_path}")
        return

    print("Loading predictions...")
    # Используем Float64, как требует условие задачи
    cb = pl.read_parquet(cb_path).sort("customer_id")
    lgbm = pl.read_parquet(lgbm_path).sort("customer_id")
    
    predict_cols = [c for c in cb.columns if c.startswith("predict_")]
    
    # 2. Weighted Blending (50/50)
    # Это классическое усреднение вероятностей.
    print("Creating Weighted Blend (0.5 * CB + 0.5 * LGBM)...")
    weighted_sub = cb.select("customer_id")
    
    for col in predict_cols:
        # Усредняем вероятности
        blended = (cb[col] + lgbm[col]) / 2
        weighted_sub = weighted_sub.with_columns(pl.Series(col, blended))
    
    weighted_sub.write_parquet("data/submission_weighted_50_50.parquet")
    print("Saved: data/submission_weighted_50_50.parquet")

    # 3. Rank Averaging
    # Это более мощный метод для ROC-AUC. Мы усредняем не вероятности, 
    # а позицию (ранг) клиента в списке. Это нивелирует разницу в шкалах моделей.
    print("Creating Rank Averaging (More robust for ROC-AUC)...")
    rank_sub = cb.select("customer_id")
    n_rows = len(cb)
    
    for col in predict_cols:
        # Получаем ранги (от 1 до N) и нормализуем их
        r1 = cb[col].rank() / n_rows
        r2 = lgbm[col].rank() / n_rows
        
        # Усредняем ранги
        avg_rank = (r1 + r2) / 2
        rank_sub = rank_sub.with_columns(pl.Series(col, avg_rank))
        
    rank_sub.write_parquet("data/submission_rank_avg.parquet")
    print("Saved: data/submission_rank_avg.parquet")
    
    print("\n--- Success! ---")
    print("Recommendation: Try submitting 'submission_rank_avg.parquet' first.")

if __name__ == "__main__":
    run_ensemble()
