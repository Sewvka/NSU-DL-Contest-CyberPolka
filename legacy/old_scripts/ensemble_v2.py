import polars as pl
import numpy as np
import os

def run_triple_ensemble():
    print("--- Phase 1.2: Triple Model Ensembling ---")
    
    # Пути к результатам
    cb_v4_path = 'data/sample_submit.parquet'      # 0.826
    cb_v5_path = 'data/sample_submit_v5.parquet'   # 0.828
    lgbm_path  = 'data/sample_submit_lgbm.parquet' # Waiting...
    
    # 1. Проверка
    paths = [cb_v4_path, cb_v5_path, lgbm_path]
    for p in paths:
        if not os.path.exists(p):
            print(f"Waiting for: {p}")
            return

    print("Loading all predictions (Float64)...")
    v4 = pl.read_parquet(cb_v4_path).sort("customer_id")
    v5 = pl.read_parquet(cb_v5_path).sort("customer_id")
    lgbm = pl.read_parquet(lgbm_path).sort("customer_id")
    
    predict_cols = [c for c in v4.columns if c.startswith("predict_")]
    
    # 2. Weighted Blending
    # Веса: v5 и LGBM как самые сильные получают по 40%, v4 - 20%
    print("Creating Triple Weighted Blend...")
    w_v4, w_v5, w_lgbm = 0.2, 0.4, 0.4
    
    weighted_sub = v4.select("customer_id")
    for col in predict_cols:
        blended = (v4[col] * w_v4) + (v5[col] * w_v5) + (lgbm[col] * w_lgbm)
        weighted_sub = weighted_sub.with_columns(pl.Series(col, blended))
    
    weighted_sub.write_parquet("data/submission_triple_weighted.parquet")
    print("Saved: data/submission_triple_weighted.parquet")

    # 3. Triple Rank Averaging
    # Самый надежный метод для смешивания разных шкал
    print("Creating Triple Rank Averaging...")
    rank_sub = v4.select("customer_id")
    n_rows = len(v4)
    
    for col in predict_cols:
        r_v4 = v4[col].rank() / n_rows
        r_v5 = v5[col].rank() / n_rows
        r_lgbm = lgbm[col].rank() / n_rows
        
        # Усредняем ранги с теми же весами
        avg_rank = (r_v4 * w_v4) + (r_v5 * w_v5) + (r_lgbm * w_lgbm)
        rank_sub = rank_sub.with_columns(pl.Series(col, avg_rank))
        
    rank_sub.write_parquet("data/submission_triple_rank_avg.parquet")
    print("Saved: data/submission_triple_rank_avg.parquet")
    
    print("\n--- Strategy ---")
    print("1. Submit 'submission_triple_rank_avg.parquet' - usually the best.")
    print("2. Submit 'submission_triple_weighted.parquet' - as a backup.")

if __name__ == "__main__":
    run_triple_ensemble()
