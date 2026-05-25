import polars as pl
import numpy as np
import gc
import os
from catboost import CatBoostClassifier
import lightgbm as lgb

def regenerate_test_meta():
    print("--- Regenerating ONLY Test Meta-Features ---")
    
    CB_MODELS_DIR = "models_v5_final"
    LGBM_MODELS_DIR = "models_lgbm_v4"
    DATA_VERSION = "v4"
    N_CHUNKS = 10
    
    y_sample = pl.read_parquet('data/train_target.parquet', n_rows=1)
    target_names = [col for col in y_sample.columns if col.startswith("target_")]
    
    # 1. Загружаем CatBoost
    cb_models = []
    for i in range(N_CHUNKS):
        m = CatBoostClassifier()
        m.load_model(f"{CB_MODELS_DIR}/model_v5_chunk_{i}.cbm")
        cb_models.append(m)

    def predict_lgbm_stack(X_pd):
        all_preds = np.zeros((len(X_pd), len(target_names)))
        for i, target in enumerate(target_names):
            target_preds = []
            for m_idx in range(N_CHUNKS):
                m_path = f"{LGBM_MODELS_DIR}/{target}_chunk_{m_idx}.txt"
                if os.path.exists(m_path):
                    model = lgb.Booster(model_file=m_path)
                    target_preds.append(model.predict(X_pd))
            if target_preds:
                all_preds[:, i] = np.mean(target_preds, axis=0)
        return all_preds

    # 2. Генерация
    test_meta_parts = []
    for chunk_idx in range(N_CHUNKS):
        print(f"Processing Test Chunk {chunk_idx+1}/{N_CHUNKS}...")
        
        X_test_v4 = pl.read_parquet(f'data/X_test_v4_part_{chunk_idx}.parquet')
        X_test_v3 = pl.read_parquet(f'data/X_test_processed_part_{chunk_idx}.parquet')
        
        ids = X_test_v4.select("customer_id")
        X_v3_aligned = ids.join(X_test_v3, on="customer_id", how="left")
        
        X_v4_pd = X_test_v4.drop("customer_id").to_pandas()
        X_v3_pd = X_v3_aligned.drop("customer_id").to_pandas()
        
        cb_avg = np.mean([m.predict_proba(X_v4_pd) for m in cb_models], axis=0)
        lgbm_avg = predict_lgbm_stack(X_v3_pd)
        
        meta_chunk = ids
        for i, target in enumerate(target_names):
            meta_chunk = meta_chunk.with_columns([
                pl.Series(f"meta_cb_{target}", cb_avg[:, i].astype(np.float32)),
                pl.Series(f"meta_lgbm_{target}", lgbm_avg[:, i].astype(np.float32))
            ])
        test_meta_parts.append(meta_chunk)
        gc.collect()

    final_test_meta = pl.concat(test_meta_parts)
    # Сохраняем с гарантией закрытия файла
    final_test_meta.write_parquet("data/test_meta_hybrid.parquet", use_pyarrow=True)
    print(f"✅ Saved Test Meta: {final_test_meta.shape}")

if __name__ == "__main__":
    regenerate_test_meta()
