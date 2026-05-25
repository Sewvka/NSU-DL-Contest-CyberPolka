import polars as pl
import numpy as np
import gc
import os
from catboost import CatBoostClassifier

# Настройки (должны совпадать с v7)
MODELS_DIR = "models_v7_meta"
DATA_VERSION = "v4"
N_CHUNKS = 10

def run_inference_v7():
    print("--- Phase 2: Inference Only (v7 Hybrid Meta) ---")
    
    # 1. Загрузка имен таргетов и мета-колонок
    y_sample = pl.read_parquet('data/train_target.parquet', n_rows=1)
    target_names = [col for col in y_sample.columns if col.startswith("target_")]
    
    test_meta_path = 'data/test_meta_hybrid.parquet'
    if not os.path.exists(test_meta_path):
        print(f"Error: {test_meta_path} not found! Run generate_hybrid_meta.py first.")
        return
        
    test_meta = pl.read_parquet(test_meta_path)
    meta_cols = [col for col in test_meta.columns if col.startswith("meta_")]

    # 2. Определение фич по первому чанку
    first_chunk = pl.read_parquet(f'data/X_test_{DATA_VERSION}_part_0.parquet')
    base_feature_cols = [c for c in first_chunk.columns if c != "customer_id"]
    all_features = base_feature_cols + meta_cols
    print(f"Total features: {len(all_features)}")
    del first_chunk
    gc.collect()

    # 3. Инференс
    all_sub_parts = []
    
    for t_idx in range(N_CHUNKS):
        t_path = f'data/X_test_{DATA_VERSION}_part_{t_idx}.parquet'
        if not os.path.exists(t_path): 
            print(f"Skip: {t_path} not found")
            continue
        
        print(f"Predicting test chunk {t_idx+1}/{N_CHUNKS}...")
        # Соединяем базовые данные чанка с мета-фичами
        X_test_chunk = pl.read_parquet(t_path).join(test_meta, on="customer_id", how="left")
        res_chunk = X_test_chunk.select("customer_id")
        X_test_feats = X_test_chunk.select(all_features).to_pandas()
        
        # Собираем предсказания от 10 моделей v7
        chunk_preds = []
        for c_idx in range(N_CHUNKS):
            m_path = f"{MODELS_DIR}/model_v7_chunk_{c_idx}.cbm"
            if os.path.exists(m_path):
                m = CatBoostClassifier()
                m.load_model(m_path)
                chunk_preds.append(m.predict_proba(X_test_feats))
        
        # Усредняем
        avg_preds = np.mean(chunk_preds, axis=0)
        
        # Раскладываем по колонкам
        for i, target in enumerate(target_names):
            res_chunk = res_chunk.with_columns(
                pl.Series(f"predict_{target[7:]}", avg_preds[:, i].astype(np.float64))
            )
            
        all_sub_parts.append(res_chunk)
        del X_test_chunk, X_test_feats, chunk_preds
        gc.collect()

    # 4. Сохранение
    print("\nAssembling and saving submission_v7...")
    submission = pl.concat(all_sub_parts)
    submission.write_parquet("data/sample_submit_v7.parquet")
    print(f"Done! Saved to data/sample_submit_v7.parquet. Shape: {submission.shape}")

if __name__ == "__main__":
    run_inference_v7()
