import polars as pl
import numpy as np
import gc
import os
from catboost import CatBoostClassifier
import lightgbm as lgb

def generate_hybrid_meta():
    print("--- Phase 5: Generating Hybrid Meta-Features (Fixed Data Versions) ---")
    
    CB_MODELS_DIR = "models_v5_final"
    LGBM_MODELS_DIR = "models_lgbm_v4"
    N_CHUNKS = 10
    
    y_full = pl.read_parquet('data/train_target.parquet')
    target_names = [col for col in y_full.columns if col.startswith("target_")]
    
    # 1. Загружаем модели CatBoost (MultiLogloss)
    print("Loading CatBoost models...")
    cb_models = []
    for i in range(N_CHUNKS):
        m = CatBoostClassifier()
        m.load_model(f"{CB_MODELS_DIR}/model_v5_chunk_{i}.cbm")
        cb_models.append(m)

    # 2. Функция для предсказания LightGBM
    def predict_lgbm_stack(X_pd, chunk_indices):
        n_rows = len(X_pd)
        all_preds = np.zeros((n_rows, len(target_names)))
        for i, target in enumerate(target_names):
            target_preds = []
            for m_idx in chunk_indices:
                m_path = f"{LGBM_MODELS_DIR}/{target}_chunk_{m_idx}.txt"
                if os.path.exists(m_path):
                    model = lgb.Booster(model_file=m_path)
                    target_preds.append(model.predict(X_pd))
            if target_preds:
                all_preds[:, i] = np.mean(target_preds, axis=0)
        return all_preds

    # 3. Генерируем OOF для TRAIN
    print("\nGenerating Hybrid OOF for Train...")
    hybrid_oof_parts = []
    
    for chunk_idx in range(N_CHUNKS):
        print(f"Processing Train Chunk {chunk_idx+1}/{N_CHUNKS}...")
        
        # ЗАГРУЖАЕМ ОБЕ ВЕРСИИ ДАННЫХ
        # v4 для CatBoost
        X_v4 = pl.read_parquet(f'data/X_train_v4_part_{chunk_idx}.parquet')
        # v3 для LightGBM
        X_v3 = pl.read_parquet(f'data/X_train_processed_part_{chunk_idx}.parquet')
        
        # Гарантируем одинаковый порядок строк через customer_id
        ids = X_v4.select("customer_id")
        X_v3_aligned = ids.join(X_v3, on="customer_id", how="left")
        
        X_v4_pd = X_v4.drop("customer_id").to_pandas()
        X_v3_pd = X_v3_aligned.drop("customer_id").to_pandas()
        
        other_indices = [i for i in range(N_CHUNKS) if i != chunk_idx]
        
        # Preds CB (на v4)
        cb_preds_sum = [cb_models[m_idx].predict_proba(X_v4_pd) for m_idx in other_indices]
        cb_avg = np.mean(cb_preds_sum, axis=0)
        
        # Preds LGBM (на v3)
        lgbm_avg = predict_lgbm_stack(X_v3_pd, other_indices)
        
        # Сборка чанка
        meta_chunk = ids
        for i, target in enumerate(target_names):
            meta_chunk = meta_chunk.with_columns([
                pl.Series(f"meta_cb_{target}", cb_avg[:, i].astype(np.float32)),
                pl.Series(f"meta_lgbm_{target}", lgbm_avg[:, i].astype(np.float32))
            ])
        
        hybrid_oof_parts.append(meta_chunk)
        del X_v4, X_v3, X_v4_pd, X_v3_pd, cb_avg, lgbm_avg
        gc.collect()

    pl.concat(hybrid_oof_parts).write_parquet("data/train_meta_hybrid.parquet")
    print("Saved: data/train_meta_hybrid.parquet")

    # 4. Генерируем мета-фичи для TEST
    print("\nGenerating Hybrid Meta-Features for Test...")
    test_meta_parts = []
    all_indices = list(range(N_CHUNKS))
    
    for chunk_idx in range(N_CHUNKS):
        print(f"Processing Test Chunk {chunk_idx+1}/{N_CHUNKS}...")
        
        X_test_v4 = pl.read_parquet(f'data/X_test_v4_part_{chunk_idx}.parquet')
        X_test_v3 = pl.read_parquet(f'data/X_test_processed_part_{chunk_idx}.parquet')
        
        ids = X_test_v4.select("customer_id")
        X_v3_aligned = ids.join(X_test_v3, on="customer_id", how="left")
        
        X_v4_pd = X_test_v4.drop("customer_id").to_pandas()
        X_v3_pd = X_v3_aligned.drop("customer_id").to_pandas()
        
        cb_preds_sum = [m.predict_proba(X_v4_pd) for m in cb_models]
        cb_avg = np.mean(cb_preds_sum, axis=0)
        
        lgbm_avg = predict_lgbm_stack(X_v3_pd, all_indices)
        
        meta_chunk = ids
        for i, target in enumerate(target_names):
            meta_chunk = meta_chunk.with_columns([
                pl.Series(f"meta_cb_{target}", cb_avg[:, i].astype(np.float32)),
                pl.Series(f"meta_lgbm_{target}", lgbm_avg[:, i].astype(np.float32))
            ])
            
        test_meta_parts.append(meta_chunk)
        del X_test_v4, X_test_v3, X_v4_pd, X_v3_pd, cb_avg, lgbm_avg
        gc.collect()

    pl.concat(test_meta_parts).write_parquet("data/test_meta_hybrid.parquet")
    print("Saved: data/test_meta_hybrid.parquet")

if __name__ == "__main__":
    generate_hybrid_meta()
