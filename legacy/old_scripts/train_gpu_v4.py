import polars as pl
import numpy as np
import gc
import os
from catboost import CatBoostClassifier, Pool

# Папка для сохранения моделей
MODELS_DIR = "models_v4_multi"
os.makedirs(MODELS_DIR, exist_ok=True)
N_CHUNKS = 10

def train_and_predict():
    # 1. Загрузка таргетов
    print("Loading targets...")
    y_full = pl.read_parquet('data/train_target.parquet')
    target_names = [col for col in y_full.columns if col.startswith("target_")]

    # --- ФАЗА 1: ОБУЧЕНИЕ (MultiLogloss) ---
    print(f"\n--- Phase 1: MultiLogloss Training on {N_CHUNKS} chunks ---")
    print("This mode is MUCH faster as it trains all targets simultaneously.")
    
    # Определяем фичи
    first_chunk = pl.read_parquet('data/X_train_processed_part_0.parquet')
    feature_cols = [c for c in first_chunk.columns if c != "customer_id"]
    cat_features = [c for c in first_chunk.columns if "cat_feature" in c.lower()]
    del first_chunk
    gc.collect()

    for chunk_idx in range(N_CHUNKS):
        chunk_path = f'data/X_train_processed_part_{chunk_idx}.parquet'
        if not os.path.exists(chunk_path): continue
        
        print(f"\n>>> [Chunk {chunk_idx+1}/{N_CHUNKS}] Preparing Pool...")
        X_chunk = pl.read_parquet(chunk_path)
        y_chunk = X_chunk.select("customer_id").join(y_full, on="customer_id", how="left")
        
        # Готовим данные для CatBoost (MultiLogloss требует матрицу таргетов)
        train_pool = Pool(
            data=X_chunk.select(feature_cols).to_pandas(),
            label=y_chunk.select(target_names).to_pandas(),
            cat_features=cat_features
        )
        
        # Параметры из cyber_regiment, адаптированные под 6GB VRAM
        model = CatBoostClassifier(
            loss_function='MultiLogloss',
            eval_metric='MultiLogloss',
            iterations=1000, # Больше итераций, так как модель одна
            depth=6,
            learning_rate=0.05,
            task_type='GPU',
            bootstrap_type='Bernoulli',
            subsample=0.9,
            random_seed=42,
            verbose=100
        )
        
        print(f"Fitting MultiLogloss model for chunk {chunk_idx+1}...")
        model.fit(train_pool)
        model.save_model(f"{MODELS_DIR}/multilabel_chunk_{chunk_idx}.cbm")
        
        del X_chunk, y_chunk, train_pool, model
        gc.collect()

    # --- ФАЗА 2: ИНФЕРЕНС В FLOAT64 ---
    print(f"\n--- Phase 2: Inference (Exporting to Float64) ---")
    
    all_sub_parts = []
    for t_idx in range(N_CHUNKS):
        t_path = f'data/X_test_processed_part_{t_idx}.parquet'
        if not os.path.exists(t_path): continue
        
        print(f"Predicting test chunk {t_idx+1}/{N_CHUNKS}...")
        X_test_chunk = pl.read_parquet(t_path)
        res_chunk = X_test_chunk.select("customer_id")
        X_test_feats = X_test_chunk.select(feature_cols).to_pandas()
        
        # Собираем предсказания от всех чанковых моделей
        chunk_preds = []
        for c_idx in range(N_CHUNKS):
            m_path = f"{MODELS_DIR}/multilabel_chunk_{c_idx}.cbm"
            if os.path.exists(m_path):
                m = CatBoostClassifier()
                m.load_model(m_path)
                # m.predict_proba возвращает матрицу [rows, 41]
                chunk_preds.append(m.predict_proba(X_test_feats))
        
        # Усредняем матрицы предсказаний (по всем 10 моделям)
        avg_preds_matrix = np.mean(chunk_preds, axis=0) # [rows, 41]
        
        # Раскладываем матрицу по колонкам в Float64
        for i, target in enumerate(target_names):
            res_chunk = res_chunk.with_columns(
                pl.Series(f"predict_{target[7:]}", avg_preds_matrix[:, i].astype(np.float64))
            )
            
        all_sub_parts.append(res_chunk)
        del X_test_chunk, X_test_feats, chunk_preds
        gc.collect()

    print("\nSaving final submission...")
    submission = pl.concat(all_sub_parts)
    submission.write_parquet("data/sample_submit.parquet")
    print(f"Final submission saved! Shape: {submission.shape}")

if __name__ == "__main__":
    train_and_predict()
