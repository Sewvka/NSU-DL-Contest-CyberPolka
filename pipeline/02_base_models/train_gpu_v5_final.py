import polars as pl
import numpy as np
import gc
import os
from catboost import CatBoostClassifier, Pool

# Настройки
MODELS_DIR = "models_v5_final"
DATA_VERSION = "v4"
N_CHUNKS = 10
os.makedirs(MODELS_DIR, exist_ok=True)

def train_v5():
    # 1. Загрузка таргетов
    print(f"--- Phase 1: High-Quality Training on {DATA_VERSION} data ---")
    y_full = pl.read_parquet('data/train_target.parquet')
    target_names = [col for col in y_full.columns if col.startswith("target_")]

    # Определяем фичи по первому чанку v4
    first_chunk = pl.read_parquet(f'data/X_train_{DATA_VERSION}_part_0.parquet')
    feature_cols = [c for c in first_chunk.columns if c != "customer_id"]
    cat_features = [c for c in first_chunk.columns if "cat_feature" in c.lower()]
    print(f"Features in v4: {len(feature_cols)} | Categorical: {len(cat_features)}")
    del first_chunk
    gc.collect()

    for chunk_idx in range(N_CHUNKS):
        chunk_path = f'data/X_train_{DATA_VERSION}_part_{chunk_idx}.parquet'
        if not os.path.exists(chunk_path): continue
        
        print(f"\n>>> [Chunk {chunk_idx+1}/{N_CHUNKS}] Training MultiLogloss (Depth 7)...")
        X_chunk = pl.read_parquet(chunk_path)
        y_chunk = X_chunk.select("customer_id").join(y_full, on="customer_id", how="left")
        
        # Подготовка Pool
        train_pool = Pool(
            data=X_chunk.select(feature_cols).to_pandas(),
            label=y_chunk.select(target_names).to_pandas(),
            cat_features=cat_features
        )
        
        # Улучшенные параметры
        model = CatBoostClassifier(
            loss_function='MultiLogloss',
            eval_metric='MultiLogloss',
            iterations=1500,    # Больше итераций для точности
            depth=7,             # Увеличенная глубина (теперь влезет в VRAM)
            learning_rate=0.03,  # Медленнее = точнее
            l2_leaf_reg=10,      # Регуляризация против переобучения
            task_type='GPU',
            bootstrap_type='Bernoulli',
            subsample=0.9,
            random_seed=42,
            verbose=100
        )
        
        model.fit(train_pool)
        model.save_model(f"{MODELS_DIR}/model_v5_chunk_{chunk_idx}.cbm")
        
        del X_chunk, y_chunk, train_pool, model
        gc.collect()

    # --- ФАЗА 2: ИНФЕРЕНС ---
    print(f"\n--- Phase 2: Inference (Float64 Export) ---")
    all_sub_parts = []
    
    for t_idx in range(N_CHUNKS):
        t_path = f'data/X_test_{DATA_VERSION}_part_{t_idx}.parquet'
        if not os.path.exists(t_path): continue
        
        print(f"Predicting test chunk {t_idx+1}/{N_CHUNKS}...")
        X_test_chunk = pl.read_parquet(t_path)
        res_chunk = X_test_chunk.select("customer_id")
        X_test_feats = X_test_chunk.select(feature_cols).to_pandas()
        
        # Собираем предсказания
        chunk_preds = []
        for c_idx in range(N_CHUNKS):
            m_path = f"{MODELS_DIR}/model_v5_chunk_{c_idx}.cbm"
            if os.path.exists(m_path):
                m = CatBoostClassifier()
                m.load_model(m_path)
                chunk_preds.append(m.predict_proba(X_test_feats))
        
        avg_preds = np.mean(chunk_preds, axis=0)
        
        for i, target in enumerate(target_names):
            res_chunk = res_chunk.with_columns(
                pl.Series(f"predict_{target[7:]}", avg_preds[:, i].astype(np.float64))
            )
            
        all_sub_parts.append(res_chunk)
        del X_test_chunk, X_test_feats, chunk_preds
        gc.collect()

    print("\nSaving final v5 submission...")
    submission = pl.concat(all_sub_parts)
    submission.write_parquet("data/sample_submit_v5.parquet")
    print("Done! v5 result is in Float64.")

if __name__ == "__main__":
    train_v5()
