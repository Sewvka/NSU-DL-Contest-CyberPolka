import polars as pl
import numpy as np
import gc
import os
from catboost import CatBoostClassifier, Pool

# Настройки
MODELS_DIR = "models_v7_meta"
DATA_VERSION = "v4"
N_CHUNKS = 10
os.makedirs(MODELS_DIR, exist_ok=True)

def train_v7():
    print("--- Phase 5: Training Hybrid Meta-Model (v7) ---")
    
    # 1. Загрузка таргетов и всех мета-фич (они небольшие, влезут в RAM)
    print("Loading targets and hybrid meta-features...")
    y_full = pl.read_parquet('data/train_target.parquet')
    train_meta = pl.read_parquet('data/train_meta_hybrid.parquet')
    target_names = [col for col in y_full.columns if col.startswith("target_")]
    meta_cols = [col for col in train_meta.columns if col.startswith("meta_")]

    # Определяем базовые фичи по первому чанку
    first_chunk = pl.read_parquet(f'data/X_train_{DATA_VERSION}_part_0.parquet')
    base_feature_cols = [c for c in first_chunk.columns if c != "customer_id"]
    cat_features = [c for c in first_chunk.columns if "cat_feature" in c.lower()]
    
    # Итоговый список фич для модели v7
    all_features = base_feature_cols + meta_cols
    print(f"Features: {len(base_feature_cols)} base + {len(meta_cols)} meta = {len(all_features)} total")
    del first_chunk
    gc.collect()

    # --- ФАЗА 1: ОБУЧЕНИЕ ЧАНКАМИ ---
    for chunk_idx in range(N_CHUNKS):
        chunk_path = f'data/X_train_{DATA_VERSION}_part_{chunk_idx}.parquet'
        if not os.path.exists(chunk_path): continue
        
        print(f"\n>>> [Chunk {chunk_idx+1}/{N_CHUNKS}] Training with Meta-features...")
        X_chunk = pl.read_parquet(chunk_path)
        
        # Джойним базу, таргеты и мета-фичи
        # Мы используем left join с мета-фичами, так как они уже OOF (правильно распределены)
        data_chunk = X_chunk.join(y_full, on="customer_id", how="left").join(train_meta, on="customer_id", how="left")
        
        train_pool = Pool(
            data=data_chunk.select(all_features).to_pandas(),
            label=data_chunk.select(target_names).to_pandas(),
            cat_features=cat_features
        )
        
        model = CatBoostClassifier(
            loss_function='MultiLogloss',
            eval_metric='MultiLogloss',
            iterations=1200, 
            depth=6, # Глубина 6 оптимальна для работы с мета-фичами
            learning_rate=0.04,
            l2_leaf_reg=10,
            task_type='GPU',
            bootstrap_type='Bernoulli',
            subsample=0.9,
            random_seed=42,
            verbose=100
        )
        
        model.fit(train_pool)
        model.save_model(f"{MODELS_DIR}/model_v7_chunk_{chunk_idx}.cbm")
        
        # Выведем важность первых 5 фич для интереса
        imp = model.get_feature_importance()
        top_idx = np.argsort(imp)[-5:][::-1]
        print("Top 5 features for this chunk:")
        for idx in top_idx:
            print(f" - {all_features[idx]}: {imp[idx]:.4f}")

        del X_chunk, data_chunk, train_pool, model
        gc.collect()

    # --- ФАЗА 2: ИНФЕРЕНС ---
    print(f"\n--- Phase 2: Inference v7 ---")
    test_meta = pl.read_parquet('data/test_meta_hybrid.parquet')
    all_sub_parts = []
    
    for t_idx in range(N_CHUNKS):
        t_path = f'data/X_test_{DATA_VERSION}_part_{t_idx}.parquet'
        if not os.path.exists(t_path): continue
        
        print(f"Predicting test chunk {t_idx+1}/{N_CHUNKS}...")
        X_test_chunk = pl.read_parquet(t_path).join(test_meta, on="customer_id", how="left")
        res_chunk = X_test_chunk.select("customer_id")
        X_test_feats = X_test_chunk.select(all_features).to_pandas()
        
        chunk_preds = []
        for c_idx in range(N_CHUNKS):
            m_path = f"{MODELS_DIR}/model_v7_chunk_{c_idx}.cbm"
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

    print("\nSaving final v7 submission...")
    submission = pl.concat(all_sub_parts)
    submission.write_parquet("data/sample_submit_v7.parquet")
    print("Done! v7 (Hybrid Meta) is ready.")

if __name__ == "__main__":
    train_v7()
