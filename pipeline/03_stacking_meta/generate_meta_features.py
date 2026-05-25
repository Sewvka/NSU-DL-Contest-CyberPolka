import polars as pl
import numpy as np
import gc
import os
from catboost import CatBoostClassifier

def generate_oof_meta():
    print("--- Phase 4: Generating Meta-Features (OOF) ---")
    
    MODELS_DIR = "models_v5_final"
    DATA_VERSION = "v4"
    N_CHUNKS = 10
    
    y_full = pl.read_parquet('data/train_target.parquet')
    target_names = [col for col in y_full.columns if col.startswith("target_")]
    
    # 1. Генерируем OOF для TRAIN
    print("Generating OOF for Train set...")
    oof_parts = []
    
    # Загружаем все 10 моделей заранее в список, чтобы не читать диск постоянно
    models = []
    for i in range(N_CHUNKS):
        m = CatBoostClassifier()
        m.load_model(f"{MODELS_DIR}/model_v5_chunk_{i}.cbm")
        models.append(m)
    
    for chunk_idx in range(N_CHUNKS):
        print(f"Processing Train Chunk {chunk_idx+1}/{N_CHUNKS}...")
        X_chunk = pl.read_parquet(f'data/X_train_{DATA_VERSION}_part_{chunk_idx}.parquet')
        ids = X_chunk.select("customer_id")
        X_feats = X_chunk.drop("customer_id").to_pandas()
        
        # Для этого чанка используем ВСЕ модели, КРОМЕ той, что на нем училась
        other_models_idx = [i for i in range(N_CHUNKS) if i != chunk_idx]
        
        preds_sum = []
        for m_idx in other_models_idx:
            preds_sum.append(models[m_idx].predict_proba(X_feats))
        
        # Усредняем (это и есть наш OOF без утечки)
        avg_preds = np.mean(preds_sum, axis=0)
        
        # Создаем таблицу мета-фич для чанка
        meta_chunk = ids
        for i, target in enumerate(target_names):
            meta_chunk = meta_chunk.with_columns(pl.Series(f"meta_{target}", avg_preds[:, i]))
        
        oof_parts.append(meta_chunk)
        del X_chunk, X_feats, avg_preds
        gc.collect()

    # Сохраняем мета-фичи тренировки
    train_meta = pl.concat(oof_parts)
    train_meta.write_parquet("data/train_meta_features.parquet")
    print(f"Saved Train Meta: {train_meta.shape}")
    del oof_parts, train_meta
    gc.collect()

    # 2. Генерируем мета-фичи для TEST
    print("\nGenerating Meta-Features for Test set...")
    test_meta_parts = []
    
    for chunk_idx in range(N_CHUNKS):
        print(f"Processing Test Chunk {chunk_idx+1}/{N_CHUNKS}...")
        X_test_chunk = pl.read_parquet(f'data/X_test_{DATA_VERSION}_part_{chunk_idx}.parquet')
        ids = X_test_chunk.select("customer_id")
        X_test_feats = X_test_chunk.drop("customer_id").to_pandas()
        
        # Для теста используем среднее вообще всех 10 моделей
        preds_sum = []
        for m in models:
            preds_sum.append(m.predict_proba(X_test_feats))
            
        avg_preds = np.mean(preds_sum, axis=0)
        
        meta_chunk = ids
        for i, target in enumerate(target_names):
            meta_chunk = meta_chunk.with_columns(pl.Series(f"meta_{target}", avg_preds[:, i]))
            
        test_meta_parts.append(meta_chunk)
        del X_test_chunk, X_test_feats, avg_preds
        gc.collect()

    test_meta = pl.concat(test_meta_parts)
    test_meta.write_parquet("data/test_meta_features.parquet")
    print(f"Saved Test Meta: {test_meta.shape}")

if __name__ == "__main__":
    generate_oof_meta()
