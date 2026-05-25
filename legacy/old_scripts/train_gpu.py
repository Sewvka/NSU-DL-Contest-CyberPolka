import polars as pl
import numpy as np
import gc
import os
from catboost import CatBoostClassifier

MODELS_DIR = "models_chunks"
os.makedirs(MODELS_DIR, exist_ok=True)
N_CHUNKS = 10 

print(f"--- PHASE 1: Training in {N_CHUNKS} Chunks (RAM/VRAM Saver) ---")

y_full = pl.read_parquet('data/train_target.parquet')
target_names = [col for col in y_full.columns if col.startswith("target_")]

for chunk_idx in range(N_CHUNKS):
    chunk_path = f'data/X_train_processed_part_{chunk_idx}.parquet'
    if not os.path.exists(chunk_path):
        print(f"Chunk {chunk_path} not found, skipping...")
        continue
        
    print(f"\n>>> [Chunk {chunk_idx + 1}/{N_CHUNKS}] Loading Train data from {chunk_path}...")
    X_chunk_df = pl.read_parquet(chunk_path)
    
    if chunk_idx == 0:
        feature_cols = [c for c in X_chunk_df.columns if c != "customer_id"]
        cat_features = [c for c in X_chunk_df.columns if "cat_feature" in c.lower()]

    # Явное приведение категориальных признаков к Int32, чтобы CatBoost не ругался на Float
    X_chunk = X_chunk_df.select(feature_cols).with_columns(
        [pl.col(c).cast(pl.Int32) for c in cat_features]
    )
    
    # Синхронизация y с x через customer_id (на всякий случай, если порядок сбился)
    # Но в preprocess.py slice() должен сохранять порядок.
    # Для надежности можно сделать join, но slice() в Polars детерминирован.
    # Мы предполагаем, что y_full соответствует исходному порядку, который сохранился в чанках.
    total_rows = y_full.height
    chunk_size = total_rows // N_CHUNKS
    start = chunk_idx * chunk_size
    length = chunk_size if chunk_idx < N_CHUNKS - 1 else total_rows - start
    
    print(f"Training models for all targets on chunk {chunk_idx + 1}...")
    for target in target_names:
        y_target_chunk = y_full.select(target).slice(start, length).to_numpy().flatten()
        
        # Проверка на наличие обоих классов в чанке
        if np.unique(y_target_chunk).size < 2:
            continue
            
        model = CatBoostClassifier(
            iterations=400, 
            depth=4,
            learning_rate=0.06,
            random_seed=42 + chunk_idx,
            task_type='GPU',
            devices='0',
            verbose=0 
        )
        
        # Передаем Polars напрямую, CatBoost внутри оптимизирует загрузку на GPU
        model.fit(X_chunk, y_target_chunk, cat_features=cat_features)
        model.save_model(f"{MODELS_DIR}/{target}_chunk_{chunk_idx}.cbm")
        
        del model, y_target_chunk
    
    del X_chunk
    gc.collect()

# Очистка всего трейна
del y_full
gc.collect()

print("\n--- PHASE 2: Inference in Chunks (RAM Saver) ---")
# Теперь и ТЕСТ предсказываем по частям, используя уже нарезанные файлы
all_sub_parts = []

for t_chunk_idx in range(N_CHUNKS):
    t_chunk_path = f'data/X_test_processed_part_{t_chunk_idx}.parquet'
    if not os.path.exists(t_chunk_path):
        continue
        
    print(f"\n>>> [Test Chunk {t_chunk_idx + 1}/{N_CHUNKS}] Predicting from {t_chunk_path}...")
    X_test_chunk = pl.read_parquet(t_chunk_path)
    
    # Результаты для этого куска теста
    sub_chunk = X_test_chunk.select("customer_id")
    # Явное приведение категориальных признаков к Int32 для теста
    X_test_chunk_feats = X_test_chunk.select(feature_cols).with_columns(
        [pl.col(c).cast(pl.Int32) for c in cat_features]
    )
    t_length = X_test_chunk.height
    
    for target in target_names:
        preds_for_target = []
        for c_idx in range(N_CHUNKS):
            m_path = f"{MODELS_DIR}/{target}_chunk_{c_idx}.cbm"
            if os.path.exists(m_path):
                m = CatBoostClassifier()
                m.load_model(m_path)
                # Предсказываем по кусочку
                preds_for_target.append(m.predict(X_test_chunk_feats, prediction_type='Probability')[:, 1])
                del m
        
        if preds_for_target:
            avg_p = np.mean(preds_for_target, axis=0)
        else:
            avg_p = np.zeros(t_length, dtype=np.float64)
            
        sub_chunk = sub_chunk.with_columns(pl.Series(name=f"predict_{target[7:]}", values=avg_p.astype(np.float64)))
    
    all_sub_parts.append(sub_chunk)
    del X_test_chunk, X_test_chunk_feats, sub_chunk
    gc.collect()

print("\nAssembling and saving submission...")
submission = pl.concat(all_sub_parts)
submission.write_parquet("data/sample_submit.parquet")
print("Done! All stages finished successfully.")
