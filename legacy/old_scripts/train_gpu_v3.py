import polars as pl
import numpy as np
import gc
import os
from catboost import CatBoostClassifier

# Папка для сохранения моделей
MODELS_DIR = "models_v3"
os.makedirs(MODELS_DIR, exist_ok=True)
N_CHUNKS = 10

def train_and_predict():
    # 1. Загрузка таргетов
    print("Loading targets...")
    y_full = pl.read_parquet('data/train_target.parquet')
    target_names = [col for col in y_full.columns if col.startswith("target_")]

    # --- ФАЗА 1: ОБУЧЕНИЕ ---
    print(f"\n--- Phase 1: Training on {N_CHUNKS} chunks ---")
    
    # Определяем фичи по первому чанку
    first_chunk = pl.read_parquet('data/X_train_processed_part_0.parquet')
    feature_cols = [c for c in first_chunk.columns if c != "customer_id"]
    cat_features = [c for c in first_chunk.columns if "cat_feature" in c.lower()]
    print(f"Features found: {len(feature_cols)} ({len(cat_features)} categorical)")
    del first_chunk
    gc.collect()

    for chunk_idx in range(N_CHUNKS):
        chunk_path = f'data/X_train_processed_part_{chunk_idx}.parquet'
        if not os.path.exists(chunk_path): continue
        
        print(f"\n>>> [Train Chunk {chunk_idx+1}/{N_CHUNKS}] Loading data...")
        X_chunk = pl.read_parquet(chunk_path)
        
        # ВАЖНО: Синхронизируем таргеты с фичами чанка по customer_id, сохраняя порядок X_chunk
        y_chunk = X_chunk.select("customer_id").join(y_full, on="customer_id", how="left")
        
        print(f"Training 41 models for chunk {chunk_idx+1}...")
        for target in target_names:
            y_target = y_chunk[target].to_numpy()
            
            # Проверка на наличие обоих классов (Mandate Gemini)
            if np.unique(y_target).size < 2:
                continue
                
            model = CatBoostClassifier(
                iterations=600, # Увеличено для новых фич
                depth=5,
                learning_rate=0.05,
                task_type='GPU',
                verbose=0,
                random_seed=42 + chunk_idx
            )
            
            # Обучаем на признаках (без ID)
            model.fit(X_chunk.select(feature_cols), y_target, cat_features=cat_features)
            model.save_model(f"{MODELS_DIR}/{target}_chunk_{chunk_idx}.cbm")
            
        del X_chunk, y_chunk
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
        X_test_feats = X_test_chunk.select(feature_cols)
        
        for target in target_names:
            preds_list = []
            for c_idx in range(N_CHUNKS):
                m_path = f"{MODELS_DIR}/{target}_chunk_{c_idx}.cbm"
                if os.path.exists(m_path):
                    m = CatBoostClassifier()
                    m.load_model(m_path)
                    # Получаем вероятности
                    p = m.predict(X_test_feats, prediction_type='Probability')[:, 1]
                    preds_list.append(p)
            
            # Усредняем предсказания всех чанков и принудительно переводим в Float64
            if preds_list:
                avg_p = np.mean(preds_list, axis=0).astype(np.float64)
            else:
                avg_p = np.zeros(len(X_test_chunk), dtype=np.float64)
                
            res_chunk = res_chunk.with_columns(pl.Series(f"predict_{target[7:]}", avg_p))
            
        all_sub_parts.append(res_chunk)
        del X_test_chunk, X_test_feats
        gc.collect()

    # Финальная сборка сабмита
    print("\nAssembling final submission...")
    submission = pl.concat(all_sub_parts)
    
    # Гарантируем Float64 для всех колонок предсказаний
    predict_cols = [c for c in submission.columns if "predict" in c]
    submission = submission.with_columns([pl.col(c).cast(pl.Float64) for c in predict_cols])
    
    # Сохраняем результат
    submission.write_parquet("data/sample_submit.parquet")
    print(f"Success! Final submission saved to data/sample_submit.parquet")
    print(f"Final shape: {submission.shape}")

if __name__ == "__main__":
    train_and_predict()
