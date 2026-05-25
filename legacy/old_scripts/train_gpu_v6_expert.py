import polars as pl
import numpy as np
import gc
import os
from catboost import CatBoostClassifier

# Настройки путей
MODELS_DIR = "models_v6_expert"
SELECTED_FEATS_DIR = "data/selected_features"
DATA_VERSION = "v4"
os.makedirs(MODELS_DIR, exist_ok=True)

def train_v6():
    print(f"--- Phase 3: Expert Per-Target Training (v6) on {DATA_VERSION} data ---")
    
    # 1. Загрузка таргетов
    y_full = pl.read_parquet('data/train_target.parquet')
    target_names = [col for col in y_full.columns if col.startswith("target_")]

    # 2. Загрузка всех тренировочных данных v4 в RAM (16GB должно хватить)
    print("Loading all v4 chunks into RAM...")
    chunks = []
    for i in range(10):
        path = f'data/X_train_{DATA_VERSION}_part_{i}.parquet'
        if os.path.exists(path):
            chunks.append(pl.read_parquet(path))
    
    X_train_full = pl.concat(chunks)
    del chunks
    gc.collect()
    
    # Синхронизируем таргеты, сохраняя порядок X_train_full
    y_train = X_train_full.select("customer_id").join(y_full, on="customer_id", how="left")
    print(f"Total training rows: {X_train_full.height:,}")

    # 3. Цикл обучения (41 модель)
    for target in target_names:
        feat_file = f"{SELECTED_FEATS_DIR}/{target}.txt"
        if not os.path.exists(feat_file):
            print(f"Skipping {target}: feature list not found in {SELECTED_FEATS_DIR}")
            continue
            
        with open(feat_file, 'r') as f:
            selected_features = [line.strip() for line in f.readlines()]
            
        # Оставляем только те признаки, которые реально есть в v4
        selected_features = [f for f in selected_features if f in X_train_full.columns]
        cat_features = [c for c in selected_features if "cat_feature" in c.lower()]

        print(f"\n>>> Training Expert Model for {target} ({len(selected_features)} features)...")
        
        y_target = y_train[target].to_numpy()
        if np.unique(y_target).size < 2:
            print(f"   Skipping {target}: only one class present.")
            continue
            
        model = CatBoostClassifier(
            iterations=1000, 
            depth=6,
            learning_rate=0.03,
            l2_leaf_reg=5,
            task_type='GPU',
            verbose=200, # Лог каждые 200 итераций
            random_seed=42
        )
        
        # Обучаем на 300 признаках
        model.fit(
            X_train_full.select(selected_features).to_pandas(), 
            y_target, 
            cat_features=cat_features
        )
        model.save_model(f"{MODELS_DIR}/{target}_expert.cbm")
        
        del model
        gc.collect()

    print("\n--- Training Finished. Starting Global Inference... ---")
    
    # 4. Инференс на всех тестовых данных
    test_chunks = []
    for i in range(10):
        path = f'data/X_test_{DATA_VERSION}_part_{i}.parquet'
        if os.path.exists(path):
            test_chunks.append(pl.read_parquet(path))
    
    X_test_full = pl.concat(test_chunks)
    submission = X_test_full.select("customer_id")
    
    for target in target_names:
        m_path = f"{MODELS_DIR}/{target}_expert.cbm"
        if os.path.exists(m_path):
            print(f"Predicting {target}...")
            
            # Загружаем список признаков для этого таргета
            with open(f"{SELECTED_FEATS_DIR}/{target}.txt", 'r') as f:
                selected_features = [line.strip() for line in f.readlines()]
            selected_features = [f for f in selected_features if f in X_test_full.columns]
            
            m = CatBoostClassifier()
            m.load_model(m_path)
            
            # Предсказание
            p = m.predict_proba(X_test_full.select(selected_features).to_pandas())[:, 1]
            submission = submission.with_columns(pl.Series(f"predict_{target[7:]}", p.astype(np.float64)))
            
            del m
            gc.collect()

    # Сохраняем финальный результат
    submission.write_parquet("data/sample_submit_v6.parquet")
    print("\nDone! Expert submission saved as data/sample_submit_v6.parquet")
    print("Recommendation: Submit this file to see the power of individual feature selection.")

if __name__ == "__main__":
    train_v6()
