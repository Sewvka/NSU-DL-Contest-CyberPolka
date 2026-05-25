import polars as pl
import numpy as np
import gc
import os
from catboost import CatBoostClassifier

def select_features_per_target():
    print("--- Phase 2.3: Per-Target Feature Selection (DL-main style) ---")
    
    os.makedirs('data/selected_features', exist_ok=True)
    
    # Загружаем таргеты и один чанк данных для анализа колонок
    y_full = pl.read_parquet('data/train_target.parquet')
    X_sample = pl.read_parquet('data/X_train_v4_part_0.parquet')
    
    target_names = [col for col in y_full.columns if col.startswith("target_")]
    feature_cols = [c for c in X_sample.columns if c != "customer_id"]
    cat_features = [c for c in X_sample.columns if "cat_feature" in c.lower()]
    
    # Объединяем для анализа (берем 2 чанка для надежности, ~150к строк)
    X_sample_2 = pl.read_parquet('data/X_train_v4_part_1.parquet')
    X_train = pl.concat([X_sample, X_sample_2])
    del X_sample, X_sample_2
    gc.collect()
    
    # Синхронизируем таргеты
    data = X_train.join(y_full, on="customer_id", how="left")
    
    for target in target_names:
        print(f"Selecting features for {target}...")
        
        # 1. Балансировка: берем все 1, и столько же 0 (но не менее 10к строк всего)
        positives = data.filter(pl.col(target) == 1)
        negatives = data.filter(pl.col(target) == 0).sample(
            n=max(len(positives), min(10000, data.filter(pl.col(target) == 0).height)), 
            seed=42
        )
        balanced_chunk = pl.concat([positives, negatives]).shuffle(seed=42)
        
        if balanced_chunk.height < 100:
            print(f"Skipping {target}: too few positive samples.")
            continue

        # 2. Быстрое обучение для оценки важности
        model = CatBoostClassifier(
            iterations=200,
            depth=4,
            task_type='GPU',
            verbose=0,
            random_seed=42
        )
        
        X_bal = balanced_chunk.select(feature_cols).to_pandas()
        y_bal = balanced_chunk[target].to_numpy()
        
        model.fit(X_bal, y_bal, cat_features=cat_features)
        
        # 3. Сохраняем топ-300
        importance = model.get_feature_importance()
        top_indices = np.argsort(importance)[-300:][::-1]
        top_features = [feature_cols[i] for i in top_indices]
        
        with open(f'data/selected_features/{target}.txt', 'w') as f:
            for feat in top_features:
                f.write(f"{feat}\n")
        
        print(f"   Done. Top feature: {top_features[0]}")
        del X_bal, y_bal, model, balanced_chunk
        gc.collect()

if __name__ == "__main__":
    select_features_per_target()
