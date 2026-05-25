import polars as pl
import numpy as np
import gc
import os
from catboost import CatBoostClassifier

def select_features_per_target_cpu():
    """
    Версия для Ryzen 7:
    Использует многопоточность CPU (8 ядер) для быстрого отбора признаков.
    Берет выборку данных из v4 чанков для оценки важности.
    """
    print("--- Ryzen 7 Edition: Per-Target Feature Selection ---")
    
    # Путь для сохранения списков признаков
    save_dir = 'data/selected_features'
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Загрузка таргетов
    print("Loading targets...")
    y_full = pl.read_parquet('data/train_target.parquet')
    target_names = [col for col in y_full.columns if col.startswith("target_")]

    # 2. Загрузка признаков (берем первые 3 чанка v4, это ~225к строк)
    # Этого объема более чем достаточно для качественного отбора признаков.
    print("Loading feature chunks (v4)...")
    chunks = []
    for i in range(3):
        p = f'data/X_train_v4_part_{i}.parquet'
        if os.path.exists(p):
            chunks.append(pl.read_parquet(p))
    
    if not chunks:
        print("Error: v4 data chunks not found! Run preprocess_v4.py first.")
        return

    X_train = pl.concat(chunks)
    feature_cols = [c for c in X_train.columns if c != "customer_id"]
    cat_features = [c for c in X_train.columns if "cat_feature" in c.lower()]
    
    print(f"Total rows for analysis: {X_train.height:,}")
    print(f"Total features to check: {len(feature_cols)}")

    # 3. Синхронизация данных
    print("Joining features with targets...")
    data = X_train.join(y_full, on="customer_id", how="inner")
    
    # Очищаем память
    del X_train, y_full
    gc.collect()
    
    # 4. Цикл отбора для каждого таргета
    for target in target_names:
        print(f"\n>>> Analyzing {target}...")
        
        # Балансировка: берем все 1, и разумное кол-во 0 для репрезентативности
        positives = data.filter(pl.col(target) == 1)
        # Для редких таргетов берем минимум 15000 фоновых строк
        neg_count = max(len(positives), min(15000, data.filter(pl.col(target) == 0).height))
        negatives = data.filter(pl.col(target) == 0).sample(n=neg_count, seed=42)
        
        balanced_chunk = pl.concat([positives, negatives]).sample(fraction=1.0, shuffle=True, seed=42)
        
        if balanced_chunk.height < 50:
            print(f"   Skipping {target}: insufficient positive samples ({len(positives)})")
            continue

        # Обучение на CPU
        # thread_count=8 использует все ядра вашего Ryzen 7
        model = CatBoostClassifier(
            iterations=300, 
            depth=5,
            task_type='CPU',
            thread_count=8, 
            verbose=0,
            random_seed=42
        )
        
        X_bal = balanced_chunk.select(feature_cols).to_pandas()
        y_bal = balanced_chunk[target].to_numpy()
        
        model.fit(X_bal, y_bal, cat_features=cat_features)
        
        # Извлекаем важность
        importance = model.get_feature_importance()
        # Сортируем и берем топ-300
        top_indices = np.argsort(importance)[-300:][::-1]
        top_features = [feature_cols[i] for i in top_indices if importance[i] > 0]
        
        # Сохраняем в текстовый файл
        with open(f'{save_dir}/{target}.txt', 'w') as f:
            for feat in top_features:
                f.write(f"{feat}\n")
        
        print(f"   Done. Selected {len(top_features)} features.")
        print(f"   Top signal: {top_features[0] if top_features else 'None'}")
        
        # Очистка внутри цикла
        del X_bal, y_bal, model, balanced_chunk
        gc.collect()

    print("\n" + "="*50)
    print("SUCCESS: All feature lists are saved in data/selected_features/")
    print("Transfer this folder to your GPU machine for training v6.")
    print("="*50)

if __name__ == "__main__":
    select_features_per_target_cpu()
