import polars as pl
import numpy as np
import gc
import os
import lightgbm as lgb
from concurrent.futures import ThreadPoolExecutor

# Папка для сохранения моделей
MODELS_DIR = "models_lgbm_v4"
os.makedirs(MODELS_DIR, exist_ok=True)
N_CHUNKS = 10

def train_single_target(args):
    target, X_train_pd, y_target, cat_features, lgbm_params, chunk_idx = args
    model_path = f"{MODELS_DIR}/{target}_chunk_{chunk_idx}.txt"
    
    # РЕЖИМ RESUME: Если модель уже есть, пропускаем
    if os.path.exists(model_path):
        return False

    if np.unique(y_target).size < 2: 
        return False
    
    train_data = lgb.Dataset(X_train_pd, label=y_target, categorical_feature=cat_features, free_raw_data=False)
    model = lgb.train(lgbm_params, train_data, num_boost_round=500)
    model.save_model(model_path)
    return True

def train_and_predict_lgbm():
    print("Loading targets...")
    y_full = pl.read_parquet('data/train_target.parquet')
    target_names = [col for col in y_full.columns if col.startswith("target_")]

    first_chunk = pl.read_parquet('data/X_train_processed_part_0.parquet')
    feature_cols = [c for c in first_chunk.columns if c != "customer_id"]
    cat_features = [c for c in first_chunk.columns if "cat_feature" in c.lower()]
    del first_chunk
    gc.collect()

    lgbm_params = {
        'objective': 'binary',
        'metric': 'auc',
        'device': 'gpu',
        'gpu_platform_id': 1, # Пробуем 1 для дискретной графики
        'gpu_device_id': 0,
        'gpu_use_dp': False,  # Использовать float32 (быстрее и меньше памяти)
        'learning_rate': 0.07,
        'num_leaves': 31,
        'verbose': -1,
        'force_col_wise': True,
    }

    for chunk_idx in range(N_CHUNKS):
        chunk_path = f'data/X_train_processed_part_{chunk_idx}.parquet'
        if not os.path.exists(chunk_path): continue
        
        # Проверяем, все ли 41 модели обучены для этого чанка
        check_all = [os.path.exists(f"{MODELS_DIR}/{t}_chunk_{chunk_idx}.txt") for t in target_names]
        if all(check_all):
            print(f"Chunk {chunk_idx+1} already fully trained. Skipping.")
            continue

        print(f"\n>>> [Chunk {chunk_idx+1}/{N_CHUNKS}] Processing...")
        X_chunk = pl.read_parquet(chunk_path)
        y_chunk = X_chunk.select("customer_id").join(y_full, on="customer_id", how="left")
        X_train_pd = X_chunk.select(feature_cols).to_pandas()
        
        # Обучаем таргеты внутри чанка (используем 2 потока для подготовки данных)
        # Больше 2-3 не рекомендую, может вылететь VRAM
        tasks = []
        for target in target_names:
            tasks.append((target, X_train_pd, y_chunk[target].to_numpy(), cat_features, lgbm_params, chunk_idx))
        
        print(f"Training targets with Resume logic...")
        trained_count = 0
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(train_single_target, tasks))
            trained_count = sum(results)
        
        print(f"Newly trained in this chunk: {trained_count}")
        del X_chunk, y_chunk, X_train_pd
        gc.collect()

    # --- ФАЗА 2: ИНФЕРЕНС ---
    # (Инференс обычно идет быстро, его не меняем, но добавим проверку существования)
    print("\n--- Phase 2: Inference ---")
    all_sub_parts = []
    for t_idx in range(N_CHUNKS):
        t_path = f'data/X_test_processed_part_{t_idx}.parquet'
        if not os.path.exists(t_path): continue
        
        print(f"Predicting test chunk {t_idx+1}/{N_CHUNKS}...")
        X_test_chunk = pl.read_parquet(t_path)
        res_chunk = X_test_chunk.select("customer_id")
        X_test_feats = X_test_chunk.select(feature_cols).to_pandas()
        
        for target in target_names:
            preds_list = []
            for c_idx in range(N_CHUNKS):
                m_path = f"{MODELS_DIR}/{target}_chunk_{c_idx}.txt"
                if os.path.exists(m_path):
                    m = lgb.Booster(model_file=m_path)
                    preds_list.append(m.predict(X_test_feats))
            
            if preds_list:
                avg_p = np.mean(preds_list, axis=0).astype(np.float64)
            else:
                avg_p = np.zeros(len(X_test_chunk), dtype=np.float64)
            res_chunk = res_chunk.with_columns(pl.Series(f"predict_{target[7:]}", avg_p))
            
        all_sub_parts.append(res_chunk)
        gc.collect()

    submission = pl.concat(all_sub_parts)
    submission.write_parquet("data/sample_submit_lgbm.parquet")
    print("Done!")

if __name__ == "__main__":
    train_and_predict_lgbm()
