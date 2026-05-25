import polars as pl
import numpy as np
import gc
import os
import lightgbm as lgb

# Папка для сохранения моделей
MODELS_DIR = "models_lgbm_v4"
os.makedirs(MODELS_DIR, exist_ok=True)
N_CHUNKS = 10

def train_and_predict_lgbm():
    # 1. Загрузка таргетов
    print("Loading targets...")
    y_full = pl.read_parquet('data/train_target.parquet')
    target_names = [col for col in y_full.columns if col.startswith("target_")]

    # --- ФАЗА 1: ОБУЧЕНИЕ ---
    print(f"\n--- Phase 1: LightGBM Training on {N_CHUNKS} chunks (GPU) ---")
    
    # Определяем фичи по первому чанку
    first_chunk = pl.read_parquet('data/X_train_processed_part_0.parquet')
    feature_cols = [c for c in first_chunk.columns if c != "customer_id"]
    cat_features = [c for c in first_chunk.columns if "cat_feature" in c.lower()]
    print(f"Features: {len(feature_cols)} | Categorical: {len(cat_features)}")
    del first_chunk
    gc.collect()

    # Настройки LightGBM для GPU
    lgbm_params = {
        'objective': 'binary',
        'metric': 'auc',
        'device': 'gpu',
        'gpu_platform_id': 0,
        'gpu_device_id': 0,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'force_col_wise': True, # Важно для стабильности на 6GB VRAM
    }

    for chunk_idx in range(N_CHUNKS):
        chunk_path = f'data/X_train_processed_part_{chunk_idx}.parquet'
        if not os.path.exists(chunk_path): continue
        
        print(f"\n>>> [Train Chunk {chunk_idx+1}/{N_CHUNKS}] Loading data...")
        X_chunk = pl.read_parquet(chunk_path)
        y_chunk = X_chunk.select("customer_id").join(y_full, on="customer_id", how="left")
        
        # Подготовка данных (LGBM умеет работать с pandas)
        X_train_pd = X_chunk.select(feature_cols).to_pandas()
        
        print(f"Training models for all targets in chunk {chunk_idx+1}...")
        for target in target_names:
            y_target = y_chunk[target].to_numpy()
            
            if np.unique(y_target).size < 2: continue
            
            # Создаем датасет для LGBM
            train_data = lgb.Dataset(X_train_pd, label=y_target, categorical_feature=cat_features)
            
            # Обучаем (iterations для LGBM это num_boost_round)
            model = lgb.train(lgbm_params, train_data, num_boost_round=500)
            
            # Сохраняем (LGBM сохраняет в текстовый формат)
            model.save_model(f"{MODELS_DIR}/{target}_chunk_{chunk_idx}.txt")
            
        del X_chunk, y_chunk, X_train_pd
        gc.collect()

    # --- ФАЗА 2: ИНФЕРЕНС В FLOAT64 ---
    print(f"\n--- Phase 2: LGBM Inference (Exporting to Float64) ---")
    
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
            
            # Усредняем и принудительно переводим в Float64
            if preds_list:
                avg_p = np.mean(preds_list, axis=0).astype(np.float64)
            else:
                avg_p = np.zeros(len(X_test_chunk), dtype=np.float64)
                
            res_chunk = res_chunk.with_columns(pl.Series(f"predict_{target[7:]}", avg_p))
            
        all_sub_parts.append(res_chunk)
        del X_test_chunk, X_test_feats
        gc.collect()

    print("\nSaving final LGBM submission...")
    submission = pl.concat(all_sub_parts)
    
    # Гарантируем Float64
    predict_cols = [c for c in submission.columns if "predict" in c]
    submission = submission.with_columns([pl.col(c).cast(pl.Float64) for c in predict_cols])
    
    submission.write_parquet("data/sample_submit_lgbm.parquet")
    print(f"Success! LGBM results saved to data/sample_submit_lgbm.parquet")

if __name__ == "__main__":
    train_and_predict_lgbm()
