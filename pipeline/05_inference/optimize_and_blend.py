import polars as pl
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize
import os

def optimize_and_blend():
    print("--- Phase 6: Per-Target Weight Optimization ---")
    
    # 1. Загрузка данных для оптимизации (OOF и истинные таргеты)
    train_meta_path = 'data/train_meta_hybrid.parquet'
    train_target_path = 'data/train_target.parquet'
    
    if not os.path.exists(train_meta_path):
        print("Error: train_meta_hybrid.parquet not found!")
        return

    print("Loading OOF predictions and true targets...")
    train_meta = pl.read_parquet(train_meta_path)
    y_full = pl.read_parquet(train_target_path)
    
    # Синхронизируем
    data = train_meta.join(y_full, on="customer_id", how="inner")
    target_names = [col for col in y_full.columns if col.startswith("target_")]
    
    # 2. Загрузка финальных предсказаний для теста
    print("Loading test predictions...")
    test_meta = pl.read_parquet('data/test_meta_hybrid.parquet')
    
    # 3. Оптимизация весов для каждого таргета
    print("\nOptimizing weights for 41 targets...")
    final_test_preds = test_meta.select("customer_id")
    
    target_weights = []
    
    for target in target_names:
        y_true = data[target].to_numpy()
        # Извлекаем OOF предсказания двух моделей
        cb_oof = data[f"meta_cb_{target}"].to_numpy()
        lgbm_oof = data[f"meta_lgbm_{target}"].to_numpy()
        
        if len(np.unique(y_true)) < 2:
            print(f"Skipping {target}: only one class.")
            continue

        # Функция для минимизации (отрицательный AUC)
        def auc_loss(w):
            blend = w * cb_oof + (1 - w) * lgbm_oof
            return -roc_auc_score(y_true, blend)

        # Ищем идеальный вес w (от 0 до 1)
        res = minimize(auc_loss, x0=[0.5], bounds=[(0, 1)], method='L-BFGS-B')
        best_w = res.x[0]
        best_auc = -res.fun
        
        # Считаем AUC для одиночных моделей для сравнения
        auc_cb = roc_auc_score(y_true, cb_oof)
        auc_lgbm = roc_auc_score(y_true, lgbm_oof)
        
        target_weights.append({
            'target': target,
            'w_cb': best_w,
            'w_lgbm': 1-best_w,
            'gain': best_auc - max(auc_cb, auc_lgbm)
        })

        # Применяем лучшие веса к тесту
        cb_test = test_meta[f"meta_cb_{target}"].to_numpy()
        lgbm_test = test_meta[f"meta_lgbm_{target}"].to_numpy()
        final_blend = best_w * cb_test + (1 - best_w) * lgbm_test
        
        final_test_preds = final_test_preds.with_columns(
            pl.Series(f"predict_{target[7:]}", final_blend.astype(np.float64))
        )

    # 4. Анализ результатов
    weights_df = pl.DataFrame(target_weights)
    print("\nOptimization Summary:")
    print(f"Average Gain over best single model: {weights_df['gain'].mean():.5f}")
    print(f"Targets where LGBM is better (w_cb < 0.2): {len(weights_df.filter(pl.col('w_cb') < 0.2))}")
    print(f"Targets where CatBoost is better (w_cb > 0.8): {len(weights_df.filter(pl.col('w_cb') > 0.8))}")

    # 5. Сохранение
    save_path = "data/submission_optimized_per_target.parquet"
    final_test_preds.write_parquet(save_path)
    print(f"\n✅ Final optimized submission saved to: {save_path}")

if __name__ == "__main__":
    optimize_and_blend()
