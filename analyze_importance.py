import polars as pl
import numpy as np
import os
import json
from catboost import CatBoostClassifier

def analyze_feature_importance():
    print("--- Phase 2: Feature Importance Analysis ---")
    
    MODELS_DIR = "models_v4_multi"
    
    # 1. Проверяем наличие моделей
    model_files = [f for f in os.listdir(MODELS_DIR) if f.endswith(".cbm")]
    if not model_files:
        print(f"Error: No models found in {MODELS_DIR}")
        return

    print(f"Analyzing {len(model_files)} chunk models...")
    
    all_importances = []
    feature_names = None

    # 2. Собираем важность из каждой модели
    for m_file in model_files:
        m_path = os.path.join(MODELS_DIR, m_file)
        model = CatBoostClassifier()
        model.load_model(m_path)
        
        # Получаем важность
        imp = model.get_feature_importance()
        all_importances.append(imp)
        
        if feature_names is None:
            feature_names = model.feature_names_
            
    # 3. Усредняем по всем чанкам
    avg_importance = np.mean(all_importances, axis=0)
    
    # Создаем отчет
    importance_df = pl.DataFrame({
        "feature": feature_names,
        "importance": avg_importance
    }).sort("importance", descending=True)

    # 4. Выделяем "мусорные" признаки (важность < 0.001)
    # Порог можно настроить, 0.001 - очень консервативный выбор
    garbage_features = importance_df.filter(pl.col("importance") < 0.001)["feature"].to_list()
    
    print(f"\nTotal features: {len(feature_names)}")
    print(f"Top 10 features:")
    print(importance_df.head(10))
    
    print(f"\nFound {len(garbage_features)} features with near-zero importance.")
    
    # 5. Сохраняем результаты
    # Сохраняем полный отчет в CSV
    importance_df.write_csv("data/feature_importance_report.csv")
    
    # Сохраняем список на удаление в JSON
    with open("data/features_to_remove.json", "w") as f:
        json.dump(garbage_features, f)
        
    print(f"\nResults saved:")
    print(f" - Detailed report: data/feature_importance_report.csv")
    print(f" - Removal list: data/features_to_remove.json")
    
    # Считаем потенциальную экономию
    reduction_pct = (len(garbage_features) / len(feature_names)) * 100
    print(f"Potential feature reduction: {reduction_pct:.2f}%")

if __name__ == "__main__":
    analyze_feature_importance()
