import polars as pl
import numpy as np
import gc
import os
from catboost import Pool, CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

def optimize_dtypes(df):
    for col in df.columns:
        if df[col].dtype == pl.Float64:
            df = df.with_columns(pl.col(col).cast(pl.Float32))
        elif df[col].dtype == pl.Int64 and col != "customer_id":
            df = df.with_columns(pl.col(col).cast(pl.Int32))
    return df

def add_engineered_features(df):
    num_cols = [c for c in df.columns if "num_feature" in c.lower()]
    print("Adding engineered features...")
    df = df.with_columns(
        pl.sum_horizontal(pl.all().is_null()).alias("null_count").cast(pl.Int32),
        pl.sum_horizontal(pl.col(num_cols).fill_null(0)).alias("num_feature_sum").cast(pl.Float32)
    )
    return df

def load_full_data(main_path, extra_path, target_path=None, n_rows=100000):
    print(f"Loading {main_path} and {extra_path} (n_rows={n_rows})...")
    main = pl.read_parquet(main_path, n_rows=n_rows)
    extra = pl.read_parquet(extra_path, n_rows=n_rows)
    df = main.join(extra, on="customer_id")
    del main, extra
    gc.collect()
    
    df = add_engineered_features(df)
    df = optimize_dtypes(df)
    
    cat_features = [c for c in df.columns if "cat_feature" in c.lower()]
    df = df.with_columns(pl.col(cat_features).cast(pl.Int32))
    
    if target_path:
        target = pl.read_parquet(target_path, n_rows=n_rows)
        return df, target, cat_features
    return df, cat_features

# 1. Load Train Data
X_full, y_full, cat_features = load_full_data(
    'data/train_main_features.parquet', 
    'data/train_extra_features.parquet',
    'data/train_target.parquet',
    n_rows=100000
)

target_names = [col for col in y_full.columns if col.startswith("target_")]
feature_cols = [c for c in X_full.columns if c != "customer_id"]

# Split indices to save memory
indices = np.arange(X_full.height)
train_idx, val_idx = train_test_split(indices, test_size=0.15, random_state=42)

print(f"Feature set size: {len(feature_cols)} features")
print(f"Estimated features size: {X_full.estimated_size('mb'):.2f} MB")

# 2. Train and Predict Target-by-Target
auc_scores = {}
test_predictions = {}

# Load Test Data (also limited for dry run)
X_test_full, _ = load_full_data(
    'data/test_main_features.parquet', 
    'data/test_extra_features.parquet',
    n_rows=50000
)
test_customer_ids = X_test_full.select("customer_id")
X_test_pd = X_test_full.select(feature_cols).to_pandas()
del X_test_full
gc.collect()

for target in target_names:
    y_target = y_full.select(target)
    
    # Diversity check
    if y_target.select(pl.col(target).n_unique()).to_numpy()[0][0] < 2:
        print(f"Skipping {target}: only one class present.")
        auc_scores[target] = 0.5
        test_predictions[target] = np.zeros(len(X_test_pd))
        continue
        
    print(f"\n>>> Training for {target}...")
    
    # Extract subsets for training
    X_train_part = X_full[train_idx].select(feature_cols).to_pandas()
    y_train_part = y_full[train_idx].select(target).to_pandas()
    X_val_part = X_full[val_idx].select(feature_cols).to_pandas()
    y_val_part = y_full[val_idx].select(target).to_pandas()
    
    train_pool = Pool(X_train_part, y_train_part, cat_features=cat_features)
    val_pool = Pool(X_val_part, y_val_part, cat_features=cat_features)
    
    model = CatBoostClassifier(
        iterations=200, 
        depth=4, # Shallower for speed and memory
        learning_rate=0.1,
        loss_function='Logloss',
        eval_metric='AUC',
        random_seed=42,
        verbose=100,
        task_type='CPU',
        early_stopping_rounds=20
    )
    
    model.fit(train_pool, eval_set=val_pool)
    
    # Evaluation
    val_preds = model.predict(val_pool, prediction_type='Probability')[:, 1]
    score = roc_auc_score(y_val_part, val_preds)
    auc_scores[target] = score
    print(f"AUC for {target}: {score:.4f}")
    
    # Inference
    test_predictions[target] = model.predict(X_test_pd, prediction_type='Probability')[:, 1]
    
    # Cleanup for next target
    del X_train_part, y_train_part, X_val_part, y_val_part, train_pool, val_pool
    gc.collect()

# 3. Finalize
mean_auc = np.mean(list(auc_scores.values()))
print(f"\nFinal Mean ROC-AUC: {mean_auc:.4f}")

# Update STATS.md
with open("STATS.md", "a") as f:
    f.write(f"\n## Run {np.datetime64('now')}\n- Mean ROC-AUC: {mean_auc:.4f}\n")

# Create Submission
submission = test_customer_ids.with_columns([
    pl.Series(name=f"predict_{t.replace('target_', '')}", values=test_predictions[t]).cast(pl.Float64) for t in target_names
])

# Ensure correct column order as per sample_submit
submission_cols = ["customer_id"] + [f"predict_{t.replace('target_', '')}" for t in target_names]
submission = submission.select(submission_cols)

submission.write_parquet("data/sample_submit.parquet")
print("Submission saved to data/sample_submit.parquet")
