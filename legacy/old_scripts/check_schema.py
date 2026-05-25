import polars as pl
import os

def check_file(path, name):
    if not os.path.exists(path):
        print(f"File {path} NOT FOUND")
        return None
    
    df = pl.scan_parquet(path)
    cols = df.collect_schema().names()
    print(f"--- {name} ({path}) ---")
    print(f"Rows count: {df.select(pl.len()).collect().item()}")
    print(f"Total columns: {len(cols)}")
    
    cat_cols = [c for c in cols if "cat_feature" in c.lower()]
    num_cols = [c for c in cols if "num_feature" in c.lower()]
    other_cols = [c for c in cols if c not in cat_cols and c not in num_cols]
    
    print(f"Categorical: {len(cat_cols)}")
    print(f"Numerical: {len(num_cols)}")
    print(f"Other: {other_cols}")
    if len(cols) > 10:
        print(f"First 10 columns: {cols[:10]}")
    return cols

print("=== TRAINING DATA ===")
targets = check_file('data/train_target.parquet', 'TARGETS')
main_train = check_file('data/train_main_features.parquet', 'MAIN FEATURES TRAIN')
extra_train = check_file('data/train_extra_features.parquet', 'EXTRA FEATURES TRAIN')

print("\n=== TEST DATA ===")
main_test = check_file('data/test_main_features.parquet', 'MAIN FEATURES TEST')
extra_test = check_file('data/test_extra_features.parquet', 'EXTRA FEATURES TEST')

# Alignment checks
def check_alignment(path1, path2, label):
    id1 = pl.read_parquet(path1, columns=['customer_id'])['customer_id']
    id2 = pl.read_parquet(path2, columns=['customer_id'])['customer_id']
    match = (id1 == id2).all()
    print(f"Alignment {label}: {match}")

print("\n=== ALIGNMENT CHECKS ===")
if targets and main_train:
    check_alignment('data/train_target.parquet', 'data/train_main_features.parquet', 'Train Target <-> Main')
if main_train and extra_train:
    check_alignment('data/train_main_features.parquet', 'data/train_extra_features.parquet', 'Train Main <-> Extra')
if main_test and extra_test:
    check_alignment('data/test_main_features.parquet', 'data/test_extra_features.parquet', 'Test Main <-> Extra')
