# Features List

## Main Features (200)
- `cat_feature_1` to `cat_feature_67` (Categorical)
- `num_feature_1` to `num_feature_132` (Numerical)
- `customer_id` (REMOVED: Potential leakage)

## Extra Features (Selected)
- (TBD: Top features from `extra_features.parquet` based on baseline importance)

## Engineered Features
- `null_count`: Total missing values per customer (Activity proxy).
- `num_feature_sum`: Sum of all normalized numerical features.

## Deprecated/Removed Features
- `customer_id`: Excluded to prevent ID-based leakage.
