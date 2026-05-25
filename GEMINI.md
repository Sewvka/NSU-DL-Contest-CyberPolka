# NSU DL Contest - CyberPolka

## Project Overview
This project is a machine learning solution for a multi-label classification task as part of a deep learning contest. The goal is to predict the likelihood of customers using 41 different banking products based on a variety of features.

### Main Technologies
- **Python**: Primary programming language.
- **Polars**: Used for high-performance data manipulation and processing of large `.parquet` files.
- **CatBoost**: The primary machine learning framework used for gradient boosting on decision trees, specifically chosen for its excellent handling of categorical features and missing data.
- **PyArrow**: Required for efficient Parquet file I/O.
- **Scikit-learn**: Used for evaluation metrics (e.g., ROC AUC).

### Architecture
The project follows a standard data science workflow:
1. **Data Loading**: Loading large-scale feature and target datasets from Parquet files using Polars.
2. **Feature Engineering**: Handling missing values, identifying and casting categorical features.
3. **Modeling**: Training individual binary classifiers (via CatBoost) for each of the 41 target products (multi-label approach).
4. **Evaluation**: Measuring performance using ROC AUC.
5. **Inference**: Generating predictions for the test set and formatting them for submission.

## Directory Structure
- `data/`: Contains the competition datasets.
    - `train_main_features.parquet`: Primary features for training.
    - `train_extra_features.parquet`: Additional features for training.
    - `test_main_features.parquet`: Primary features for testing.
    - `test_extra_features.parquet`: Additional features for testing.
    - `train_target.parquet`: Multi-label targets for training (41 products).
    - `sample_submit.parquet`: Template for competition submission.
- `baseline_catboost.ipynb`: Main Jupyter notebook containing the data exploration, training pipeline, and baseline model implementation.
- `Task.md`: (Placeholder) Intended for detailed task description.

## Building and Running

### Prerequisites
Ensure you have Python installed. It is recommended to use a virtual environment.

### Installation
Install the required libraries:
```bash
pip install polars catboost pyarrow pandas scikit-learn matplotlib
```

### Execution
1. **Data Preparation**: Ensure all `.parquet` files are located in the `data/` directory.
2. **Run Baseline**: Open and run `baseline_catboost.ipynb` using Jupyter Notebook or JupyterLab.
    - The notebook will load the data, train a CatBoost model for each target, and generate a submission file.

## Development Conventions
- **Data Handling**: Prefer `polars` over `pandas` for performance with large datasets. Use `to_pandas()` only as a fallback for compatibility with specific libraries (like CatBoost Pool if needed).
- **Categorical Features**: Features starting with `cat_feature` are categorical and should be explicitly handled as such in the CatBoost `Pool`.
- **Memory Efficiency**: Given the size of the datasets, be mindful of memory usage when merging features or training models in loops.
- **Target Diversity**: When training in chunks or iterations, always verify that the target column has at least two classes to avoid training failures.
