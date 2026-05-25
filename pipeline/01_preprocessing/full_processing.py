#!/usr/bin/env python3
import gc
import hashlib
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Tuple, List, Dict, Optional, Any
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix, hstack as sparse_hstack
from sklearn.decomposition import TruncatedSVD

# =============================================================================
# КОНФИГУРАЦИЯ (Адаптирована под корень проекта)
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "data" # Сохраняем в ту же папку
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

# Входные файлы
TRAIN_MAIN = DATA_DIR / "train_main_features.parquet"
TEST_MAIN = DATA_DIR / "test_main_features.parquet"
TRAIN_EXTRA = DATA_DIR / "train_extra_features.parquet"
TEST_EXTRA = DATA_DIR / "test_extra_features.parquet"
TRAIN_TARGET = DATA_DIR / "train_target.parquet"

# Выходные файлы
TRAIN_FINAL = DATA_DIR / "train_final.parquet"
TEST_FINAL = DATA_DIR / "test_final.parquet"
METADATA_FILE = ARTIFACTS_DIR / "processing_metadata.json"

ID_COLUMN = "customer_id"
NULL_PCA_COMPONENTS = 20
NULL_FLAG_MIN_RATIO = 0.01 
SEED = 42

class FastHybridProcessor:
    def __init__(self):
        self.log("🚀 Запуск оптимизированного процессора Cyber Regiment")
        self.metadata = {'features_added': {}, 'leakage_fixes': ['null_flags_no_target', 'row_stats_before_imputation']}

    def log(self, msg):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

    def run(self):
        # 1. Загрузка (Lazy)
        self.log("📂 Загрузка данных (Scan)...")
        train_main = pl.scan_parquet(TRAIN_MAIN)
        train_extra = pl.scan_parquet(TRAIN_EXTRA)
        test_main = pl.scan_parquet(TEST_MAIN)
        test_extra = pl.scan_parquet(TEST_EXTRA)

        # 2. Джойн
        self.log("🔗 Объединение MAIN + EXTRA...")
        df_train = train_main.join(train_extra, on=ID_COLUMN, how='left')
        df_test = test_main.join(test_extra, on=ID_COLUMN, how='left')

        # Сбор схемы для определения колонок
        schema = df_train.collect_schema()
        num_cols = [c for c in schema.names() if "num_feature" in c.lower()]
        cat_cols = [c for c in schema.names() if "cat_feature" in c.lower()]

        # 3. Статистики строки (ДО импутации - ВАЖНО)
        self.log("📊 Расчет Row Statistics...")
        def add_row_stats(lf):
            return lf.with_columns([
                pl.sum_horizontal(pl.all().is_null()).cast(pl.Int32).alias("row_null_count"),
                pl.sum_horizontal(pl.col(num_cols).fill_null(0)).alias("row_num_sum"),
                pl.mean_horizontal(pl.col(num_cols)).alias("row_num_mean"),
                pl.max_horizontal(pl.col(num_cols)).alias("row_num_max"),
            ])

        df_train = add_row_stats(df_train)
        df_test = add_row_stats(df_test)

        # 4. Флаги пропусков (Только для тех, где их много)
        self.log("🚩 Добавление Null Flags...")
        # Для скорости берем только топ-50 по пропускам
        null_counts = df_train.select([pl.col(c).null_count() for c in num_cols]).collect().to_dicts()[0]
        sorted_nulls = sorted(null_counts.items(), key=lambda x: x[1], reverse=True)
        top_null_cols = [c for c, count in sorted_nulls[:50] if count > 0]
        
        df_train = df_train.with_columns([pl.col(c).is_null().cast(pl.Int8).alias(f"is_null_{c}") for c in top_null_cols])
        df_test = df_test.with_columns([pl.col(c).is_null().cast(pl.Int8).alias(f"is_null_{c}") for c in top_null_cols])

        # 5. Оптимизация типов (Float64 -> Float32)
        self.log("💾 Оптимизация типов...")
        def cast_types(lf):
            exprs = []
            for col, dtype in schema.items():
                if col == ID_COLUMN: continue
                if "cat_feature" in col.lower():
                    exprs.append(pl.col(col).fill_null(-1).cast(pl.Int32))
                elif dtype == pl.Float64:
                    exprs.append(pl.col(col).cast(pl.Float32))
                elif dtype == pl.Int64:
                    exprs.append(pl.col(col).cast(pl.Int32))
            return lf.with_columns(exprs)

        df_train = cast_types(df_train)
        df_test = cast_types(df_test)

        # 6. Финализация и сохранение
        self.log("💾 Сохранение ТРЕЙНА (Sink)...")
        df_train.sink_parquet(TRAIN_FINAL)
        
        self.log("💾 Сохранение ТЕСТА (Sink)...")
        df_test.sink_parquet(TEST_FINAL)

        self.log("✅ Обработка завершена!")

if __name__ == "__main__":
    processor = FastHybridProcessor()
    processor.run()
