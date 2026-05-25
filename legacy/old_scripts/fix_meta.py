import polars as pl
import os

def fix_meta():
    path = 'data/train_meta_hybrid.parquet'
    fix_path = 'data/train_meta_hybrid_fixed.parquet'
    
    print(f"Checking {path}...")
    try:
        # Читаем файл целиком
        df = pl.read_parquet(path)
        print(f"File is readable. Shape: {df.shape}")
        
        # Принудительно приводим ID к i32 для экономии и совместимости
        df = df.with_columns(pl.col("customer_id").cast(pl.Int32))
        
        # Пересохраняем с использованием pyarrow (самый надежный способ)
        print("Re-saving file...")
        df.write_parquet(fix_path, use_pyarrow=True, compression="snappy")
        
        # Заменяем оригинал
        os.remove(path)
        os.rename(fix_path, path)
        print("✅ Meta-file fixed and replaced successfully!")
        
    except Exception as e:
        print(f"❌ Critical error: {e}")
        print("The file is likely corrupted beyond repair. Please run generate_hybrid_meta.py again.")

if __name__ == "__main__":
    fix_meta()
