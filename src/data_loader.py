from pathlib import Path

import pandas as pd
from pandas import DataFrame

from src.config import DATA_DIR


class DataLoader:
    def __init__(self, data_dir=DATA_DIR):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"

    def load_csv(self, filename, **kwargs) -> pd.DataFrame:
        file_path = self.raw_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )
        return pd.read_csv(file_path, **kwargs)

    def save_processed_csv(self, df: DataFrame, filename):
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        file_path = self.processed_dir / filename
        df.to_csv(file_path, index=False)
        print(f"Saved processed csv to {file_path}")
        return file_path
