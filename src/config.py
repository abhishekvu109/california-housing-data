from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

TARGET_VARIABLE = "median_house_value"

COUNT_COLS = ["total_rooms", "total_bedrooms", "population", "households"]
OTHER_COLS = ["longitude", "latitude", "housing_median_age", "median_income"]
CAT_COLS = ["ocean_proximity"]
DATA_DIR = PROJECT_DIR / "data"
MODEL_PATH = PROJECT_DIR / "models" / "housing_model.joblib"
