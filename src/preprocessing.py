import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
import numpy as np

from src.config import COUNT_COLS, OTHER_COLS, CAT_COLS
from src.feature_engineering import FeatureEngineering


class PreProcessing:
    def __init__(self):
        pass

    def build_count_pipeline(self):
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("add_ratios", FunctionTransformer(FeatureEngineering().add_ratios)),
            ("log", FunctionTransformer(np.log1p)),
            ("scaler", StandardScaler()),
        ])

    def build_other_pipeline(self):
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

    def build_cat_pipeline(self):
        return Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])

    def do_preprocessing(self):
        return ColumnTransformer(
            transformers=[
                ("count", self.build_count_pipeline(), COUNT_COLS),
                ("other", self.build_other_pipeline(), OTHER_COLS),
                ("category", self.build_cat_pipeline(), CAT_COLS),
            ],
            remainder="passthrough",
        ).set_output(transform="pandas")
