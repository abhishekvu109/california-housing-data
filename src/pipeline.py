from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.preprocessing import PreProcessing


class BuildPipeline:
    def build_model(self):
        return Pipeline([
            ("preprocess", PreProcessing().do_preprocessing()),
            ("regressor", RandomForestRegressor(max_features=6, random_state=42, n_jobs=-1)), ]
        )
