import joblib
import pandas as pd

from src.config import MODEL_PATH


def predict(houses):
    model = joblib.load(MODEL_PATH)
    return model.predict(houses)


if __name__ == "__main__":
    new_houses = pd.DataFrame([{
        "longitude": -122.23,
        "latitude": 37.88,
        "housing_median_age": 41,
        "total_rooms": 880,
        "total_bedrooms": None,  # missing: the pipeline fills it
        "population": 322,
        "households": 126,
        "median_income": 8.3252,
        "ocean_proximity": "NEAR BAY",
    }])
    price = predict(new_houses)[0]
    print(f"Predicted price: ${price:,.0f}")