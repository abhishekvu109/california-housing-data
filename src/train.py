import joblib
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from src.config import TARGET_VARIABLE, MODEL_PATH
from src.data_loader import DataLoader
from src.pipeline import BuildPipeline


def main():
    housing = DataLoader().load_csv("housing.csv")
    train,test = train_test_split(housing, random_state=42, test_size=0.2, shuffle=True)
    X_train, y_train = train.drop(columns=TARGET_VARIABLE), train[TARGET_VARIABLE]
    X_test, y_test = test.drop(columns=TARGET_VARIABLE), test[TARGET_VARIABLE]
    model = BuildPipeline().build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"Test RMSE: {root_mean_squared_error(y_test, predictions):,.0f}")
    print(f"Test MAE: {mean_absolute_error(y_test, predictions):,.0f}")
    print(f"Test R2: {r2_score(y_test, predictions):.3f}")
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
