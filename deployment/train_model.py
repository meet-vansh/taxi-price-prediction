from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "notebook" / "taxi_trip_pricing.csv"
ARTIFACT_DIR = ROOT / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)

TARGET = "Trip_Price"
NUMERIC_FEATURES = [
    "Trip_Distance_km",
    "Passenger_Count",
    "Base_Fare",
    "Per_Km_Rate",
    "Per_Minute_Rate",
    "Trip_Duration_Minutes",
]
NOMINAL_FEATURES = ["Time_of_Day", "Day_of_Week", "Weather"]
ORDINAL_FEATURES = ["Traffic_Conditions"]

def build_pipeline():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    nominal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])

    ordinal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(
            categories=[["Low", "Medium", "High"]],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("nominal", nominal_pipeline, NOMINAL_FEATURES),
        ("ordinal", ordinal_pipeline, ORDINAL_FEATURES),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])

def main():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=[TARGET]).copy()

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    # Adjusted R² uses the transformed feature count for the fitted polynomial model.
    p = model.named_steps["polynomial"].n_output_features_
    n_train, n_test = len(X_train), len(X_test)

    def adjusted_r2(score, n, p):
        if n - p - 1 <= 0:
            return None
        return float(1 - (1 - score) * (n - 1) / (n - p - 1))

    metrics = {
        "train": {
            "r2": float(r2_score(y_train, train_pred)),
            "adjusted_r2": adjusted_r2(r2_score(y_train, train_pred), n_train, p),
            "mae": float(mean_absolute_error(y_train, train_pred)),
            "mse": float(mean_squared_error(y_train, train_pred)),
        },
        "test": {
            "r2": float(r2_score(y_test, test_pred)),
            "adjusted_r2": adjusted_r2(r2_score(y_test, test_pred), n_test, p),
            "mae": float(mean_absolute_error(y_test, test_pred)),
            "mse": float(mean_squared_error(y_test, test_pred)),
        },
        "model": {
            "type": "Polynomial Regression",
            "degree": 2,
            "regressor": "LinearRegression",
            "polynomial_features": int(p),
            "training_rows": int(n_train),
            "testing_rows": int(n_test),
            "random_state": 42,
        },
    }

    joblib.dump(model, ARTIFACT_DIR / "taxi_price_pipeline.joblib")
    with open(ARTIFACT_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print("Model training complete.")
    print(json.dumps(metrics, indent=4))
    print(f"Saved model: {ARTIFACT_DIR / 'taxi_price_pipeline.joblib'}")

if __name__ == "__main__":
    main()
