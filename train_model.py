from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["model_year", "milage"]
CATEGORICAL_FEATURES = ["accident"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "price"


def parse_numeric(series):
    """Convert values such as '51,000 mi.' and '$10,300' to numbers."""
    cleaned = (
        series.astype("string")
        .str.replace(",", "", regex=False)
        .str.replace(r"[^0-9.\\-]", "", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def make_pipeline(regressor, scale_numeric=False):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]), CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )
    return Pipeline([("preprocess", preprocess), ("regressor", regressor)])


def train_and_save(data_path, model_path):
    data_path, model_path = Path(data_path), Path(model_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}. Put used_cars.csv in the data folder."
        )

    df = pd.read_csv(data_path)
    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))

    df = df[required].copy()
    # Dataset values contain formatting: mileage like '51,000 mi.' and price like '$10,300'.
    df["model_year"] = parse_numeric(df["model_year"])
    df["milage"] = parse_numeric(df["milage"])
    df["price"] = parse_numeric(df["price"])

    # Treat blank/missing accident history as missing; the pipeline imputes its most common value.
    accident = df["accident"].astype("object")
    accident = accident.where(pd.notna(accident), np.nan)
    accident = accident.map(lambda value: str(value).strip() if pd.notna(value) else np.nan)
    accident = accident.replace("", np.nan)
    df["accident"] = accident

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["model_year", "milage", "price"])

    if len(df) < 10:
        raise ValueError(
            f"Only {len(df)} usable rows found after cleaning. At least 10 are required."
        )
    if df["price"].nunique() < 2:
        raise ValueError("The price column must contain at least two distinct values.")

    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": make_pipeline(LinearRegression(), scale_numeric=True),
        "Ridge Regression": make_pipeline(Ridge(alpha=1.0), scale_numeric=True),
        "Random Forest": make_pipeline(
            RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1)
        ),
        "Extra Trees": make_pipeline(
            ExtraTreesRegressor(n_estimators=250, random_state=42, n_jobs=-1)
        ),
        "Gradient Boosting": make_pipeline(
            GradientBoostingRegressor(random_state=42)
        )
    }

    scored = []
    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        predictions = estimator.predict(X_test)
        scored.append({
            "name": name,
            "estimator": estimator,
            "mae": float(mean_absolute_error(y_test, predictions)),
            "r2": float(r2_score(y_test, predictions))
        })

    best = min(scored, key=lambda item: item["mae"])
    best["estimator"].fit(X, y)

    bundle = {
        "model": best["estimator"],
        "features": FEATURES,
        "target": TARGET,
        "metrics": {
            "selected_model": best["name"],
            "test_mae": round(best["mae"], 3),
            "test_r2": round(best["r2"], 4),
            "training_rows": int(len(df))
        }
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return bundle
