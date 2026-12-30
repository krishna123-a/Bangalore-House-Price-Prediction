from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "processed" / "final_house_data.csv"
MODEL_PATH = BASE_DIR / "models" / "best_house_price_model.joblib"
FEATURE_COLUMNS = ["location", "bath", "bhk", "total_sqft_num"]
NUMERIC_FEATURES = ["bath", "bhk", "total_sqft_num"]
TARGET_COLUMN = "price"


def train_and_save_model():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training data not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = sorted(set(required_columns) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Training data is missing columns: {missing_columns}")

    data = data[required_columns].dropna()
    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            (
                "location",
                OneHotEncoder(handle_unknown="ignore"),
                ["location"],
            ),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(random_state=42, n_jobs=1)),
        ]
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions={
            "regressor__n_estimators": [150, 250, 350],
            "regressor__max_depth": [None, 15, 20, 25],
            "regressor__min_samples_split": [2, 5, 10],
            "regressor__min_samples_leaf": [1, 2, 3, 4],
            "regressor__max_features": [0.7, 1.0],
        },
        n_iter=12,
        scoring="neg_mean_absolute_error",
        cv=3,
        n_jobs=-1,
        random_state=42,
        refit=True,
    )
    search.fit(x_train, y_train)

    evaluated_model = search.best_estimator_
    predictions = evaluated_model.predict(x_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    # Evaluate on the held-out split first, then use all cleaned data for serving.
    evaluated_model.fit(features, target)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(evaluated_model, MODEL_PATH, compress=3)

    print("Model: Random Forest Regressor")
    print(f"Training rows: {len(features)}")
    print(f"Best CV MAE: {-search.best_score_:.2f} lakhs")
    print(f"Holdout MAE: {mae:.2f} lakhs")
    print(f"Holdout RMSE: {rmse:.2f} lakhs")
    print(f"Holdout R2: {r2:.4f}")
    print(f"Best parameters: {search.best_params_}")
    print(f"Saved model: {MODEL_PATH}")

    return evaluated_model, {"mae": mae, "rmse": rmse, "r2": r2}


if __name__ == "__main__":
    train_and_save_model()
