
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from ml.evaluation import evaluate_regression


FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "cloud_cover",
    "wind_speed_10m",
    "precipitation",
    "hour",
    "day",
    "month",
    "day_of_week",
]

TARGET = "temperature_next_hour"


def train_regression(df):
    """Train and evaluate next-hour temperature prediction models."""

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing regression columns: {missing_columns}"
        )

    # The persistence baseline requires current temperature.
    data = df.dropna(
        subset=[TARGET, "temperature_2m"]
    ).copy()

    if len(data) < 10:
        raise ValueError(
            "Not enough valid observations for regression."
        )

    X = data[FEATURES]
    y = data[TARGET]

    # Chronological split: never shuffle time-series data.
    split_index = int(len(data) * 0.8)

    if split_index == 0 or split_index == len(data):
        raise ValueError("Invalid train/test split.")

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    models = {
        "linear": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", LinearRegression()),
        ]),

        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]),
    }

    results = {}

    # Persistence baseline:
    # Predict that the next hour has the current temperature.
    baseline_predictions = X_test["temperature_2m"].to_numpy()

    results["baseline"] = {
        "model": None,
        "predictions": baseline_predictions,
        **evaluate_regression(
            y_test,
            baseline_predictions,
        ),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        results[name] = {
            "model": model,
            "predictions": predictions,
            **evaluate_regression(
                y_test,
                predictions,
            ),
        }

    print("\n=== Regression Results ===")

    for name, result in results.items():
        print(f"\n{name}")

        print(f"MAE:  {result['mae']:.4f}")
        print(f"RMSE: {result['rmse']:.4f}")
        print(f"R²:   {result['r2']:.4f}")

    return {
        **results,
        "X_test": X_test,
        "y_test": y_test,
    }
