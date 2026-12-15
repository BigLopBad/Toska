import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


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
    "day_of_week"
]

TARGET = "temperature_next_hour"


def evaluate_model(model, X_train, X_test, y_train, y_test):

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    return {
        "model": model,
        "predictions": predictions,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2
    }


def train_regression(df):

    X = df[FEATURES]
    y = df[TARGET]

    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    # Model 1
    linear_model = LinearRegression()

    linear_result = evaluate_model(
        linear_model,
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Model 2
    random_forest = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    forest_result = evaluate_model(
        random_forest,
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\n--- Regression Comparison ---")

    print("\nLinear Regression")
    print(f"MAE:  {linear_result['mae']:.2f}")
    print(f"RMSE: {linear_result['rmse']:.2f}")
    print(f"R²:   {linear_result['r2']:.2f}")

    print("\nRandom Forest")
    print(f"MAE:  {forest_result['mae']:.2f}")
    print(f"RMSE: {forest_result['rmse']:.2f}")
    print(f"R²:   {forest_result['r2']:.2f}")

    return {
        "linear": linear_result,
        "random_forest": forest_result,
        "X_test": X_test,
        "y_test": y_test
    }