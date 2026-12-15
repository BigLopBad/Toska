
from pathlib import Path

from data.analysis.cleaner import load_data, inspect_data
from features.engineering import create_features

from ml.regression import train_regression
from ml.classification import train_classification

from visualization.plots import (
    temperature_over_time,
    temperature_distribution,
    temperature_vs_humidity,
    correlation_heatmap,
    actual_vs_predicted,
    regression_comparison,
    classification_comparison,
    classification_confusion_matrix,
    feature_importance,
)


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "tehran_weather_2025.csv"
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
    "day_of_week",
]


def main():
    print("\n========== TOSKA ==========")
    print("Weather Data Analysis and Machine Learning")
    print("===========================\n")

    # 1. Load and validate data
    print("[1/6] Loading dataset...")

    df = load_data(DATA_PATH)

    inspect_data(df)

    # 2. Feature engineering
    print("\n[2/6] Creating features...")

    df = create_features(df)

    print(f"Usable observations: {len(df)}")

    if len(df) < 20:
        raise ValueError(
            "Not enough valid observations to train the models."
        )

    # 3. Exploratory data visualization
    print("\n[3/6] Creating data visualizations...")

    temperature_over_time(df)
    temperature_distribution(df)
    temperature_vs_humidity(df)
    correlation_heatmap(df)

    # 4. Regression
    print("\n[4/6] Training regression models...")

    regression_results = train_regression(df)

    regression_comparison(regression_results)

    y_regression_test = regression_results["y_test"]

    for name in ["baseline", "linear", "random_forest"]:
        if name not in regression_results:
            continue

        result = regression_results[name]

        actual_vs_predicted(
            y_regression_test,
            result["predictions"],
            name
        )

    feature_importance(
        regression_results["random_forest"]["model"],
        FEATURES
    )

    # 5. Classification
    print("\n[5/6] Training classification models...")

    classification_results, y_classification_test = (
        train_classification(df)
    )

    classification_comparison(classification_results)

    for name, result in classification_results.items():
        classification_confusion_matrix(
            y_classification_test,
            result["predictions"],
            name,
            labels=result["labels"]
        )

    # 6. Completion
    print("\n[6/6] Project execution completed.")

    print(f"Plots saved in: {BASE_DIR / 'data' / 'plots'}")

    print("\n========== TOSKA FINISHED ==========\n")


if __name__ == "__main__":
    main()
