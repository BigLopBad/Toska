from data.analysis.cleaner import load_data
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
    feature_importance
)


DATA_PATH = "data/raw/tehran_weather_2025.csv"


# -------------------------
# Load & Feature Engineering
# -------------------------

df = load_data(DATA_PATH)

df = create_features(df)


# -------------------------
# Data Visualization
# -------------------------

temperature_over_time(df)

temperature_distribution(df)

temperature_vs_humidity(df)

correlation_heatmap(df)


# -------------------------
# Regression
# -------------------------

regression_results = train_regression(df)

regression_comparison(regression_results)


for name in ["linear", "random_forest"]:

    result = regression_results[name]

    actual_vs_predicted(
        regression_results["y_test"],
        result["predictions"],
        name
    )


# -------------------------
# Feature Importance
# -------------------------

features = [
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

feature_importance(
    regression_results["random_forest"]["model"],
    features
)


# -------------------------
# Classification
# -------------------------

classification_results, y_test = train_classification(df)

classification_comparison(
    classification_results
)


for name, result in classification_results.items():

    classification_confusion_matrix(
        y_test,
        result["predictions"],
        name
    )