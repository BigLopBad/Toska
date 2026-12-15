
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.metrics import confusion_matrix


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _save_plot(filename):
    """Save the current plot and close the figure."""
    path = OUTPUT_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def temperature_over_time(df):
    plt.figure(figsize=(12, 5))
    plt.plot(df["time"], df["temperature_2m"], linewidth=0.8)

    plt.xlabel("Time")
    plt.ylabel("Temperature (°C)")
    plt.title("Temperature Over Time")
    plt.grid(alpha=0.25)

    return _save_plot("temperature_over_time.png")


def temperature_distribution(df):
    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df,
        x="temperature_2m",
        bins=30,
        kde=True
    )

    plt.xlabel("Temperature (°C)")
    plt.ylabel("Frequency")
    plt.title("Temperature Distribution")

    return _save_plot("temperature_distribution.png")


def temperature_vs_humidity(df):
    plt.figure(figsize=(8, 5))

    sns.scatterplot(
        data=df,
        x="relative_humidity_2m",
        y="temperature_2m",
        alpha=0.5,
        s=18
    )

    plt.xlabel("Relative Humidity (%)")
    plt.ylabel("Temperature (°C)")
    plt.title("Temperature vs Humidity")

    return _save_plot("temperature_vs_humidity.png")


def correlation_heatmap(df):
    columns = [
        "temperature_2m",
        "relative_humidity_2m",
        "pressure_msl",
        "cloud_cover",
        "wind_speed_10m",
        "precipitation"
    ]

    available = [column for column in columns if column in df.columns]

    if len(available) < 2:
        return None

    correlation = df[available].corr(numeric_only=True)

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True
    )

    plt.title("Weather Feature Correlation")

    return _save_plot("correlation_heatmap.png")


def actual_vs_predicted(y_test, predictions, model_name):
    actual = pd.Series(y_test).reset_index(drop=True)
    predicted = pd.Series(predictions).reset_index(drop=True)

    if len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted values must have equal lengths."
        )

    plt.figure(figsize=(8, 6))

    plt.scatter(
        actual,
        predicted,
        alpha=0.6,
        s=25
    )

    min_value = min(actual.min(), predicted.min())
    max_value = max(actual.max(), predicted.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        label="Perfect prediction"
    )

    plt.xlabel("Actual Temperature (°C)")
    plt.ylabel("Predicted Temperature (°C)")
    plt.title(f"Actual vs Predicted - {model_name}")
    plt.legend()

    filename = model_name.lower().replace(" ", "_")

    return _save_plot(f"actual_vs_predicted_{filename}.png")


def regression_comparison(results):
    model_names = [
        name for name in ("baseline", "linear", "random_forest")
        if name in results
    ]

    if not model_names:
        return None

    metrics = ["mae", "rmse"]

    values = {
        metric: [results[name][metric] for name in model_names]
        for metric in metrics
    }

    positions = range(len(model_names))
    width = 0.35

    plt.figure(figsize=(9, 5))

    plt.bar(
        [i - width / 2 for i in positions],
        values["mae"],
        width=width,
        label="MAE"
    )

    plt.bar(
        [i + width / 2 for i in positions],
        values["rmse"],
        width=width,
        label="RMSE"
    )

    plt.xticks(
        list(positions),
        [name.replace("_", " ").title() for name in model_names]
    )

    plt.ylabel("Error (°C)")
    plt.title("Regression Model Comparison")
    plt.legend()

    return _save_plot("regression_comparison.png")


def classification_comparison(results):
    names = list(results.keys())

    if not names:
        return None

    accuracy = [results[name]["accuracy"] for name in names]
    macro_f1 = [results[name]["macro_f1"] for name in names]

    positions = range(len(names))
    width = 0.35

    plt.figure(figsize=(9, 5))

    plt.bar(
        [i - width / 2 for i in positions],
        accuracy,
        width=width,
        label="Accuracy"
    )

    plt.bar(
        [i + width / 2 for i in positions],
        macro_f1,
        width=width,
        label="Macro F1"
    )

    plt.xticks(list(positions), names)
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.title("Classification Model Comparison")
    plt.legend()

    return _save_plot("classification_comparison.png")


def classification_confusion_matrix(
    y_test,
    predictions,
    model_name,
    labels=None
):
    if labels is None:
        labels = sorted(
            set(pd.Series(y_test).unique()) | set(predictions)
        )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {model_name}")

    filename = model_name.lower().replace(" ", "_")

    return _save_plot(f"confusion_matrix_{filename}.png")


def feature_importance(model, features):
    # Support both a direct RandomForest model and a Pipeline.
    if hasattr(model, "named_steps"):
        estimator = model.named_steps.get("model")
    else:
        estimator = model

    if estimator is None or not hasattr(estimator, "feature_importances_"):
        raise ValueError(
            "The supplied model does not provide feature_importances_."
        )

    importance = estimator.feature_importances_

    if len(features) != len(importance):
        raise ValueError(
            "Feature names and importance values have different lengths."
        )

    data = sorted(
        zip(features, importance),
        key=lambda item: item[1]
    )

    names = [item[0] for item in data]
    values = [item[1] for item in data]

    plt.figure(figsize=(9, 6))

    plt.barh(names, values)

    plt.xlabel("Importance")
    plt.title("Random Forest Feature Importance")

    return _save_plot("feature_importance.png")
