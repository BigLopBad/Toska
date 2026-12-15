import os

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix


OUTPUT_DIR = "data/plots"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def temperature_over_time(df):

    plt.figure(figsize=(12, 5))

    plt.plot(
        df["time"],
        df["temperature_2m"]
    )

    plt.xlabel("Time")
    plt.ylabel("Temperature (°C)")
    plt.title("Temperature Over Time")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/temperature_over_time.png"
    )

    plt.close()


def temperature_distribution(df):

    plt.figure(figsize=(8, 5))

    sns.histplot(
        df["temperature_2m"],
        bins=30,
        kde=True
    )

    plt.xlabel("Temperature (°C)")
    plt.title("Temperature Distribution")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/temperature_distribution.png"
    )

    plt.close()


def temperature_vs_humidity(df):

    plt.figure(figsize=(8, 5))

    sns.scatterplot(
        data=df,
        x="relative_humidity_2m",
        y="temperature_2m"
    )

    plt.xlabel("Humidity (%)")
    plt.ylabel("Temperature (°C)")
    plt.title("Temperature vs Humidity")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/temperature_vs_humidity.png"
    )

    plt.close()


def correlation_heatmap(df):

    columns = [
        "temperature_2m",
        "relative_humidity_2m",
        "pressure_msl",
        "cloud_cover",
        "wind_speed_10m",
        "precipitation"
    ]

    correlation = df[columns].corr()

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f"
    )

    plt.title("Weather Feature Correlation")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/correlation_heatmap.png"
    )

    plt.close()

def actual_vs_predicted(y_test, predictions, model_name):

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.6
    )

    min_value = min(y_test.min(), predictions.min())
    max_value = max(y_test.max(), predictions.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    plt.xlabel("Actual Temperature")
    plt.ylabel("Predicted Temperature")
    plt.title(f"Actual vs Predicted - {model_name}")

    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")

    plt.savefig(
        f"{OUTPUT_DIR}/actual_vs_predicted_{filename}.png"
    )

    plt.close()


def regression_comparison(results):

    model_names = [
        "linear",
        "random_forest"
    ]

    names = [
        "Linear Regression",
        "Random Forest"
    ]

    mae = [
        results[name]["mae"]
        for name in model_names
    ]

    rmse = [
        results[name]["rmse"]
        for name in model_names
    ]

    plt.figure(figsize=(8, 5))

    x = range(len(names))

    width = 0.35

    plt.bar(
        [i - width / 2 for i in x],
        mae,
        width=width,
        label="MAE"
    )

    plt.bar(
        [i + width / 2 for i in x],
        rmse,
        width=width,
        label="RMSE"
    )

    plt.xticks(
        list(x),
        names
    )

    plt.ylabel("Error")
    plt.title("Regression Model Comparison")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/regression_comparison.png"
    )

    plt.close()


def classification_comparison(results):

    names = list(results.keys())

    accuracy = [
        results[name]["accuracy"]
        for name in names
    ]

    f1 = [
        results[name]["f1"]
        for name in names
    ]

    plt.figure(figsize=(8, 5))

    x = range(len(names))

    width = 0.35

    plt.bar(
        [i - width / 2 for i in x],
        accuracy,
        width=width,
        label="Accuracy"
    )

    plt.bar(
        [i + width / 2 for i in x],
        f1,
        width=width,
        label="F1 Score"
    )

    plt.xticks(
        list(x),
        names
    )

    plt.ylabel("Score")
    plt.ylim(0, 1)

    plt.title("Classification Model Comparison")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/classification_comparison.png"
    )

    plt.close()


def classification_confusion_matrix(
    y_test,
    predictions,
    model_name
):

    matrix = confusion_matrix(
        y_test,
        predictions
    )

    labels = sorted(y_test.unique())

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.title(
        f"Confusion Matrix - {model_name}"
    )

    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")

    plt.savefig(
        f"{OUTPUT_DIR}/confusion_matrix_{filename}.png"
    )

    plt.close()

def feature_importance(model, features):

    importance = model.feature_importances_

    data = list(
        zip(features, importance)
    )

    data.sort(
        key=lambda x: x[1],
        reverse=True
    )

    names = [item[0] for item in data]
    values = [item[1] for item in data]

    plt.figure(figsize=(9, 6))

    plt.barh(
        names[::-1],
        values[::-1]
    )

    plt.xlabel("Importance")
    plt.title("Random Forest Feature Importance")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/feature_importance.png"
    )

    plt.close()