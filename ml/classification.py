from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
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


def train_classification(df):

    X = df[FEATURES]
    y = df["condition_next_hour"]

    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
    }

    results = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        results[name] = {
            "model": model,
            "predictions": predictions,
            "accuracy": accuracy_score(
                y_test,
                predictions
            ),
            "precision": precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            ),
            "recall": recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            ),
            "f1": f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )
        }

        print(f"\n--- {name} ---")
        print(f"Accuracy:  {results[name]['accuracy']:.3f}")
        print(f"Precision: {results[name]['precision']:.3f}")
        print(f"Recall:    {results[name]['recall']:.3f}")
        print(f"F1 Score:  {results[name]['f1']:.3f}")

    return results, y_test