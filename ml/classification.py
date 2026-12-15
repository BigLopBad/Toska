
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.evaluation import evaluate_classification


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

TARGET = "condition_next_hour"


def train_classification(df):
    """Train and evaluate next-hour weather classification models."""

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing classification columns: {missing_columns}"
        )

    data = df.dropna(
        subset=[TARGET]
    ).copy()

    if len(data) < 10:
        raise ValueError(
            "Not enough valid observations for classification."
        )

    X = data[FEATURES]
    y = data[TARGET]

    # Chronological split.
    split_index = int(len(data) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    if y_train.nunique() < 2:
        raise ValueError(
            "Training data contains fewer than two classes."
        )

    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]),

        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]),
    }

    results = {}

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    print("\nTesting class distribution:")
    print(y_test.value_counts())

    for name, model in models.items():
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        results[name] = {
            "model": model,
            "predictions": predictions,
            **evaluate_classification(
                y_test,
                predictions,
            ),
        }

        result = results[name]

        print(f"\n=== {name} ===")
        print(f"Accuracy:  {result['accuracy']:.4f}")
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall:    {result['recall']:.4f}")
        print(f"Weighted F1: {result['f1']:.4f}")
        print(f"Macro F1:    {result['macro_f1']:.4f}")

    return results, y_test
