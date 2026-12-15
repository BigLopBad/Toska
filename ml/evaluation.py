
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


def evaluate_regression(y_true, predictions):
    """Calculate regression evaluation metrics."""

    mse = mean_squared_error(y_true, predictions)

    return {
        "mae": mean_absolute_error(y_true, predictions),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "r2": r2_score(y_true, predictions),
    }


def evaluate_classification(y_true, predictions):
    """Calculate classification metrics and detailed report."""

    labels = sorted(
        set(y_true.unique()) | set(predictions)
    )

    return {
        "accuracy": accuracy_score(y_true, predictions),

        "precision": precision_score(
            y_true,
            predictions,
            average="weighted",
            zero_division=0,
        ),

        "recall": recall_score(
            y_true,
            predictions,
            average="weighted",
            zero_division=0,
        ),

        "f1": f1_score(
            y_true,
            predictions,
            average="weighted",
            zero_division=0,
        ),

        "macro_f1": f1_score(
            y_true,
            predictions,
            labels=labels,
            average="macro",
            zero_division=0,
        ),

        "labels": labels,

        "report": classification_report(
            y_true,
            predictions,
            labels=labels,
            zero_division=0,
            output_dict=True,
        ),
    }


def print_regression_comparison(results):
    print("\n=== Regression Model Comparison ===")

    for name, result in results.items():
        print(f"\n{name}")

        for metric in ("mae", "rmse", "r2"):
            print(f"{metric.upper()}: {result[metric]:.4f}")


def print_classification_comparison(results):
    print("\n=== Classification Model Comparison ===")

    for name, result in results.items():
        print(f"\n{name}")

        print(f"Accuracy:  {result['accuracy']:.4f}")
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall:    {result['recall']:.4f}")
        print(f"Weighted F1: {result['f1']:.4f}")
        print(f"Macro F1:    {result['macro_f1']:.4f}")


def get_confusion_matrix(y_true, predictions, labels=None):
    if labels is None:
        labels = sorted(
            set(y_true.unique()) | set(predictions)
        )

    return confusion_matrix(
        y_true,
        predictions,
        labels=labels,
    )
