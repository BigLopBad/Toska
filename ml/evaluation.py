from sklearn.metrics import confusion_matrix


def print_regression_comparison(results):

    print("\n=== Regression Comparison ===")

    for name, result in results.items():

        print(f"\n{name}")
        print(f"MAE:  {result['mae']:.3f}")
        print(f"RMSE: {result['rmse']:.3f}")
        print(f"R²:   {result['r2']:.3f}")


def print_classification_comparison(results):

    print("\n=== Classification Comparison ===")

    for name, result in results.items():

        print(f"\n{name}")
        print(f"Accuracy:  {result['accuracy']:.3f}")
        print(f"Precision: {result['precision']:.3f}")
        print(f"Recall:    {result['recall']:.3f}")
        print(f"F1 Score:  {result['f1']:.3f}")


def get_confusion_matrix(y_test, predictions):

    return confusion_matrix(
        y_test,
        predictions
    )