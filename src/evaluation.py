import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(y_true, y_pred):

    results = {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "f1_score": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        )
    }

    return results


def display_results(y_true, y_pred, class_names):

    results = evaluate_model(y_true, y_pred)

    print("\nMODEL EVALUATION")
    print("------------------------")

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    return results