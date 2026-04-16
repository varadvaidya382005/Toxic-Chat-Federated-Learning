"""
Evaluation metrics for toxic chat detection.
"""

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
import numpy as np


def compute_metrics(y_true: list, y_pred: list) -> dict:
    """
    Compute standard classification metrics.

    Returns:
        dict with accuracy, precision, recall, f1, confusion_matrix
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def print_report(y_true: list, y_pred: list):
    labels = ["clean", "toxic"]
    print(classification_report(y_true, y_pred, target_names=labels, zero_division=0))
