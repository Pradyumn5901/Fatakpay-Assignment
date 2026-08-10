"""Evaluation helpers for call- or utterance-level predictions."""

from __future__ import annotations

from typing import Iterable

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def classification_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> dict:
    true, pred = list(y_true), list(y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        true, pred, average="binary", zero_division=0
    )
    return {
        "accuracy": accuracy_score(true, pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support_positive": int(support) if support is not None else None,
        "confusion_matrix": confusion_matrix(true, pred).tolist(),
    }
