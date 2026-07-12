"""Small, consistent metric summaries used across notebooks."""

from collections.abc import Sequence

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    roc_auc_score,
)


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> pd.Series:
    """Return common regression metrics in a labelled series."""
    return pd.Series(
        {
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": root_mean_squared_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred),
        },
        name="test_metrics",
    )


def classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Sequence[float] | None = None,
) -> pd.Series:
    """Return binary classification metrics, including ROC AUC when supplied."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }
    if y_score is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
    return pd.Series(metrics, name="test_metrics")
