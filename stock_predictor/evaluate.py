"""Evaluation metrics, including naive baselines."""

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def classification_metrics(y_true, y_pred) -> dict:
    """Accuracy plus precision, recall and F1 for the "up" class."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_up": precision_score(y_true, y_pred, zero_division=0),
        "recall_up": recall_score(y_true, y_pred, zero_division=0),
        "f1_up": f1_score(y_true, y_pred, zero_division=0),
    }


def strategy_return(close: pd.Series, signal: pd.Series) -> float:
    """Total return from holding the stock on days the signal is 1.

    A signal on day t earns the close-to-close return from t to t+1.
    Ignores transaction costs.
    """
    next_day_return = close.pct_change().shift(-1).fillna(0)
    return float((1 + next_day_return * signal).prod() - 1)


def compare_models(test: pd.DataFrame, predictions: dict, target: str = "Target") -> pd.DataFrame:
    """Build a comparison table of every model against two naive baselines.

    * ``Always up``: predicts 1 every day (equivalent to buy-and-hold).
    * ``Previous day``: predicts that today's direction repeats tomorrow.
    """
    y_true = test[target]
    close = test["Close"]

    baselines = {
        "Always up": pd.Series(1, index=test.index),
        "Previous day": (close.diff() > 0).astype(int),
    }

    rows = []
    for name, preds in {**predictions, **baselines}.items():
        preds = pd.Series(preds, index=test.index)
        row = {"model": name, **classification_metrics(y_true, preds)}
        row["strategy_return"] = strategy_return(close, preds)
        rows.append(row)

    return pd.DataFrame(rows).set_index("model")
