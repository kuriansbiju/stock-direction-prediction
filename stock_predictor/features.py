"""Feature engineering and target construction.

Every feature uses only information available at the close of day t,
so the model never sees the future it is asked to predict.
"""

import pandas as pd

from .config import FEATURES, TARGET


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add trend, volatility and momentum indicators."""
    out = df.copy()
    close = out["Close"]

    out["MA7"] = close.rolling(window=7).mean()
    out["MA21"] = close.rolling(window=21).mean()
    out["Volatility"] = close.rolling(window=7).std()
    out["MA_diff"] = out["MA7"] - out["MA21"]
    out["MA_cross"] = (out["MA7"] > out["MA21"]).astype(int)
    out["Momentum"] = close - close.shift(5)
    out["Volume_change"] = out["Volume"].pct_change(5)
    return out


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add the binary target: 1 if the next day's close is higher than today's.

    The final row has no next day, so its target is left as NaN
    and removed by :func:`build_dataset`.
    """
    out = df.copy()
    next_close = out["Close"].shift(-1)
    out[TARGET] = (next_close > out["Close"]).astype(float).where(next_close.notna())
    return out


def build_dataset(prices: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering and drop rows with incomplete data."""
    df = add_target(add_features(prices))
    df = df.dropna(subset=FEATURES + [TARGET])
    df[TARGET] = df[TARGET].astype(int)
    return df


def train_test_split_by_date(df: pd.DataFrame, split_date: str):
    """Split chronologically: rows before ``split_date`` train, the rest test.

    A random split would leak future prices into training.
    """
    split = pd.Timestamp(split_date)
    train = df.loc[df.index < split]
    test = df.loc[df.index >= split]
    if train.empty or test.empty:
        raise ValueError(f"Split date {split_date} leaves an empty train or test set")
    return train, test
