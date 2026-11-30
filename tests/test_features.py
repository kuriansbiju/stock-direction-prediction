import numpy as np
import pandas as pd

from stock_predictor.config import FEATURES, TARGET
from stock_predictor.features import (
    add_features,
    add_target,
    build_dataset,
    train_test_split_by_date,
)


def test_moving_averages_match_manual_calculation(prices):
    df = add_features(prices)
    assert np.isclose(df["MA7"].iloc[10], prices["Close"].iloc[4:11].mean())
    assert np.isclose(df["MA21"].iloc[30], prices["Close"].iloc[10:31].mean())


def test_features_do_not_use_future_data(prices):
    """Changing a future price must not change today's features."""
    full = add_features(prices)
    altered = prices.copy()
    altered.iloc[100:, altered.columns.get_loc("Close")] *= 2
    altered_features = add_features(altered)
    pd.testing.assert_frame_equal(full[FEATURES].iloc[:100], altered_features[FEATURES].iloc[:100])


def test_target_is_next_day_direction(prices):
    df = add_target(prices)
    up = prices["Close"].shift(-1) > prices["Close"]
    assert (df[TARGET].iloc[:-1] == up.iloc[:-1].astype(float)).all()


def test_last_row_has_no_target(prices):
    assert np.isnan(add_target(prices)[TARGET].iloc[-1])
    assert build_dataset(prices).index[-1] < prices.index[-1]


def test_build_dataset_has_no_missing_values(prices):
    df = build_dataset(prices)
    assert not df[FEATURES + [TARGET]].isna().any().any()
    assert set(df[TARGET].unique()) <= {0, 1}


def test_split_is_chronological(prices):
    train, test = train_test_split_by_date(build_dataset(prices), "2023-01-01")
    assert train.index.max() < pd.Timestamp("2023-01-01") <= test.index.min()
