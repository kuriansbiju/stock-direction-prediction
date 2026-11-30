import pandas as pd

from stock_predictor.config import FEATURES, TARGET
from stock_predictor.evaluate import compare_models, strategy_return
from stock_predictor.features import build_dataset, train_test_split_by_date
from stock_predictor.models import build_models


def test_models_train_and_compare(prices):
    train, test = train_test_split_by_date(build_dataset(prices), "2023-01-01")
    predictions = {}
    for name, model in build_models().items():
        model.fit(train[FEATURES], train[TARGET])
        predictions[name] = model.predict(test[FEATURES])

    results = compare_models(test, predictions)
    assert list(results.index) == ["RF", "LR", "XGB", "Always up", "Previous day"]
    assert results["accuracy"].between(0, 1).all()


def test_always_up_strategy_equals_buy_and_hold():
    close = pd.Series([100.0, 110.0, 99.0, 120.0])
    signal = pd.Series([1, 1, 1, 1])
    assert abs(strategy_return(close, signal) - 0.2) < 1e-9


def test_strategy_return_is_zero_when_always_out():
    close = pd.Series([100.0, 110.0, 99.0, 120.0])
    assert strategy_return(close, pd.Series([0, 0, 0, 0])) == 0
