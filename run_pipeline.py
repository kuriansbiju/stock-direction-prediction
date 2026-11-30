"""Run the full experiment: download data, engineer features, train, evaluate.

Usage:
    python run_pipeline.py
    python run_pipeline.py --ticker MSFT --start 2018-01-01 --end 2024-01-01 --split-date 2023-01-01
    python run_pipeline.py --prices my_prices.csv   # offline, from a local OHLCV CSV
"""

import argparse
from pathlib import Path

import pandas as pd

from stock_predictor import config
from stock_predictor.data import download_prices
from stock_predictor.evaluate import compare_models
from stock_predictor.features import build_dataset, train_test_split_by_date
from stock_predictor.models import build_models


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ticker", default=config.TICKER)
    p.add_argument("--start", default=config.START_DATE)
    p.add_argument("--end", default=config.END_DATE)
    p.add_argument("--split-date", default=config.SPLIT_DATE)
    p.add_argument("--prices", type=Path, help="Local CSV with Date, Open, High, Low, Close, Volume columns")
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    return p.parse_args()


def main():
    args = parse_args()

    if args.prices:
        prices = pd.read_csv(args.prices, index_col="Date", parse_dates=True)
    else:
        prices = download_prices(args.ticker, args.start, args.end)

    df = build_dataset(prices)
    train, test = train_test_split_by_date(df, args.split_date)
    print(f"Train: {len(train)} days ({train.index.min():%Y-%m-%d} to {train.index.max():%Y-%m-%d})")
    print(f"Test:  {len(test)} days ({test.index.min():%Y-%m-%d} to {test.index.max():%Y-%m-%d})\n")

    X_train, y_train = train[config.FEATURES], train[config.TARGET]
    X_test = test[config.FEATURES]

    predictions = {}
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        predictions[name] = model.predict(X_test)

    results = compare_models(test, predictions)
    print(results.round(3).to_string())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.round(4).to_csv(args.output_dir / "model_comparison.csv")

    # Same layout as the CSV that feeds the Tableau dashboard.
    export = pd.DataFrame(
        {
            "Close": test["Close"],
            "Actual": test[config.TARGET],
            **{f"{name}_Predictions": preds for name, preds in predictions.items()},
            "Volatility": test["Volatility"],
        },
        index=test.index,
    )
    export.to_csv(args.output_dir / "stock_predictions.csv")
    print(f"\nResults written to {args.output_dir}/")


if __name__ == "__main__":
    main()
