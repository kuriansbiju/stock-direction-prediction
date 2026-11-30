# Stock Price Direction Prediction

Can technical indicators predict whether a stock will close higher tomorrow? This project tests that with three machine learning models on Apple (AAPL) daily prices from 2020 to 2024. It evaluates them honestly against naive baselines, using a leak-free, time-based train/test split.

**Main finding:** all three models reach about 50% accuracy on 2023 data, and none beats the simple rule "predict up every day" (56%). Trading on the models' signals also underperformed buy-and-hold. This is consistent with the weak-form efficient market hypothesis: past prices alone carry little next-day signal.

**[Interactive Tableau dashboard](https://public.tableau.com/views/AAPLStockPricePredictionusingML/Story?:language=en-GB&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link)**

## Results

Test period: 250 trading days in 2023. Models were trained on 2020-2022.

| Model | Accuracy | Up-class precision | Up-class recall | Up-class F1 | 2023 strategy return |
|---|---|---|---|---|---|
| Random Forest | 48.8% | 0.59 | 0.29 | 0.39 | +9% |
| Logistic Regression | 50.4% | 0.59 | 0.37 | 0.46 | +19% |
| XGBoost | 49.6% | 0.57 | 0.39 | 0.47 | +31% |
| *Baseline: always predict up (buy and hold)* | *56.0%* | *0.56* | *1.00* | *0.72* | *+55%* |

![Model accuracy compared with a coin flip and the always-up baseline](results/figures/accuracy_vs_baseline.png)

![Growth of $1 when trading on each model's signal, compared with buy and hold](results/figures/strategy_growth.png)

*Strategy return assumes you hold the stock on days the model predicts "up" and stay in cash otherwise, with no transaction costs.*

## Approach

1. **Data.** Daily OHLCV prices from Yahoo Finance via `yfinance`.
2. **Features.** Seven indicators, each using only information available at that day's close:

   | Feature | Description |
   |---|---|
   | `MA7`, `MA21` | 7- and 21-day moving averages (short and medium-term trend) |
   | `MA_diff` | `MA7 - MA21`, the gap between the two trends |
   | `MA_cross` | 1 if `MA7 > MA21` (bullish crossover) |
   | `Volatility` | 7-day rolling standard deviation of the close |
   | `Momentum` | Close minus the close 5 days earlier |
   | `Volume_change` | 5-day percentage change in volume |

3. **Target.** 1 if the next day's close is higher than today's, otherwise 0.
4. **Split.** Chronological: train on 2020-2022, test on 2023. A random split would leak future information into training.
5. **Models.** Random Forest, Logistic Regression (with feature scaling) and XGBoost.
6. **Evaluation.** Accuracy, precision, recall and F1, plus a simple trading backtest. Every model is compared against two naive baselines: "always up" and "same direction as today".

## Project structure

```
├── stock_predictor/          # Reusable pipeline package
│   ├── config.py             # Ticker, dates, feature list
│   ├── data.py               # Yahoo Finance download
│   ├── features.py           # Feature engineering, target, time-based split
│   ├── models.py             # Model definitions
│   └── evaluate.py           # Metrics, baselines, strategy backtest
├── notebooks/
│   └── analysis.ipynb        # Exploratory analysis and narrative
├── results/
│   ├── stock_predictions.csv # Test-set predictions (Tableau data source)
│   └── figures/              # Charts used in this README
├── scripts/
│   └── plot_results.py       # Regenerates the figures from the results CSV
├── tests/                    # Unit tests, including a look-ahead leakage check
└── run_pipeline.py           # End-to-end command-line entry point
```

## Getting started

```bash
git clone https://github.com/kuriansbiju/stock-price-predictor.git
cd stock-price-predictor
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run the full experiment (downloads data, trains, evaluates, writes `results/`):

```bash
python run_pipeline.py
```

Try a different stock or time period:

```bash
python run_pipeline.py --ticker MSFT --start 2018-01-01 --end 2024-01-01 --split-date 2023-01-01
```

Regenerate the figures and run the tests:

```bash
python scripts/plot_results.py
pytest
```

## Limitations and next steps

- **Single stock, single test year.** Walk-forward validation across several years and tickers would give a more reliable estimate.
- **Price-only features.** Market-wide data (index returns, VIX), earnings dates or news sentiment may carry signal that price history does not.
- **No transaction costs** in the backtest. Including them would further reduce the strategy returns.
- **No hyperparameter tuning.** Tuning with time-series cross-validation is a natural next step, though it is unlikely to close a six-point gap to the baseline.

## Tools

Python · pandas · NumPy · scikit-learn · XGBoost · yfinance · matplotlib · Jupyter · pytest · Tableau Public
