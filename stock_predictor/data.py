"""Price data loading."""

import pandas as pd


def download_prices(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download daily OHLCV data from Yahoo Finance.

    Returns a DataFrame indexed by date with flat columns
    (Open, High, Low, Close, Volume).
    """
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker} between {start} and {end}")

    # yfinance returns (field, ticker) MultiIndex columns for single tickers too.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"
    return df[["Open", "High", "Low", "Close", "Volume"]]
