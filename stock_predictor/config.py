"""Default experiment settings."""

TICKER = "AAPL"
START_DATE = "2020-01-01"
END_DATE = "2024-01-01"
# Everything before this date is used for training, everything from it onwards for testing.
SPLIT_DATE = "2023-01-01"
RANDOM_STATE = 42

FEATURES = [
    "MA7",
    "MA21",
    "Volatility",
    "MA_diff",
    "MA_cross",
    "Momentum",
    "Volume_change",
]
TARGET = "Target"
