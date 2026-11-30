import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def prices():
    """Synthetic random-walk OHLCV data covering 2021-2023."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2021-01-01", "2023-12-29")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, len(dates))))
    return pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.003, len(dates))),
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(50_000_000, 150_000_000, len(dates)),
        },
        index=pd.Index(dates, name="Date"),
    )
