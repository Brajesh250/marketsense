"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def synthetic_prices() -> pd.DataFrame:
    """A deterministic 600-session OHLCV frame."""
    rng = np.random.default_rng(20240202)
    sessions = 600
    dates = pd.bdate_range("2018-01-02", periods=sessions, name="date")

    returns = rng.normal(0.0004, 0.014, sessions)
    close = 80.0 * np.exp(np.cumsum(returns))
    open_ = close * (1.0 + rng.normal(0, 0.003, sessions))
    spread = np.abs(rng.normal(0.008, 0.004, sessions))
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * (1 + spread),
            "low": np.minimum(open_, close) * (1 - spread),
            "close": close,
            "adj_close": close,
            "volume": rng.integers(1_000_000, 30_000_000, sessions).astype(float),
        },
        index=dates,
    )


@pytest.fixture(scope="session")
def synthetic_messages() -> pd.DataFrame:
    """A small set of messages with UTC timestamps spanning the close."""
    timestamps = pd.to_datetime(
        [
            "2020-03-02 14:30:00+00:00",  # 09:30 ET Monday, before the close
            "2020-03-02 20:00:00+00:00",  # 15:00 ET Monday, before the close
            "2020-03-02 22:15:00+00:00",  # 17:15 ET Monday, after the close
            "2020-03-06 23:45:00+00:00",  # 18:45 ET Friday, after the close
            "2020-03-07 12:00:00+00:00",  # Saturday, no session
        ],
        utc=True,
    )
    return pd.DataFrame(
        {
            "created_at": timestamps,
            "text": [
                "Company beats earnings expectations and raises guidance",
                "Analysts remain neutral on the outlook for the quarter",
                "Shares fall after the company warns of weak demand",
                "Regulator opens an investigation into accounting practices",
                "Board announces a new share buyback programme",
            ],
            "ticker": ["TEST"] * 5,
        }
    )


@pytest.fixture(scope="session")
def trading_sessions() -> pd.DatetimeIndex:
    """Two weeks of weekday sessions around the message fixture."""
    return pd.DatetimeIndex(pd.bdate_range("2020-03-02", "2020-03-13"))


@pytest.fixture(scope="session")
def snapshot_available() -> bool:
    """Whether the bundled snapshot files are present in this checkout."""
    from config.settings import NEWS_DAILY_FILE, PRICES_FILE

    return NEWS_DAILY_FILE.exists() and PRICES_FILE.exists()


@pytest.fixture(scope="session")
def sentiment_model_available() -> bool:
    """Whether the trained PhraseBank classifier is present."""
    from config.settings import SENTIMENT_MODEL_FILE

    return SENTIMENT_MODEL_FILE.exists()
