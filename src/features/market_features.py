"""Price-derived features and forward-return targets.

The finance here is intentionally simple: trailing returns, a moving-average
ratio, RSI, realised volatility, relative volume and a Bollinger position. The
point of this project is the news layer, so the market block exists to be a
fair, non-trivial control that the sentiment features must improve upon.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import FORWARD_HORIZONS
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def relative_strength_index(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's RSI on a 0-100 scale."""
    delta = close.astype(float).diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0).where(avg_gain != 0.0, 0.0)
    return rsi.where(avg_gain.notna() & avg_loss.notna())


def build_market_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute causal price features for one ticker.

    Every column at session ``t`` uses only closes up to and including ``t``.

    Args:
        frame: Date-indexed OHLCV frame.

    Returns:
        A frame of features on the same index.
    """
    close = frame["close"].astype(float)
    open_ = frame["open"].astype(float) if "open" in frame else close
    high = frame["high"].astype(float) if "high" in frame else close
    low = frame["low"].astype(float) if "low" in frame else close
    volume = frame["volume"].astype(float) if "volume" in frame else pd.Series(np.nan, index=frame.index)

    features = pd.DataFrame(index=frame.index)
    returns = close.pct_change()

    features["previous_day_return"] = returns
    for window in (3, 5, 10):
        features[f"return_{window}d"] = close.pct_change(window)

    features["overnight_return"] = open_ / close.shift(1) - 1.0
    features["high_low_range"] = (high - low) / close.replace(0.0, np.nan)

    sma5 = close.rolling(5, min_periods=5).mean()
    sma20 = close.rolling(20, min_periods=20).mean()
    features["close_to_sma5"] = close / sma5 - 1.0
    features["close_to_sma20"] = close / sma20 - 1.0
    features["sma5_to_sma20"] = sma5 / sma20 - 1.0

    features["rsi_14"] = relative_strength_index(close)
    features["volatility_5d"] = returns.rolling(5, min_periods=5).std(ddof=1)
    features["volatility_20d"] = returns.rolling(20, min_periods=20).std(ddof=1)

    volume_sma = volume.rolling(20, min_periods=20).mean()
    features["relative_volume"] = volume / volume_sma.replace(0.0, np.nan)

    rolling_std = close.rolling(20, min_periods=20).std(ddof=0)
    upper = sma20 + 2.0 * rolling_std
    lower = sma20 - 2.0 * rolling_std
    features["bb_position"] = (close - lower) / (upper - lower).replace(0.0, np.nan)

    ema_fast = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_slow = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=9, adjust=False, min_periods=9).mean()
    features["macd_hist"] = (macd_line - signal_line) / close

    return features.replace([np.inf, -np.inf], np.nan)


def build_forward_returns(
    frame: pd.DataFrame, horizons: tuple[int, ...] = FORWARD_HORIZONS
) -> pd.DataFrame:
    """Compute forward returns for each requested horizon.

    ``forward_return_1d`` at session ``t`` is the return from the close of ``t``
    to the close of ``t+1``. This is the only place future prices are touched,
    and the result is used exclusively as a target.
    """
    close = frame["close"].astype(float)
    forward = pd.DataFrame(index=frame.index)
    for horizon in horizons:
        forward[f"forward_return_{horizon}d"] = close.shift(-horizon) / close - 1.0
    forward["same_day_return"] = close.pct_change()
    return forward


def add_market_index(
    features: pd.DataFrame, index_returns: pd.Series | None
) -> pd.DataFrame:
    """Attach broad-market context columns, if an index series is supplied."""
    if index_returns is None or index_returns.dropna().empty:
        return features
    aligned = index_returns.reindex(features.index)
    if float(aligned.notna().mean()) < 0.5:
        logger.warning("Market index covers less than half the sessions; skipping.")
        return features
    out = features.copy()
    out["market_return"] = aligned
    out["market_return_5d"] = aligned.rolling(5, min_periods=5).sum()
    return out


def build_equal_weight_index(price_frames: dict[str, pd.DataFrame]) -> pd.Series:
    """Build an equal-weighted daily return series from many tickers.

    The cross-sectional mean of constituent daily returns is a serviceable proxy
    for "how the market moved today" and is derived entirely from data already
    in the project, so it needs no extra download.
    """
    returns = [
        frame["close"].astype(float).pct_change().rename(ticker)
        for ticker, frame in price_frames.items()
    ]
    if not returns:
        return pd.Series(dtype=float)
    combined = pd.concat(returns, axis=1).sort_index()
    market = combined.mean(axis=1, skipna=True)
    market.name = "market_return"
    logger.info("Equal-weight market proxy built from %d tickers", combined.shape[1])
    return market
