"""Aligning message timestamps to the trading session they can influence.

This is the step where a news-and-markets project most often leaks. A headline
published at 21:30 UTC on a Tuesday lands *after* the New York close, so it
cannot have moved Tuesday's closing price; attributing it to Tuesday and then
predicting Tuesday-to-Wednesday returns would quietly hand the model
information from the future.

The rule implemented here:

1. convert the publication timestamp from UTC to exchange local time;
2. if it is at or after the closing bell, roll to the following calendar day;
3. roll forward again over weekends and market holidays until a real trading
   session is reached, using the exchange calendar implied by the price data.
"""

from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

from config.settings import EXCHANGE_TIMEZONE, MARKET_CLOSE_HOUR, MARKET_CLOSE_MINUTE
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def to_exchange_time(timestamps: pd.Series) -> pd.Series:
    """Convert a series of UTC timestamps to exchange local time.

    Args:
        timestamps: Timezone-aware or naive UTC timestamps.

    Returns:
        Timezone-aware timestamps in the exchange's timezone.
    """
    converted = pd.to_datetime(timestamps, utc=True, errors="coerce")
    return converted.dt.tz_convert(EXCHANGE_TIMEZONE)


def effective_session_date(local_timestamps: pd.Series) -> pd.Series:
    """Return the calendar date each message is eligible to affect.

    Messages at or after the closing bell are pushed to the next calendar day.
    Weekend and holiday rolling happens later, in :func:`align_to_sessions`,
    because it needs the exchange calendar.
    """
    close = time(MARKET_CLOSE_HOUR, MARKET_CLOSE_MINUTE)
    after_close = local_timestamps.dt.time >= close
    dates = local_timestamps.dt.normalize().dt.tz_localize(None)
    return dates + pd.to_timedelta(after_close.astype(int), unit="D")


def align_to_sessions(
    candidate_dates: pd.Series, trading_sessions: pd.DatetimeIndex
) -> pd.Series:
    """Roll each candidate date forward to the next actual trading session.

    Args:
        candidate_dates: Naive dates produced by :func:`effective_session_date`.
        trading_sessions: Sorted index of real trading dates for the ticker.

    Returns:
        A series of trading-session dates, with ``NaT`` where a message falls
        after the final available session.
    """
    if len(trading_sessions) == 0:
        return pd.Series(pd.NaT, index=candidate_dates.index, dtype="datetime64[ns]")

    sessions = pd.DatetimeIndex(trading_sessions).sort_values()
    positions = sessions.searchsorted(candidate_dates.to_numpy(), side="left")

    aligned = np.full(len(candidate_dates), np.datetime64("NaT"), dtype="datetime64[ns]")
    valid = positions < len(sessions)
    aligned[valid] = sessions.to_numpy()[positions[valid]]

    dropped = int((~valid).sum())
    if dropped:
        logger.debug("%d message(s) fall after the last available session", dropped)
    return pd.Series(aligned, index=candidate_dates.index)


def assign_trading_sessions(
    timestamps: pd.Series, trading_sessions: pd.DatetimeIndex
) -> pd.DataFrame:
    """Full alignment pipeline for one ticker's messages.

    Args:
        timestamps: Publication timestamps, UTC.
        trading_sessions: The ticker's real trading dates.

    Returns:
        A frame with ``local_time``, ``candidate_date``, ``session_date`` and
        an ``after_close`` flag, indexed like ``timestamps``.
    """
    local = to_exchange_time(timestamps)
    close = time(MARKET_CLOSE_HOUR, MARKET_CLOSE_MINUTE)
    candidate = effective_session_date(local)
    session = align_to_sessions(candidate, trading_sessions)
    return pd.DataFrame(
        {
            "local_time": local,
            "after_close": local.dt.time >= close,
            "candidate_date": candidate,
            "session_date": session,
        }
    )
