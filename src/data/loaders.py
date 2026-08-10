"""Access to the bundled snapshot, plus an optional live-news layer."""

from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from config.settings import (
    HEADLINE_SAMPLE_FILE,
    NEWS_DAILY_FILE,
    PRICES_FILE,
    SNAPSHOT_META_FILE,
)
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class SnapshotMissingError(FileNotFoundError):
    """Raised when the bundled snapshot files are not present."""


def _require(path) -> None:
    """Raise a helpful error if a snapshot file is missing."""
    if not path.exists():
        raise SnapshotMissingError(
            f"{path.name} not found at {path}. Rebuild the snapshot with "
            "`python scripts/build_dataset.py`."
        )


@lru_cache(maxsize=1)
def load_news_daily() -> pd.DataFrame:
    """Load per-ticker, per-session aggregated news features."""
    _require(NEWS_DAILY_FILE)
    frame = pd.read_csv(NEWS_DAILY_FILE, parse_dates=["session_date"])
    frame = frame.sort_values(["ticker", "session_date"]).reset_index(drop=True)
    logger.info(
        "Loaded news aggregates: %d ticker-sessions, %d tickers, %s to %s",
        len(frame), frame["ticker"].nunique(),
        frame["session_date"].min().date(), frame["session_date"].max().date(),
    )
    return frame


@lru_cache(maxsize=1)
def load_prices() -> pd.DataFrame:
    """Load per-ticker market features and forward returns."""
    _require(PRICES_FILE)
    frame = pd.read_csv(PRICES_FILE, parse_dates=["session_date"])
    return frame.sort_values(["ticker", "session_date"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def load_headline_sample() -> pd.DataFrame:
    """Load the illustrative sample of individual messages."""
    _require(HEADLINE_SAMPLE_FILE)
    frame = pd.read_csv(HEADLINE_SAMPLE_FILE, parse_dates=["session_date"])
    if "created_at" in frame.columns:
        frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True, errors="coerce")
    return frame.sort_values("session_date", ascending=False).reset_index(drop=True)


def snapshot_metadata() -> dict:
    """Return provenance metadata for the bundled snapshot."""
    if not SNAPSHOT_META_FILE.exists():
        return {}
    with SNAPSHOT_META_FILE.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def available_tickers() -> list[str]:
    """Tickers that have both news and price coverage."""
    news = set(load_news_daily()["ticker"].unique())
    prices = set(load_prices()["ticker"].unique())
    return sorted(news & prices)


# ---------------------------------------------------------------------------
# Optional live news
# ---------------------------------------------------------------------------
def fetch_live_headlines(ticker: str, limit: int = 20) -> pd.DataFrame:
    """Fetch current headlines for a ticker, if a network source is reachable.

    Uses ``yfinance``'s news endpoint when available. This is a convenience
    layer for the dashboard only: no published result depends on it, and the
    application works normally when it returns nothing.

    Args:
        ticker: Symbol to look up.
        limit: Maximum number of headlines.

    Returns:
        A frame with ``headline``, ``publisher`` and ``published`` columns,
        empty when live news cannot be retrieved.
    """
    try:
        import yfinance as yf

        items = yf.Ticker(ticker).news or []
    except Exception as exc:  # noqa: BLE001 - any network/parse failure is non-fatal
        logger.info("Live news unavailable for %s: %s", ticker, exc)
        return pd.DataFrame(columns=["headline", "publisher", "published", "url"])

    records = []
    for item in items[:limit]:
        content = item.get("content", item) if isinstance(item, dict) else {}
        title = content.get("title") or item.get("title")
        if not title:
            continue
        provider = content.get("provider") or {}
        records.append(
            {
                "headline": title,
                "publisher": provider.get("displayName") or item.get("publisher") or "",
                "published": content.get("pubDate") or item.get("providerPublishTime") or "",
                "url": (content.get("canonicalUrl") or {}).get("url") or item.get("link") or "",
            }
        )
    return pd.DataFrame(records)
