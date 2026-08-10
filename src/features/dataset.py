"""Joining news aggregates with market features into the modelling dataset.

The join is an inner join on ``(ticker, session_date)``: a row exists only when
a ticker had at least the minimum number of messages on a session *and* has a
computable market feature vector and a realised forward return. That keeps the
market-only and market-plus-sentiment models on **exactly the same rows**, which
is what makes the comparison between them a controlled experiment rather than
two unrelated numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config.settings import MARKET_FEATURES, SENTIMENT_FEATURES, TARGET_HORIZON
from src.data.loaders import load_news_daily, load_prices
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ModellingDataset:
    """The joined, model-ready panel."""

    frame: pd.DataFrame
    market_features: list[str]
    sentiment_features: list[str]
    target_column: str
    horizon: int
    dropped: dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of usable observations."""
        return len(self.frame)

    @property
    def dates(self) -> pd.DatetimeIndex:
        """Session date of every row."""
        return pd.DatetimeIndex(self.frame["session_date"])

    @property
    def target(self) -> pd.Series:
        """Binary label series."""
        return self.frame[self.target_column].astype(int)

    def features(self, groups: tuple[str, ...]) -> pd.DataFrame:
        """Return the feature matrix for the requested groups.

        Args:
            groups: Any combination of ``"market"`` and ``"sentiment"``.

        Returns:
            A float frame containing only the requested columns.

        Raises:
            ValueError: If ``groups`` is empty or contains an unknown name.
        """
        if not groups:
            raise ValueError("At least one feature group must be requested.")
        columns: list[str] = []
        for group in groups:
            if group == "market":
                columns.extend(self.market_features)
            elif group == "sentiment":
                columns.extend(self.sentiment_features)
            else:
                raise ValueError(f"Unknown feature group '{group}'.")
        return self.frame[columns].astype(float)


def build_dataset(
    horizon: int = TARGET_HORIZON,
    min_headlines: int | None = None,
    tickers: list[str] | None = None,
) -> ModellingDataset:
    """Join news and market data into one supervised panel.

    Args:
        horizon: Forward-return horizon in trading sessions. ``1`` gives the
            next-session direction target.
        min_headlines: Optional stricter message-count floor than the one already
            applied when the snapshot was built.
        tickers: Optional subset of tickers.

    Returns:
        A :class:`ModellingDataset`.

    Raises:
        ValueError: If the join leaves no usable rows.
    """
    news = load_news_daily()
    prices = load_prices()

    if tickers:
        wanted = {t.upper() for t in tickers}
        news = news.loc[news["ticker"].isin(wanted)]
        prices = prices.loc[prices["ticker"].isin(wanted)]
    if min_headlines:
        news = news.loc[news["headline_count"] >= min_headlines]

    dropped: dict[str, int] = {"news_rows": int(len(news)), "price_rows": int(len(prices))}

    merged = news.merge(prices, on=["ticker", "session_date"], how="inner", validate="1:1")
    dropped["after_join"] = int(len(merged))

    target_return = f"forward_return_{horizon}d"
    if target_return not in merged.columns:
        raise ValueError(f"Snapshot has no column '{target_return}'.")

    target_column = f"target_up_{horizon}d"
    merged[target_column] = (merged[target_return] > 0).astype("Int64")
    merged.loc[merged[target_return].isna(), target_column] = pd.NA

    market_features = [c for c in MARKET_FEATURES if c in merged.columns]
    sentiment_features = [c for c in SENTIMENT_FEATURES if c in merged.columns]
    missing_market = set(MARKET_FEATURES) - set(market_features)
    missing_sentiment = set(SENTIMENT_FEATURES) - set(sentiment_features)
    if missing_market:
        logger.warning("Market features absent from snapshot: %s", sorted(missing_market))
    if missing_sentiment:
        logger.warning("Sentiment features absent from snapshot: %s", sorted(missing_sentiment))

    required = market_features + sentiment_features + [target_column, target_return]
    merged = merged.replace([np.inf, -np.inf], np.nan)
    clean = merged.dropna(subset=required).copy()
    dropped["after_dropna"] = int(len(clean))

    if clean.empty:
        raise ValueError("No usable rows after joining news and market data.")

    clean = clean.sort_values(["session_date", "ticker"]).reset_index(drop=True)
    clean[target_column] = clean[target_column].astype(int)

    logger.info(
        "Modelling dataset: %d rows, %d tickers, %d market + %d sentiment features "
        "(%s to %s)",
        len(clean), clean["ticker"].nunique(), len(market_features),
        len(sentiment_features), clean["session_date"].min().date(),
        clean["session_date"].max().date(),
    )
    return ModellingDataset(
        frame=clean,
        market_features=market_features,
        sentiment_features=sentiment_features,
        target_column=target_column,
        horizon=horizon,
        dropped=dropped,
    )
