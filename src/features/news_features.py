"""Aggregating individual message sentiment into daily, per-ticker features.

A model of daily returns cannot consume one row per message: it needs one row
per (ticker, trading session). The aggregation below is deliberately small.
Every additional feature is another chance to overfit a corpus of a few tens of
thousands of messages, so the set covers volume, central tendency, dispersion,
extremes, composition and change over time - and stops there.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import (
    MIN_MESSAGES_PER_DAY,
    NEUTRAL_BAND,
    STRONG_NEGATIVE_THRESHOLD,
    STRONG_POSITIVE_THRESHOLD,
)
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def classify_sentiment(compound: pd.Series, band: float = NEUTRAL_BAND) -> pd.Series:
    """Bucket compound scores into positive / neutral / negative labels."""
    labels = pd.Series("neutral", index=compound.index, dtype=object)
    labels[compound >= band] = "positive"
    labels[compound <= -band] = "negative"
    return labels


def aggregate_daily(scored_messages: pd.DataFrame) -> pd.DataFrame:
    """Collapse scored messages into one row per ticker and trading session.

    Args:
        scored_messages: One row per message, with ``ticker``, ``session_date``,
            ``compound`` (primary engine), ``model_compound`` (trained
            classifier), ``model_label`` and ``lexicon_compound`` columns.

    Returns:
        A frame indexed by a ``ticker`` / ``session_date`` pair with the daily
        aggregate features.

    Raises:
        ValueError: If required columns are absent.
    """
    required = {"ticker", "session_date", "compound"}
    missing = required - set(scored_messages.columns)
    if missing:
        raise ValueError(f"scored_messages is missing columns: {sorted(missing)}")

    frame = scored_messages.dropna(subset=["session_date"]).copy()
    frame["sentiment_class"] = classify_sentiment(frame["compound"])

    grouped = frame.groupby(["ticker", "session_date"], sort=True)

    daily = grouped.agg(
        headline_count=("compound", "size"),
        mean_sentiment=("compound", "mean"),
        median_sentiment=("compound", "median"),
        sentiment_std=("compound", "std"),
        max_positive_sentiment=("compound", "max"),
        max_negative_sentiment=("compound", "min"),
    )

    composition = (
        frame.pivot_table(
            index=["ticker", "session_date"],
            columns="sentiment_class",
            values="compound",
            aggfunc="size",
            fill_value=0,
        )
        .reindex(columns=["positive", "neutral", "negative"], fill_value=0)
        .rename(
            columns={
                "positive": "positive_headline_count",
                "neutral": "neutral_headline_count",
                "negative": "negative_headline_count",
            }
        )
    )
    daily = daily.join(composition)

    daily["strong_positive_count"] = grouped["compound"].apply(
        lambda s: int((s >= STRONG_POSITIVE_THRESHOLD).sum())
    )
    daily["strong_negative_count"] = grouped["compound"].apply(
        lambda s: int((s <= STRONG_NEGATIVE_THRESHOLD).sum())
    )

    for engine_column, prefix in (("model_compound", "model"), ("lexicon_compound", "lexicon")):
        if engine_column in frame.columns:
            engine_stats = grouped[engine_column].agg(["mean", "std"])
            daily[f"{prefix}_mean_sentiment"] = engine_stats["mean"]
            daily[f"{prefix}_sentiment_std"] = engine_stats["std"]

    if "model_label" in frame.columns:
        model_mix = (
            frame.pivot_table(
                index=["ticker", "session_date"],
                columns="model_label",
                values="compound",
                aggfunc="size",
                fill_value=0,
            )
            .reindex(columns=["positive", "neutral", "negative"], fill_value=0)
        )
        totals = model_mix.sum(axis=1).replace(0, np.nan)
        daily["model_positive_share"] = model_mix["positive"] / totals
        daily["model_negative_share"] = model_mix["negative"] / totals

    count = daily["headline_count"].replace(0, np.nan)
    daily["positive_share"] = daily["positive_headline_count"] / count
    daily["negative_share"] = daily["negative_headline_count"] / count
    daily["neutral_share"] = daily["neutral_headline_count"] / count
    daily["net_sentiment"] = daily["positive_share"] - daily["negative_share"]
    daily["log_headline_count"] = np.log1p(daily["headline_count"])
    daily["sentiment_std"] = daily["sentiment_std"].fillna(0.0)

    if "lexicon_mean_sentiment" in daily.columns:
        daily["lexicon_net_tone"] = daily["lexicon_mean_sentiment"].fillna(0.0)

    daily = daily.reset_index()
    logger.info(
        "Aggregated to %d ticker-sessions across %d tickers",
        len(daily),
        daily["ticker"].nunique(),
    )
    return daily


def add_temporal_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Add per-ticker change and momentum features to the daily aggregates.

    These are computed with trailing windows inside each ticker, so no value
    depends on a future session.
    """
    frame = daily.sort_values(["ticker", "session_date"]).copy()
    grouped = frame.groupby("ticker", sort=False)

    frame["sentiment_momentum_3d"] = grouped["mean_sentiment"].transform(
        lambda s: s.rolling(3, min_periods=2).mean()
    )
    frame["sentiment_change"] = grouped["mean_sentiment"].transform(lambda s: s.diff())

    # News volume relative to the ticker's own trailing norm, so a mega-cap with
    # constant coverage is not permanently flagged as "high volume".
    rolling_volume = grouped["headline_count"].transform(
        lambda s: s.rolling(20, min_periods=5).mean()
    )
    frame["abnormal_news_volume"] = frame["headline_count"] / rolling_volume.replace(0, np.nan)

    frame["sentiment_change"] = frame["sentiment_change"].fillna(0.0)
    frame["sentiment_momentum_3d"] = frame["sentiment_momentum_3d"].fillna(
        frame["mean_sentiment"]
    )
    frame["abnormal_news_volume"] = frame["abnormal_news_volume"].fillna(1.0)
    return frame


def filter_sparse_days(
    daily: pd.DataFrame, min_messages: int = MIN_MESSAGES_PER_DAY
) -> pd.DataFrame:
    """Drop ticker-sessions with too few messages to aggregate meaningfully.

    A single message produces a mean with no dispersion and an undefined
    standard deviation; treating that as a sentiment signal adds noise.
    """
    before = len(daily)
    filtered = daily.loc[daily["headline_count"] >= min_messages].copy()
    logger.info(
        "Kept %d of %d ticker-sessions with at least %d messages",
        len(filtered), before, min_messages,
    )
    return filtered
