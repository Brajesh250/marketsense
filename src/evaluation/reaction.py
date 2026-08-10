"""News-to-market-reaction analytics.

These are the descriptive answers to the project's research question, computed
directly from the joined panel: what happens to a stock after a day of strongly
positive coverage, and does it differ from a day of strongly negative coverage?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config.settings import STRONG_NEGATIVE_THRESHOLD, STRONG_POSITIVE_THRESHOLD
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

SENTIMENT_ORDER: tuple[str, str, str] = ("Negative", "Neutral", "Positive")


def sentiment_bucket(
    mean_sentiment: pd.Series,
    positive_threshold: float = STRONG_POSITIVE_THRESHOLD,
    negative_threshold: float = STRONG_NEGATIVE_THRESHOLD,
) -> pd.Series:
    """Bucket daily mean sentiment into Negative / Neutral / Positive."""
    labels = pd.Series("Neutral", index=mean_sentiment.index, dtype=object)
    labels[mean_sentiment >= positive_threshold] = "Positive"
    labels[mean_sentiment <= negative_threshold] = "Negative"
    return labels


def returns_by_sentiment(
    frame: pd.DataFrame,
    sentiment_column: str = "mean_sentiment",
    return_columns: tuple[str, ...] = ("forward_return_1d", "forward_return_2d", "forward_return_5d"),
) -> pd.DataFrame:
    """Average forward returns within each sentiment bucket.

    Args:
        frame: Joined panel with sentiment and forward-return columns.
        sentiment_column: Which sentiment measure to bucket on.
        return_columns: Forward-return horizons to summarise.

    Returns:
        A tidy frame with one row per bucket and mean/median/count per horizon.
    """
    working = frame.copy()
    working["bucket"] = sentiment_bucket(working[sentiment_column])

    available = [c for c in return_columns if c in working.columns]
    aggregations = {c: ["mean", "median", "std"] for c in available}
    aggregations["bucket"] = ["size"]

    grouped = working.groupby("bucket").agg(aggregations)
    grouped.columns = ["_".join(col).strip("_") for col in grouped.columns]
    grouped = grouped.rename(columns={"bucket_size": "observations"})

    for column in grouped.columns:
        if column.startswith("forward_return"):
            grouped[column] = grouped[column] * 100

    ordered = grouped.reindex([b for b in SENTIMENT_ORDER if b in grouped.index])
    return ordered.reset_index()


def sentiment_spread_test(
    frame: pd.DataFrame,
    sentiment_column: str = "mean_sentiment",
    return_column: str = "forward_return_1d",
) -> dict[str, float | int | str]:
    """Test whether positive-news days differ from negative-news days.

    A Welch two-sample t-test is used because the two groups have very different
    sizes and variances. The result is reported as-is, including when it is not
    significant, because "sentiment does not separate returns" is a legitimate
    and useful finding.
    """
    working = frame.copy()
    working["bucket"] = sentiment_bucket(working[sentiment_column])

    positive = working.loc[working["bucket"] == "Positive", return_column].dropna()
    negative = working.loc[working["bucket"] == "Negative", return_column].dropna()

    if len(positive) < 10 or len(negative) < 10:
        return {
            "status": "insufficient_data",
            "n_positive": int(len(positive)),
            "n_negative": int(len(negative)),
        }

    statistic, p_value = stats.ttest_ind(positive, negative, equal_var=False)
    pooled_std = np.sqrt((positive.var(ddof=1) + negative.var(ddof=1)) / 2)
    cohens_d = float((positive.mean() - negative.mean()) / pooled_std) if pooled_std else 0.0

    return {
        "status": "ok",
        "n_positive": int(len(positive)),
        "n_negative": int(len(negative)),
        "mean_positive_pct": float(positive.mean() * 100),
        "mean_negative_pct": float(negative.mean() * 100),
        "spread_pct": float((positive.mean() - negative.mean()) * 100),
        "t_statistic": float(statistic),
        "p_value": float(p_value),
        "cohens_d": cohens_d,
        "significant_at_5pct": bool(p_value < 0.05),
    }


def ticker_sentiment_ranking(frame: pd.DataFrame, min_sessions: int = 30) -> pd.DataFrame:
    """Rank tickers by their average news sentiment over the sample."""
    grouped = frame.groupby("ticker").agg(
        sessions=("mean_sentiment", "size"),
        avg_sentiment=("mean_sentiment", "mean"),
        avg_headlines=("headline_count", "mean"),
        total_headlines=("headline_count", "sum"),
        positive_share=("positive_share", "mean"),
        negative_share=("negative_share", "mean"),
    )
    filtered = grouped.loc[grouped["sessions"] >= min_sessions]
    return filtered.sort_values("avg_sentiment", ascending=False).reset_index()


def news_volume_vs_volatility(frame: pd.DataFrame) -> dict[str, float | int | str]:
    """Correlate abnormal news volume with realised volatility."""
    if "abnormal_news_volume" not in frame or "volatility_20d" not in frame:
        return {"status": "unavailable"}

    aligned = frame[["abnormal_news_volume", "volatility_20d"]].dropna()
    if len(aligned) < 30:
        return {"status": "insufficient_data", "observations": int(len(aligned))}

    pearson, p_pearson = stats.pearsonr(
        aligned["abnormal_news_volume"], aligned["volatility_20d"]
    )
    spearman, p_spearman = stats.spearmanr(
        aligned["abnormal_news_volume"], aligned["volatility_20d"]
    )
    return {
        "status": "ok",
        "observations": int(len(aligned)),
        "pearson_r": float(pearson),
        "pearson_p": float(p_pearson),
        "spearman_rho": float(spearman),
        "spearman_p": float(p_spearman),
    }


def contemporaneous_vs_forward(
    frame: pd.DataFrame,
    sentiment_column: str = "mean_sentiment",
) -> pd.DataFrame:
    """Compare sentiment's link to *today's* return against *tomorrow's*.

    This is the sharpest diagnostic in the project. If sentiment tracks the
    same-session return but not the next one, the news is already reflected in
    the price by the close - which is what an efficient market implies, and what
    separates a descriptive relationship from a predictive one.
    """
    rows = []
    targets = [
        ("same_day_return", "Same session (contemporaneous)"),
        ("forward_return_1d", "Next session (predictive)"),
        ("forward_return_2d", "Two sessions ahead"),
        ("forward_return_5d", "Five sessions ahead"),
    ]
    for column, label in targets:
        if column not in frame.columns:
            continue
        aligned = frame[[sentiment_column, column]].dropna()
        if len(aligned) < 30:
            continue
        pearson, p_value = stats.pearsonr(aligned[sentiment_column], aligned[column])
        rows.append(
            {
                "window": label,
                "column": column,
                "observations": int(len(aligned)),
                "pearson_r": float(pearson),
                "pearson_p": float(p_value),
                "significant_at_5pct": bool(p_value < 0.05),
            }
        )
    return pd.DataFrame(rows)


def sentiment_return_correlation(
    frame: pd.DataFrame,
    sentiment_columns: tuple[str, ...] = (
        "mean_sentiment", "net_sentiment", "model_mean_sentiment",
        "lexicon_mean_sentiment", "headline_count",
    ),
    return_column: str = "forward_return_1d",
) -> pd.DataFrame:
    """Correlate each sentiment measure with the chosen return column."""
    rows = []
    for column in sentiment_columns:
        if column not in frame.columns:
            continue
        aligned = frame[[column, return_column]].dropna()
        if len(aligned) < 30:
            continue
        pearson, p_value = stats.pearsonr(aligned[column], aligned[return_column])
        spearman, sp_value = stats.spearmanr(aligned[column], aligned[return_column])
        rows.append(
            {
                "feature": column,
                "observations": int(len(aligned)),
                "pearson_r": float(pearson),
                "pearson_p": float(p_value),
                "spearman_rho": float(spearman),
                "spearman_p": float(sp_value),
                "significant_at_5pct": bool(p_value < 0.05),
            }
        )
    return pd.DataFrame(rows).sort_values("pearson_r", key=abs, ascending=False).reset_index(drop=True)


def event_study(
    frame: pd.DataFrame,
    sentiment_column: str = "mean_sentiment",
    horizons: tuple[int, ...] = (1, 2, 5),
) -> pd.DataFrame:
    """Cumulative average return by horizon for each sentiment bucket.

    A simple event-study view: on day 0 the bucket is assigned from that
    session's news, and the mean cumulative return is tracked forward.
    """
    working = frame.copy()
    working["bucket"] = sentiment_bucket(working[sentiment_column])

    rows = []
    for bucket, group in working.groupby("bucket"):
        rows.append({"bucket": bucket, "horizon": 0, "mean_cumulative_return_pct": 0.0,
                     "observations": int(len(group))})
        for horizon in horizons:
            column = f"forward_return_{horizon}d"
            if column not in group.columns:
                continue
            values = group[column].dropna()
            rows.append(
                {
                    "bucket": bucket,
                    "horizon": horizon,
                    "mean_cumulative_return_pct": float(values.mean() * 100),
                    "observations": int(len(values)),
                }
            )
    table = pd.DataFrame(rows)
    table["bucket"] = pd.Categorical(table["bucket"], categories=SENTIMENT_ORDER, ordered=True)
    return table.sort_values(["bucket", "horizon"]).reset_index(drop=True)
