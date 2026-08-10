"""Build the reproducible news + market snapshot that ships with the repository.

Pipeline
--------
1. read the raw message corpus from disk;
2. score every message with three sentiment engines;
3. align each message to the trading session it could actually influence
   (post-close messages roll to the next session, weekends and holidays roll
   forward over the exchange calendar);
4. aggregate to one row per ticker and session;
5. join price features and forward returns;
6. write compressed CSVs plus provenance metadata.

Only derived aggregates and a small illustrative message sample are written, so
the committed snapshot stays a few megabytes and no third-party corpus is
redistributed wholesale.

Usage:
    python scripts/build_dataset.py --corpus data/raw/stocknet-dataset
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import (
    HEADLINE_SAMPLE_FILE,
    MIN_MESSAGES_PER_DAY,
    NEWS_DAILY_FILE,
    PRICES_FILE,
    SNAPSHOT_META_FILE,
)
from src.data.alignment import assign_trading_sessions
from src.data.corpus import SOURCE_NAME, SOURCE_URL, load_corpus, load_price_frames
from src.features.market_features import (
    add_market_index,
    build_equal_weight_index,
    build_forward_returns,
    build_market_features,
)
from src.features.news_features import add_temporal_features, aggregate_daily, filter_sparse_days
from src.sentiment.engines import LexiconEngine, TrainedModelEngine, VaderEngine
from src.utils.logging_utils import get_logger

logger = get_logger("build_dataset")

SAMPLE_SIZE = 4000
RANDOM_SEED = 42


def score_messages(frame: pd.DataFrame) -> pd.DataFrame:
    """Score every message with each available sentiment engine."""
    texts = frame["text"].tolist()
    logger.info("Scoring %d messages with VADER...", len(texts))
    vader = VaderEngine().score_batch(texts)

    logger.info("Scoring with the Loughran-McDonald finance lexicon...")
    lexicon = LexiconEngine().score_batch(texts)

    scored = frame.reset_index(drop=True).copy()
    scored["compound"] = vader["compound"].to_numpy()
    scored["vader_label"] = vader["label"].to_numpy()
    scored["lexicon_compound"] = lexicon["compound"].to_numpy()
    scored["lexicon_label"] = lexicon["label"].to_numpy()

    try:
        engine = TrainedModelEngine.load()
        logger.info("Scoring with the trained PhraseBank classifier...")
        model = engine.score_batch(texts)
        scored["model_compound"] = model["compound"].to_numpy()
        scored["model_label"] = model["label"].to_numpy()
        scored["model_confidence"] = model["confidence"].to_numpy()
    except FileNotFoundError as exc:
        logger.warning("Trained classifier unavailable (%s); continuing without it.", exc)

    return scored


def align_messages(
    scored: pd.DataFrame, price_frames: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Attach the trading session each message is eligible to affect."""
    aligned_parts: list[pd.DataFrame] = []
    for ticker, group in scored.groupby("ticker", sort=False):
        frame = price_frames.get(ticker)
        if frame is None or frame.empty:
            logger.warning("No price history for %s; dropping its messages.", ticker)
            continue
        alignment = assign_trading_sessions(group["created_at"], frame.index)
        part = group.copy()
        part["session_date"] = alignment["session_date"].to_numpy()
        part["after_close"] = alignment["after_close"].to_numpy()
        part["local_time"] = alignment["local_time"].to_numpy()
        aligned_parts.append(part)

    aligned = pd.concat(aligned_parts, ignore_index=True)
    unmatched = int(aligned["session_date"].isna().sum())
    after_close_share = float(aligned["after_close"].mean())
    logger.info(
        "Aligned %d messages (%.1f%% published after the close; %d had no future session)",
        len(aligned), after_close_share * 100, unmatched,
    )
    return aligned.dropna(subset=["session_date"])


def build_market_table(
    price_frames: dict[str, pd.DataFrame], tickers: list[str]
) -> pd.DataFrame:
    """Stack per-ticker market features and forward returns into one frame."""
    market_index = build_equal_weight_index(price_frames)

    blocks: list[pd.DataFrame] = []
    for ticker in tickers:
        frame = price_frames.get(ticker)
        if frame is None or len(frame) < 60:
            continue
        features = add_market_index(build_market_features(frame), market_index)
        forward = build_forward_returns(frame)
        block = features.join(forward)
        block["close"] = frame["close"].astype(float)
        block["volume"] = frame["volume"].astype(float) if "volume" in frame else np.nan
        block["ticker"] = ticker
        blocks.append(block.reset_index().rename(columns={"date": "session_date"}))

    table = pd.concat(blocks, ignore_index=True)
    # Full float64 repr inflates the committed CSV several-fold for no analytical
    # benefit: six decimals is far finer than the precision of a daily return.
    float_columns = table.select_dtypes("float").columns
    table[float_columns] = table[float_columns].round(6)
    logger.info("Built market table: %d ticker-sessions", len(table))
    return table


def build_headline_sample(aligned: pd.DataFrame, size: int = SAMPLE_SIZE) -> pd.DataFrame:
    """Take a reproducible sample of individual messages for the dashboard.

    The application needs a handful of real examples to display; it does not
    need the full corpus. Sampling keeps the committed file small.
    """
    columns = [
        c
        for c in (
            "ticker", "session_date", "created_at", "text", "compound",
            "vader_label", "model_compound", "model_label", "lexicon_compound",
        )
        if c in aligned.columns
    ]
    if len(aligned) <= size:
        sample = aligned[columns].copy()
    else:
        sample = aligned[columns].sample(n=size, random_state=RANDOM_SEED).copy()
    sample["text"] = sample["text"].str.slice(0, 280)
    return sample.sort_values(["session_date", "ticker"]).reset_index(drop=True)


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/raw/stocknet-dataset"),
        help="Root of the downloaded StockNet dataset.",
    )
    parser.add_argument("--min-messages", type=int, default=MIN_MESSAGES_PER_DAY)
    args = parser.parse_args()

    message_root = args.corpus / "tweet" / "raw"
    price_root = args.corpus / "price" / "raw"

    corpus = load_corpus(message_root)
    price_frames = load_price_frames(price_root)

    scored = score_messages(corpus)
    aligned = align_messages(scored, price_frames)

    daily = aggregate_daily(aligned)
    daily = add_temporal_features(daily)
    daily = filter_sparse_days(daily, args.min_messages)

    tickers = sorted(daily["ticker"].unique().tolist())
    market = build_market_table(price_frames, tickers)

    daily["session_date"] = pd.to_datetime(daily["session_date"])
    market["session_date"] = pd.to_datetime(market["session_date"])

    daily_floats = daily.select_dtypes("float").columns
    daily[daily_floats] = daily[daily_floats].round(6)

    NEWS_DAILY_FILE.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(NEWS_DAILY_FILE, index=False, compression="gzip")
    market.to_csv(PRICES_FILE, index=False, compression="gzip")

    sample = build_headline_sample(aligned)
    sample.to_csv(HEADLINE_SAMPLE_FILE, index=False, compression="gzip")

    metadata = {
        "source_name": SOURCE_NAME,
        "source_url": SOURCE_URL,
        "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "messages_ingested": int(len(corpus)),
        "messages_aligned": int(len(aligned)),
        "share_published_after_close": round(float(aligned["after_close"].mean()), 4),
        "ticker_sessions_with_news": int(len(daily)),
        "tickers_with_news": int(daily["ticker"].nunique()),
        "min_messages_per_session": int(args.min_messages),
        "news_start_date": str(daily["session_date"].min().date()),
        "news_end_date": str(daily["session_date"].max().date()),
        "price_start_date": str(market["session_date"].min().date()),
        "price_end_date": str(market["session_date"].max().date()),
        "price_ticker_sessions": int(len(market)),
        "headline_sample_rows": int(len(sample)),
        "sentiment_engines": ["vader", "loughran_mcdonald", "trained_classifier"],
        "alignment_rule": (
            "Message timestamps are converted from UTC to America/New_York; "
            "messages at or after 16:00 local roll to the next calendar day, then "
            "roll forward over weekends and holidays to the next real session."
        ),
        "redistribution_note": (
            "Only aggregated daily features and a 4,000-row illustrative message "
            "sample are committed. The full corpus stays with its original "
            "publisher."
        ),
    }
    with SNAPSHOT_META_FILE.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print("\n" + "=" * 70)
    print(f"Messages ingested        : {metadata['messages_ingested']:,}")
    print(f"Messages aligned         : {metadata['messages_aligned']:,}")
    print(f"Published after close    : {metadata['share_published_after_close'] * 100:.1f}%")
    print(f"Ticker-sessions with news: {metadata['ticker_sessions_with_news']:,}")
    print(f"Tickers                  : {metadata['tickers_with_news']}")
    print(f"News window              : {metadata['news_start_date']} to {metadata['news_end_date']}")
    for path in (NEWS_DAILY_FILE, PRICES_FILE, HEADLINE_SAMPLE_FILE):
        print(f"  {path.name}: {path.stat().st_size / 1024 / 1024:.2f} MB")
    print("=" * 70 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
