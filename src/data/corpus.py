"""Reading the raw financial-message corpus from disk.

The source corpus is the StockNet dataset (Xu & Cohen, ACL 2018), which
collects public financial-news and market-commentary messages referencing the
cashtag of each of 87 large-cap US tickers, alongside daily OHLCV for the same
names. It is published for research use at
``github.com/yumoxu/stocknet-dataset``.

Only derived, aggregated quantities are committed to this repository. The raw
messages themselves stay on the machine that builds the snapshot, which keeps
the repository small and avoids redistributing third-party content.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pandas as pd

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

SOURCE_NAME = "StockNet financial message corpus (Xu & Cohen, ACL 2018)"
SOURCE_URL = "https://github.com/yumoxu/stocknet-dataset"


@dataclass(frozen=True)
class Message:
    """One financial message referencing a ticker."""

    ticker: str
    created_at: str
    text: str
    author: str
    source_file: str


def iter_ticker_messages(ticker_dir: Path, ticker: str) -> Iterator[Message]:
    """Yield every message stored under one ticker's directory.

    Each file is one calendar day of JSON-lines records. Malformed lines are
    skipped rather than aborting the build, because a single bad record in a
    120,000-message corpus should not cost the whole dataset.
    """
    for day_file in sorted(ticker_dir.iterdir()):
        if not day_file.is_file():
            continue
        try:
            content = day_file.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:  # pragma: no cover - filesystem specific
            logger.warning("Could not read %s: %s", day_file, exc)
            continue

        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            text = record.get("text")
            created = record.get("created_at")
            if not text or not created:
                continue

            user = record.get("user") or {}
            yield Message(
                ticker=ticker,
                created_at=created,
                text=text,
                author=str(user.get("screen_name") or ""),
                source_file=day_file.name,
            )


def load_corpus(root: Path, tickers: list[str] | None = None) -> pd.DataFrame:
    """Load the whole message corpus into a single frame.

    Args:
        root: Directory containing one sub-directory per ticker.
        tickers: Optional subset of tickers to read.

    Returns:
        A frame with ``ticker``, ``created_at``, ``text``, ``author`` columns.

    Raises:
        FileNotFoundError: If ``root`` does not exist.
    """
    if not root.exists():
        raise FileNotFoundError(
            f"Message corpus not found at {root}.\n"
            f"Download it first:\n  git clone --depth 1 {SOURCE_URL}.git"
        )

    directories = sorted(path for path in root.iterdir() if path.is_dir())
    if tickers:
        wanted = {t.upper() for t in tickers}
        directories = [path for path in directories if path.name.upper() in wanted]

    records: list[Message] = []
    for directory in directories:
        ticker = directory.name.upper()
        before = len(records)
        records.extend(iter_ticker_messages(directory, ticker))
        logger.debug("%s: %d messages", ticker, len(records) - before)

    if not records:
        raise FileNotFoundError(f"No messages found under {root}")

    frame = pd.DataFrame(
        {
            "ticker": [m.ticker for m in records],
            "created_at": [m.created_at for m in records],
            "text": [m.text for m in records],
            "author": [m.author for m in records],
        }
    )
    frame["created_at"] = pd.to_datetime(
        frame["created_at"], format="%a %b %d %H:%M:%S %z %Y", errors="coerce", utc=True
    )
    dropped = int(frame["created_at"].isna().sum())
    if dropped:
        logger.warning("Dropped %d message(s) with unparsable timestamps", dropped)
        frame = frame.dropna(subset=["created_at"])

    frame = frame.drop_duplicates(subset=["ticker", "text", "created_at"])
    logger.info(
        "Loaded %d messages across %d tickers (%s to %s)",
        len(frame),
        frame["ticker"].nunique(),
        frame["created_at"].min().date(),
        frame["created_at"].max().date(),
    )
    return frame.reset_index(drop=True)


def load_price_frames(root: Path, tickers: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Load per-ticker OHLCV CSVs published alongside the message corpus.

    Args:
        root: Directory containing ``<TICKER>.csv`` files.
        tickers: Optional subset to read.

    Returns:
        Mapping of ticker to a date-indexed OHLCV frame.

    Raises:
        FileNotFoundError: If ``root`` does not exist.
    """
    if not root.exists():
        raise FileNotFoundError(f"Price directory not found at {root}")

    frames: dict[str, pd.DataFrame] = {}
    wanted = {t.upper() for t in tickers} if tickers else None

    for path in sorted(root.glob("*.csv")):
        ticker = path.stem.upper()
        if wanted and ticker not in wanted:
            continue
        raw = pd.read_csv(path, parse_dates=["Date"])
        raw.columns = [c.lower().replace(" ", "_") for c in raw.columns]
        frame = (
            raw.rename(columns={"date": "date"})
            .dropna(subset=["date", "close"])
            .set_index("date")
            .sort_index()
        )
        frame = frame[~frame.index.duplicated(keep="last")]
        keep = [c for c in ("open", "high", "low", "close", "adj_close", "volume") if c in frame]
        frames[ticker] = frame[keep].astype(float)

    logger.info("Loaded price history for %d tickers", len(frames))
    return frames
