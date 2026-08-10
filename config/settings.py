"""Central configuration for MarketSense AI."""

from __future__ import annotations

from pathlib import Path
from typing import Final

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
SNAPSHOT_DIR: Final[Path] = DATA_DIR / "snapshot"
MODEL_DIR: Final[Path] = PROJECT_ROOT / "models"
REPORT_DIR: Final[Path] = PROJECT_ROOT / "reports"

NEWS_DAILY_FILE: Final[Path] = SNAPSHOT_DIR / "news_daily.csv.gz"
PRICES_FILE: Final[Path] = SNAPSHOT_DIR / "prices_daily.csv.gz"
HEADLINE_SAMPLE_FILE: Final[Path] = SNAPSHOT_DIR / "headline_sample.csv.gz"
SNAPSHOT_META_FILE: Final[Path] = SNAPSHOT_DIR / "snapshot_metadata.json"
SENTIMENT_MODEL_FILE: Final[Path] = MODEL_DIR / "phrasebank_sentiment.joblib"
SENTIMENT_MODEL_REPORT: Final[Path] = REPORT_DIR / "sentiment_model_report.json"

for _directory in (RAW_DATA_DIR, SNAPSHOT_DIR, MODEL_DIR, REPORT_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Market-session alignment
# --------------------------------------------------------------------------
# Messages published at or after the closing bell cannot influence that day's
# close, so they are attributed to the next trading session.
EXCHANGE_TIMEZONE: Final[str] = "America/New_York"
MARKET_CLOSE_HOUR: Final[int] = 16
MARKET_CLOSE_MINUTE: Final[int] = 0

# --------------------------------------------------------------------------
# News aggregation
# --------------------------------------------------------------------------
# A ticker-day needs at least this many messages before its aggregate sentiment
# is treated as meaningful.
MIN_MESSAGES_PER_DAY: Final[int] = 3
STRONG_POSITIVE_THRESHOLD: Final[float] = 0.35
STRONG_NEGATIVE_THRESHOLD: Final[float] = -0.35
NEUTRAL_BAND: Final[float] = 0.05

# --------------------------------------------------------------------------
# Feature groups (the core experiment)
# --------------------------------------------------------------------------
MARKET_FEATURES: Final[tuple[str, ...]] = (
    "previous_day_return",
    "return_3d",
    "return_5d",
    "return_10d",
    "rsi_14",
    "volatility_20d",
    "volatility_5d",
    "relative_volume",
    "close_to_sma5",
    "close_to_sma20",
    "sma5_to_sma20",
    "bb_position",
    "macd_hist",
    "market_return",
    "market_return_5d",
    "overnight_return",
    "high_low_range",
)

SENTIMENT_FEATURES: Final[tuple[str, ...]] = (
    "headline_count",
    "log_headline_count",
    "mean_sentiment",
    "median_sentiment",
    "sentiment_std",
    "max_positive_sentiment",
    "max_negative_sentiment",
    "positive_share",
    "negative_share",
    "neutral_share",
    "net_sentiment",
    "sentiment_momentum_3d",
    "sentiment_change",
    "abnormal_news_volume",
    "model_positive_share",
    "model_negative_share",
    "model_mean_sentiment",
    "lexicon_mean_sentiment",
    "lexicon_net_tone",
)

# --------------------------------------------------------------------------
# Modelling
# --------------------------------------------------------------------------
# The news corpus spans roughly two years, so a 70/15/15 cut would leave a test
# window of only about four months. A 60/20/20 cut trades some training data for
# a materially more reliable held-out estimate.
TRAIN_FRACTION: Final[float] = 0.60
VALIDATION_FRACTION: Final[float] = 0.20
RANDOM_STATE: Final[int] = 42
CV_SPLITS: Final[int] = 5
FORWARD_HORIZONS: Final[tuple[int, ...]] = (1, 2, 5)
TARGET_HORIZON: Final[int] = 1

DISCLAIMER: Final[str] = (
    "For educational and research purposes only. This application does not "
    "constitute investment advice."
)
