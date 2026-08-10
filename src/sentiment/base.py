"""Common interface for every sentiment engine.

Three engines are implemented, deliberately chosen to be complementary:

``VaderEngine``
    A general-purpose, social-media-tuned rule-based scorer. Fast, dependency-light
    and the natural baseline.

``LexiconEngine``
    The Loughran-McDonald finance word lists, which are the standard sentiment
    dictionary in accounting and finance research. Words like "liability",
    "crude" or "tax" are neutral in a finance filing but negative to a general
    lexicon, and the LM lists exist precisely to fix that mismatch.

``TrainedModelEngine``
    A TF-IDF plus logistic-regression classifier fitted on the Financial
    PhraseBank, a corpus of finance sentences labelled by human annotators with
    finance-domain knowledge. This is the only engine that *learns* from
    finance-specific labelled data.

``FinBertEngine``
    An optional transformer path. It is never required: the package and weights
    are large, so the default deployment uses the three lightweight engines and
    FinBERT is enabled only where resources allow.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

POSITIVE = "positive"
NEGATIVE = "negative"
NEUTRAL = "neutral"
LABELS: tuple[str, str, str] = (NEGATIVE, NEUTRAL, POSITIVE)

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_MENTION_PATTERN = re.compile(r"@\w+")
_CASHTAG_PATTERN = re.compile(r"\$([A-Za-z]{1,6})\b")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_RT_PATTERN = re.compile(r"^RT\s+(@\w+\s*:\s*)?", flags=re.IGNORECASE)
_LEADING_PUNCTUATION = re.compile(r"^[\s:;,\-–—|]+")
_HTML_ENTITIES = {"&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'"}


@dataclass(frozen=True)
class SentimentScore:
    """A single message's sentiment as produced by one engine."""

    positive: float
    negative: float
    neutral: float
    compound: float
    label: str
    confidence: float

    def as_dict(self) -> dict[str, float | str]:
        """Return the score as a plain dictionary."""
        return {
            "positive": self.positive,
            "negative": self.negative,
            "neutral": self.neutral,
            "compound": self.compound,
            "label": self.label,
            "confidence": self.confidence,
        }


class SentimentEngine(Protocol):
    """Interface every sentiment engine implements."""

    name: str

    def score(self, text: str) -> SentimentScore:
        """Score a single piece of text."""

    def score_batch(self, texts: list[str]) -> pd.DataFrame:
        """Score many texts, returning one row per input."""


def clean_text(text: str, keep_cashtags: bool = True) -> str:
    """Normalise raw message text for sentiment scoring.

    Removes URLs, @-mentions, retweet prefixes and HTML entities, and collapses
    whitespace. Cashtags are reduced to the bare ticker by default because the
    ``$`` prefix confuses word-based lexicons.

    Args:
        text: Raw message text.
        keep_cashtags: Keep the ticker word after stripping the ``$``.

    Returns:
        Cleaned text, possibly empty.
    """
    if not isinstance(text, str):
        return ""
    cleaned = _RT_PATTERN.sub("", text)
    for entity, replacement in _HTML_ENTITIES.items():
        cleaned = cleaned.replace(entity, replacement)
    cleaned = _URL_PATTERN.sub(" ", cleaned)
    cleaned = _MENTION_PATTERN.sub(" ", cleaned)
    cleaned = _CASHTAG_PATTERN.sub(r"\1" if keep_cashtags else " ", cleaned)
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    # Removing a mention can leave a dangling separator, e.g. "RT @user: text"
    # becomes ": text" once the handle is stripped.
    return _LEADING_PUNCTUATION.sub("", cleaned).strip()


def label_from_compound(compound: float, neutral_band: float = 0.05) -> str:
    """Map a compound score in ``[-1, 1]`` onto a three-way label."""
    if compound >= neutral_band:
        return POSITIVE
    if compound <= -neutral_band:
        return NEGATIVE
    return NEUTRAL


def empty_score() -> SentimentScore:
    """Return the neutral score used for empty or unscorable text."""
    return SentimentScore(
        positive=0.0, negative=0.0, neutral=1.0, compound=0.0,
        label=NEUTRAL, confidence=0.0,
    )


def scores_to_frame(scores: list[SentimentScore]) -> pd.DataFrame:
    """Convert a list of scores into a tidy frame."""
    if not scores:
        return pd.DataFrame(
            columns=["positive", "negative", "neutral", "compound", "label", "confidence"]
        )
    frame = pd.DataFrame([score.as_dict() for score in scores])
    numeric = ["positive", "negative", "neutral", "compound", "confidence"]
    frame[numeric] = frame[numeric].astype(float)
    return frame


def agreement_rate(left: pd.Series, right: pd.Series) -> float:
    """Share of rows on which two label series agree."""
    aligned = pd.concat([left, right], axis=1).dropna()
    if aligned.empty:
        return float("nan")
    return float((aligned.iloc[:, 0] == aligned.iloc[:, 1]).mean())


def numeric_score(frame: pd.DataFrame) -> np.ndarray:
    """Return the compound column as a float array, tolerating missing rows."""
    return frame["compound"].to_numpy(dtype=float) if "compound" in frame else np.array([])
