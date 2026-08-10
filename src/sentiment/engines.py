"""Concrete sentiment engines."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src.sentiment.base import (
    LABELS,
    NEGATIVE,
    NEUTRAL,
    POSITIVE,
    SentimentScore,
    clean_text,
    empty_score,
    label_from_compound,
    scores_to_frame,
)
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# VADER
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _vader_analyzer():
    """Build and cache the VADER analyser."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer()


class VaderEngine:
    """General-purpose rule-based sentiment (Hutto & Gilbert, 2014).

    VADER was tuned on social media text, so it handles emphasis, negation and
    punctuation well. It has no finance vocabulary, which is exactly why it is
    used here as the baseline the domain-specific engines must beat.
    """

    name = "vader"
    display_name = "VADER (general purpose)"

    def score(self, text: str) -> SentimentScore:
        """Score a single message."""
        cleaned = clean_text(text)
        if not cleaned:
            return empty_score()
        raw = _vader_analyzer().polarity_scores(cleaned)
        compound = float(raw["compound"])
        return SentimentScore(
            positive=float(raw["pos"]),
            negative=float(raw["neg"]),
            neutral=float(raw["neu"]),
            compound=compound,
            label=label_from_compound(compound),
            confidence=abs(compound),
        )

    def score_batch(self, texts: list[str]) -> pd.DataFrame:
        """Score a list of messages."""
        return scores_to_frame([self.score(text) for text in texts])


# ---------------------------------------------------------------------------
# Loughran-McDonald finance lexicon
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _lm_analyzer():
    """Build and cache the Loughran-McDonald analyser."""
    import pysentiment2 as ps

    return ps.LM()


class LexiconEngine:
    """Loughran-McDonald finance sentiment lexicon.

    The LM word lists were built by reading corporate filings and reclassifying
    the words that general-purpose dictionaries get wrong in a financial
    context. The tone score is
    ``(positive_hits - negative_hits) / (positive_hits + negative_hits)``.
    """

    name = "loughran_mcdonald"
    display_name = "Loughran-McDonald (finance lexicon)"

    def score(self, text: str) -> SentimentScore:
        """Score a single message."""
        cleaned = clean_text(text)
        if not cleaned:
            return empty_score()

        analyzer = _lm_analyzer()
        tokens = analyzer.tokenize(cleaned)
        if not tokens:
            return empty_score()

        raw = analyzer.get_score(tokens)
        positive_hits = float(raw["Positive"])
        negative_hits = float(raw["Negative"])
        total_hits = positive_hits + negative_hits

        if total_hits == 0:
            return SentimentScore(0.0, 0.0, 1.0, 0.0, NEUTRAL, 0.0)

        compound = (positive_hits - negative_hits) / total_hits
        token_count = max(len(tokens), 1)
        return SentimentScore(
            positive=positive_hits / token_count,
            negative=negative_hits / token_count,
            neutral=max(0.0, 1.0 - total_hits / token_count),
            compound=float(compound),
            label=label_from_compound(compound, neutral_band=0.01),
            # Confidence grows with the number of sentiment words matched.
            confidence=float(min(1.0, total_hits / 3.0)),
        )

    def score_batch(self, texts: list[str]) -> pd.DataFrame:
        """Score a list of messages."""
        return scores_to_frame([self.score(text) for text in texts])


# ---------------------------------------------------------------------------
# Trained classifier
# ---------------------------------------------------------------------------
class TrainedModelEngine:
    """TF-IDF + logistic regression fitted on the Financial PhraseBank.

    Unlike the two lexicon engines, this one learns which finance phrasings are
    positive or negative from sentences that finance-literate annotators
    labelled by hand, so it picks up multi-word cues ("below expectations",
    "raised guidance") that a bag of single words cannot represent.
    """

    name = "trained_classifier"
    display_name = "Trained finance classifier (PhraseBank)"

    def __init__(self, pipeline, classes: list[str] | None = None) -> None:
        """Wrap an already-fitted scikit-learn pipeline."""
        self.pipeline = pipeline
        self.classes = list(classes if classes is not None else pipeline.classes_)

    @classmethod
    def load(cls, path=None) -> "TrainedModelEngine":
        """Load the persisted model from disk.

        Raises:
            FileNotFoundError: If the artefact is missing.
        """
        import joblib

        from config.settings import SENTIMENT_MODEL_FILE

        target = path or SENTIMENT_MODEL_FILE
        if not target.exists():
            raise FileNotFoundError(
                f"Sentiment model not found at {target}. Build it with "
                "`python scripts/build_sentiment_model.py`."
            )
        payload = joblib.load(target)
        return cls(payload["pipeline"], payload.get("classes"))

    def _probabilities(self, texts: list[str]) -> np.ndarray:
        """Return class probabilities for a batch of cleaned texts."""
        return self.pipeline.predict_proba(texts)

    def score(self, text: str) -> SentimentScore:
        """Score a single message."""
        cleaned = clean_text(text)
        if not cleaned:
            return empty_score()
        return self.score_batch([text]).pipe(_first_row_to_score)

    def score_batch(self, texts: list[str]) -> pd.DataFrame:
        """Score a list of messages in one vectorised call."""
        cleaned = [clean_text(text) for text in texts]
        usable = [i for i, text in enumerate(cleaned) if text]
        frame = pd.DataFrame(
            {
                "positive": 0.0, "negative": 0.0, "neutral": 1.0,
                "compound": 0.0, "label": NEUTRAL, "confidence": 0.0,
            },
            index=range(len(texts)),
        )
        if not usable:
            return frame

        probabilities = self._probabilities([cleaned[i] for i in usable])
        index = {label: position for position, label in enumerate(self.classes)}
        positive = probabilities[:, index[POSITIVE]] if POSITIVE in index else np.zeros(len(usable))
        negative = probabilities[:, index[NEGATIVE]] if NEGATIVE in index else np.zeros(len(usable))
        neutral = probabilities[:, index[NEUTRAL]] if NEUTRAL in index else np.zeros(len(usable))

        frame.loc[usable, "positive"] = positive
        frame.loc[usable, "negative"] = negative
        frame.loc[usable, "neutral"] = neutral
        frame.loc[usable, "compound"] = positive - negative
        frame.loc[usable, "confidence"] = probabilities.max(axis=1)
        frame.loc[usable, "label"] = [self.classes[i] for i in probabilities.argmax(axis=1)]
        return frame


def _first_row_to_score(frame: pd.DataFrame) -> SentimentScore:
    """Convert the first row of a score frame into a :class:`SentimentScore`."""
    row = frame.iloc[0]
    return SentimentScore(
        positive=float(row["positive"]),
        negative=float(row["negative"]),
        neutral=float(row["neutral"]),
        compound=float(row["compound"]),
        label=str(row["label"]),
        confidence=float(row["confidence"]),
    )


# ---------------------------------------------------------------------------
# Optional FinBERT
# ---------------------------------------------------------------------------
class FinBertEngine:
    """Optional transformer engine (ProsusAI/finbert).

    Kept strictly optional: the model is several hundred megabytes, which is
    impractical on free application hosting, and it needs to download weights on
    first use. When it is unavailable the project falls back to the three
    lightweight engines with no loss of functionality.
    """

    name = "finbert"
    display_name = "FinBERT (optional transformer)"
    model_id = "ProsusAI/finbert"

    def __init__(self, batch_size: int = 32) -> None:
        """Load the tokenizer and model, raising if transformers is missing."""
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "FinBERT requires `transformers` and `torch`, which are not "
                "installed. The project runs fully without them."
            ) from exc

        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
        self.model.eval()
        self._label_map = {
            index: label.lower() for index, label in self.model.config.id2label.items()
        }

    @staticmethod
    def is_available() -> bool:
        """Return True when both transformers and torch can be imported."""
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except Exception:  # noqa: BLE001
            return False
        return True

    def score_batch(self, texts: list[str]) -> pd.DataFrame:  # pragma: no cover - optional
        """Score a list of messages with the transformer."""
        import torch

        cleaned = [clean_text(text) for text in texts]
        rows: list[SentimentScore] = []
        for start in range(0, len(cleaned), self.batch_size):
            chunk = cleaned[start : start + self.batch_size]
            encoded = self.tokenizer(
                chunk, padding=True, truncation=True, max_length=96, return_tensors="pt"
            )
            with torch.no_grad():
                logits = self.model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1).numpy()
            for row in probabilities:
                mapping = {self._label_map[i]: float(value) for i, value in enumerate(row)}
                positive = mapping.get(POSITIVE, 0.0)
                negative = mapping.get(NEGATIVE, 0.0)
                neutral = mapping.get(NEUTRAL, 0.0)
                rows.append(
                    SentimentScore(
                        positive=positive, negative=negative, neutral=neutral,
                        compound=positive - negative,
                        label=max(mapping, key=mapping.get),
                        confidence=max(mapping.values()),
                    )
                )
        return scores_to_frame(rows)

    def score(self, text: str) -> SentimentScore:  # pragma: no cover - optional
        """Score a single message."""
        return _first_row_to_score(self.score_batch([text]))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def build_engines(include_trained: bool = True) -> dict[str, object]:
    """Return every engine that can be constructed in this environment."""
    engines: dict[str, object] = {"vader": VaderEngine(), "loughran_mcdonald": LexiconEngine()}
    if include_trained:
        try:
            engines["trained_classifier"] = TrainedModelEngine.load()
        except (FileNotFoundError, Exception) as exc:  # noqa: BLE001
            logger.warning("Trained sentiment model unavailable: %s", exc)
    return engines
