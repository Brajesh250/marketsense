"""Tests for text cleaning and the sentiment engines."""

from __future__ import annotations

import pandas as pd
import pytest

from src.sentiment.base import (
    NEGATIVE,
    NEUTRAL,
    POSITIVE,
    agreement_rate,
    clean_text,
    empty_score,
    label_from_compound,
)
from src.sentiment.engines import FinBertEngine, LexiconEngine, VaderEngine

POSITIVE_TEXTS = [
    "Company reports record profit and raises full-year guidance",
    "Strong revenue growth beats analyst expectations",
    "Shares surge after an excellent quarterly performance",
]
NEGATIVE_TEXTS = [
    "Company warns of significant losses and falling demand",
    "Shares plunge after a disappointing earnings miss",
    "Firm faces a costly lawsuit and declining sales",
]


class TestCleanText:
    """Cleaning must strip noise without destroying meaning."""

    def test_removes_urls(self) -> None:
        assert "http" not in clean_text("Great results http://t.co/abc123 today")

    def test_removes_mentions(self) -> None:
        assert "@" not in clean_text("@analyst says buy now")

    def test_strips_retweet_prefix(self) -> None:
        assert clean_text("RT @user: Earnings beat").startswith("Earnings")

    def test_keeps_cashtag_word(self) -> None:
        cleaned = clean_text("$AAPL reports strong results")
        assert "AAPL" in cleaned and "$" not in cleaned

    def test_drops_cashtag_entirely_when_asked(self) -> None:
        cleaned = clean_text("$AAPL reports strong results", keep_cashtags=False)
        assert "AAPL" not in cleaned

    def test_decodes_html_entities(self) -> None:
        assert "&" in clean_text("Profit &amp; loss statement")
        assert "&amp;" not in clean_text("Profit &amp; loss statement")

    def test_collapses_whitespace(self) -> None:
        assert clean_text("too    many\n\nspaces") == "too many spaces"

    def test_handles_non_string(self) -> None:
        assert clean_text(None) == ""
        assert clean_text(3.14) == ""

    def test_url_only_text_becomes_empty(self) -> None:
        assert clean_text("http://t.co/abc @someone") == ""


class TestLabelMapping:
    """Compound scores must map onto the three-way label consistently."""

    def test_thresholds(self) -> None:
        assert label_from_compound(0.6) == POSITIVE
        assert label_from_compound(0.0) == NEUTRAL
        assert label_from_compound(-0.6) == NEGATIVE

    def test_band_edges_are_inclusive(self) -> None:
        assert label_from_compound(0.05) == POSITIVE
        assert label_from_compound(-0.05) == NEGATIVE

    def test_empty_score_is_neutral(self) -> None:
        score = empty_score()
        assert score.label == NEUTRAL
        assert score.compound == 0.0


class TestVaderEngine:
    """VADER must separate clearly positive from clearly negative finance text."""

    @pytest.fixture(scope="class")
    def engine(self) -> VaderEngine:
        return VaderEngine()

    def test_positive_text_scores_positive(self, engine) -> None:
        for text in POSITIVE_TEXTS:
            assert engine.score(text).compound > 0, text

    def test_negative_text_scores_negative(self, engine) -> None:
        for text in NEGATIVE_TEXTS:
            assert engine.score(text).compound < 0, text

    def test_scores_are_bounded(self, engine) -> None:
        for text in POSITIVE_TEXTS + NEGATIVE_TEXTS:
            assert -1.0 <= engine.score(text).compound <= 1.0

    def test_empty_text_is_neutral(self, engine) -> None:
        assert engine.score("").label == NEUTRAL
        assert engine.score("http://t.co/x").label == NEUTRAL

    def test_batch_matches_single(self, engine) -> None:
        batch = engine.score_batch(POSITIVE_TEXTS)
        assert len(batch) == len(POSITIVE_TEXTS)
        for i, text in enumerate(POSITIVE_TEXTS):
            assert batch.iloc[i]["compound"] == pytest.approx(engine.score(text).compound)

    def test_batch_columns(self, engine) -> None:
        batch = engine.score_batch(["Profits rise"])
        for column in ("positive", "negative", "neutral", "compound", "label", "confidence"):
            assert column in batch.columns


class TestLexiconEngine:
    """The Loughran-McDonald engine must respond to finance vocabulary."""

    @pytest.fixture(scope="class")
    def engine(self) -> LexiconEngine:
        return LexiconEngine()

    def test_negative_finance_words_score_negative(self, engine) -> None:
        score = engine.score("The firm warned of significant losses and a decline in demand")
        assert score.compound < 0
        assert score.label == NEGATIVE

    def test_positive_finance_words_score_positive(self, engine) -> None:
        score = engine.score("Profitability improved and the outlook is favorable with strong gains")
        assert score.compound > 0

    def test_text_without_sentiment_words_is_neutral(self, engine) -> None:
        score = engine.score("The board meeting is scheduled for the third Tuesday")
        assert score.label == NEUTRAL
        assert score.compound == 0.0

    def test_empty_text_is_neutral(self, engine) -> None:
        assert engine.score("").label == NEUTRAL

    def test_batch_length_matches_input(self, engine) -> None:
        assert len(engine.score_batch(POSITIVE_TEXTS + NEGATIVE_TEXTS)) == 6


class TestTrainedEngine:
    """The trained classifier is optional but must behave when present."""

    def test_loads_and_separates_sentiment(self, sentiment_model_available: bool) -> None:
        if not sentiment_model_available:
            pytest.skip("trained sentiment model not built in this checkout")
        from src.sentiment.engines import TrainedModelEngine

        engine = TrainedModelEngine.load()
        positive = engine.score("Operating profit rose to EUR 12 million from EUR 8 million")
        negative = engine.score("Operating loss widened and net sales decreased sharply")
        assert positive.compound > negative.compound
        assert 0.0 <= positive.confidence <= 1.0

    def test_batch_handles_empty_strings(self, sentiment_model_available: bool) -> None:
        if not sentiment_model_available:
            pytest.skip("trained sentiment model not built in this checkout")
        from src.sentiment.engines import TrainedModelEngine

        engine = TrainedModelEngine.load()
        batch = engine.score_batch(["", "Profit rose sharply", "http://t.co/x"])
        assert len(batch) == 3
        assert batch.iloc[0]["label"] == NEUTRAL
        assert batch.iloc[2]["label"] == NEUTRAL


class TestEngineAgreement:
    """Engines should agree on unambiguous text."""

    def test_engines_agree_on_clear_cases(self) -> None:
        vader = VaderEngine().score_batch(NEGATIVE_TEXTS)
        lexicon = LexiconEngine().score_batch(NEGATIVE_TEXTS)
        # Both should lean negative on unambiguously bad news.
        assert vader["compound"].mean() < 0
        assert lexicon["compound"].mean() < 0

    def test_agreement_rate_is_a_fraction(self) -> None:
        left = pd.Series(["positive", "negative", "neutral"])
        right = pd.Series(["positive", "neutral", "neutral"])
        assert agreement_rate(left, right) == pytest.approx(2 / 3)


class TestFinBertOptional:
    """FinBERT must degrade cleanly when its dependencies are absent."""

    def test_availability_check_is_boolean(self) -> None:
        assert isinstance(FinBertEngine.is_available(), bool)

    def test_construction_raises_clearly_when_unavailable(self) -> None:
        if FinBertEngine.is_available():
            pytest.skip("transformers is installed in this environment")
        with pytest.raises(RuntimeError, match="transformers"):
            FinBertEngine()
