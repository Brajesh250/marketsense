"""Tests for news aggregation, market features, splitting and the experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    bootstrap_auc_difference,
    compute_metrics,
    confusion,
    majority_class_baseline,
)
from src.evaluation.reaction import (
    contemporaneous_vs_forward,
    returns_by_sentiment,
    sentiment_bucket,
    sentiment_spread_test,
)
from src.features.market_features import (
    build_equal_weight_index,
    build_forward_returns,
    build_market_features,
    relative_strength_index,
)
from src.features.news_features import (
    add_temporal_features,
    aggregate_daily,
    classify_sentiment,
    filter_sparse_days,
)
from src.models.registry import available_models, build_model, get_model_spec
from src.models.splits import assert_no_overlap, split_by_date


def _scored_messages(n_days: int = 40, tickers: tuple[str, ...] = ("AAA", "BBB")) -> pd.DataFrame:
    """Build a synthetic scored-message frame for aggregation tests."""
    rng = np.random.default_rng(11)
    sessions = pd.bdate_range("2020-01-02", periods=n_days)
    rows = []
    for ticker in tickers:
        for session in sessions:
            for _ in range(rng.integers(3, 9)):
                compound = float(rng.normal(0.1, 0.4))
                rows.append(
                    {
                        "ticker": ticker,
                        "session_date": session,
                        "compound": compound,
                        "model_compound": compound + float(rng.normal(0, 0.05)),
                        "model_label": "positive" if compound > 0 else "negative",
                        "lexicon_compound": compound * 0.5,
                    }
                )
    return pd.DataFrame(rows)


class TestNewsAggregation:
    """Daily aggregation must be complete, consistent and correctly scoped."""

    @pytest.fixture(scope="class")
    def daily(self) -> pd.DataFrame:
        return aggregate_daily(_scored_messages())

    def test_one_row_per_ticker_session(self, daily) -> None:
        assert not daily.duplicated(subset=["ticker", "session_date"]).any()

    def test_counts_sum_to_headline_count(self, daily) -> None:
        parts = (
            daily["positive_headline_count"]
            + daily["neutral_headline_count"]
            + daily["negative_headline_count"]
        )
        pd.testing.assert_series_equal(
            parts, daily["headline_count"], check_names=False, check_dtype=False
        )

    def test_shares_sum_to_one(self, daily) -> None:
        total = daily["positive_share"] + daily["neutral_share"] + daily["negative_share"]
        assert np.allclose(total.dropna(), 1.0)

    def test_extremes_bracket_the_mean(self, daily) -> None:
        assert (daily["max_negative_sentiment"] <= daily["mean_sentiment"]).all()
        assert (daily["max_positive_sentiment"] >= daily["mean_sentiment"]).all()

    def test_net_sentiment_definition(self, daily) -> None:
        expected = daily["positive_share"] - daily["negative_share"]
        pd.testing.assert_series_equal(
            daily["net_sentiment"], expected, check_names=False
        )

    def test_missing_columns_raise(self) -> None:
        with pytest.raises(ValueError, match="missing columns"):
            aggregate_daily(pd.DataFrame({"ticker": ["A"], "compound": [0.1]}))

    def test_classify_sentiment_buckets(self) -> None:
        values = pd.Series([-0.5, 0.0, 0.5])
        assert list(classify_sentiment(values)) == ["negative", "neutral", "positive"]


class TestTemporalNewsFeatures:
    """Momentum features must be trailing, and computed within each ticker."""

    def test_features_are_added_without_nulls(self) -> None:
        frame = add_temporal_features(aggregate_daily(_scored_messages()))
        for column in ("sentiment_momentum_3d", "sentiment_change", "abnormal_news_volume"):
            assert column in frame.columns
            assert frame[column].notna().all()

    def test_momentum_does_not_cross_tickers(self) -> None:
        frame = add_temporal_features(aggregate_daily(_scored_messages()))
        first_rows = frame.groupby("ticker").head(1)
        # The first session of each ticker has no prior day, so change is zero.
        assert (first_rows["sentiment_change"] == 0.0).all()

    def test_momentum_uses_only_past_values(self) -> None:
        """Truncating the future must not change any earlier momentum value."""
        daily = aggregate_daily(_scored_messages(n_days=40))
        full = add_temporal_features(daily)
        truncated = add_temporal_features(
            daily.loc[daily["session_date"] <= daily["session_date"].unique()[25]]
        )
        merged = full.merge(
            truncated, on=["ticker", "session_date"], suffixes=("_full", "_trunc")
        )
        np.testing.assert_allclose(
            merged["sentiment_momentum_3d_full"].to_numpy(),
            merged["sentiment_momentum_3d_trunc"].to_numpy(),
            rtol=1e-10,
        )

    def test_sparse_days_are_dropped(self) -> None:
        daily = aggregate_daily(_scored_messages())
        filtered = filter_sparse_days(daily, min_messages=6)
        assert (filtered["headline_count"] >= 6).all()
        assert len(filtered) <= len(daily)


class TestMarketFeatures:
    """Price features must be causal and forward returns correctly shifted."""

    def test_rsi_is_bounded(self, synthetic_prices) -> None:
        rsi = relative_strength_index(synthetic_prices["close"]).dropna()
        assert rsi.between(0, 100).all()

    def test_features_are_causal(self, synthetic_prices) -> None:
        full = build_market_features(synthetic_prices)
        truncated = build_market_features(synthetic_prices.iloc[:300])
        common = truncated.index
        left = full.loc[common].dropna()
        right = truncated.loc[common].dropna()
        shared = left.index.intersection(right.index)
        assert len(shared) > 100
        np.testing.assert_allclose(
            left.loc[shared].to_numpy(), right.loc[shared].to_numpy(), rtol=1e-9, atol=1e-11
        )

    def test_forward_returns_look_ahead_exactly_one_session(self, synthetic_prices) -> None:
        forward = build_forward_returns(synthetic_prices, horizons=(1,))
        close = synthetic_prices["close"]
        expected = close.shift(-1) / close - 1.0
        pd.testing.assert_series_equal(
            forward["forward_return_1d"], expected, check_names=False
        )

    def test_final_row_has_no_forward_return(self, synthetic_prices) -> None:
        forward = build_forward_returns(synthetic_prices, horizons=(1, 5))
        assert pd.isna(forward["forward_return_1d"].iloc[-1])
        assert forward["forward_return_5d"].iloc[-5:].isna().all()

    def test_equal_weight_index_averages_constituents(self, synthetic_prices) -> None:
        frames = {"AAA": synthetic_prices, "BBB": synthetic_prices * 2}
        index = build_equal_weight_index(frames)
        # Scaling every price by a constant leaves returns unchanged.
        expected = synthetic_prices["close"].pct_change()
        np.testing.assert_allclose(
            index.dropna().to_numpy(), expected.dropna().to_numpy(), rtol=1e-9
        )


class TestSplitting:
    """The panel split must cut on dates, never on row position."""

    @pytest.fixture(scope="class")
    def panel(self):
        dates = pd.DatetimeIndex(np.repeat(pd.bdate_range("2020-01-01", periods=250), 5))
        features = pd.DataFrame(
            {
                "a": np.linspace(-1, 1, len(dates)),
                "b": np.arange(len(dates), dtype=float),
            }
        )
        target = pd.Series((np.arange(len(dates)) % 2).astype(int))
        return features, target, dates

    def test_no_session_appears_twice(self, panel) -> None:
        features, target, dates = panel
        split = split_by_date(features, target, dates)
        assert_no_overlap(split)
        train = set(split.X_train.index.unique())
        valid = set(split.X_valid.index.unique())
        test = set(split.X_test.index.unique())
        assert not train & valid
        assert not valid & test
        assert not train & test

    def test_blocks_are_time_ordered(self, panel) -> None:
        features, target, dates = panel
        split = split_by_date(features, target, dates)
        assert max(split.X_train.index) < min(split.X_valid.index)
        assert max(split.X_valid.index) < min(split.X_test.index)

    def test_all_rows_are_retained(self, panel) -> None:
        features, target, dates = panel
        split = split_by_date(features, target, dates)
        assert sum(split.sizes.values()) == len(features)

    def test_misaligned_lengths_raise(self, panel) -> None:
        features, target, dates = panel
        with pytest.raises(ValueError, match="same length"):
            split_by_date(features, target.iloc[:-3], dates)

    def test_too_few_sessions_raise(self) -> None:
        dates = pd.DatetimeIndex(pd.bdate_range("2020-01-01", periods=10))
        features = pd.DataFrame({"a": np.arange(10, dtype=float)})
        target = pd.Series(np.zeros(10, dtype=int))
        with pytest.raises(ValueError, match="distinct sessions"):
            split_by_date(features, target, dates)

    def test_bad_fractions_raise(self, panel) -> None:
        features, target, dates = panel
        with pytest.raises(ValueError, match="room for a test set"):
            split_by_date(features, target, dates, train_fraction=0.9, validation_fraction=0.15)


class TestMetrics:
    """Metric helpers and the paired bootstrap must behave at the edges."""

    def test_perfect_prediction(self) -> None:
        y = pd.Series([0, 1, 0, 1])
        metrics = compute_metrics(y, y, y.astype(float))
        assert metrics.accuracy == pytest.approx(1.0)
        assert metrics.roc_auc == pytest.approx(1.0)

    def test_roc_auc_none_for_single_class(self) -> None:
        y = pd.Series([1, 1, 1])
        assert compute_metrics(y, y, pd.Series([0.6, 0.7, 0.8])).roc_auc is None

    def test_confusion_totals(self) -> None:
        matrix = confusion(pd.Series([0, 1, 1, 0]), pd.Series([0, 1, 0, 0]))
        assert matrix.sum() == 4

    def test_majority_baseline_uses_training_mode(self) -> None:
        y_train = pd.Series([1] * 80 + [0] * 20)
        y_test = pd.Series([1, 0, 1, 1])
        metrics = majority_class_baseline(y_train, y_test)
        assert metrics.accuracy == pytest.approx(0.75)

    def test_bootstrap_detects_a_real_difference(self) -> None:
        rng = np.random.default_rng(4)
        y = rng.integers(0, 2, 800)
        strong = y + rng.normal(0, 0.55, 800)       # informative
        weak = rng.normal(0, 1.0, 800)              # pure noise
        result = bootstrap_auc_difference(y, strong, weak, n_resamples=300)
        assert result["observed_difference"] > 0
        assert result["ci_lower_2.5pct"] > 0
        assert result["share_positive"] > 0.95

    def test_bootstrap_of_identical_models_straddles_zero(self) -> None:
        rng = np.random.default_rng(5)
        y = rng.integers(0, 2, 500)
        proba = rng.normal(0, 1, 500)
        result = bootstrap_auc_difference(y, proba, proba, n_resamples=200)
        assert result["observed_difference"] == pytest.approx(0.0)
        assert result["ci_lower_2.5pct"] <= 0 <= result["ci_upper_97.5pct"]

    def test_bootstrap_with_zero_resamples_is_safe(self) -> None:
        rng = np.random.default_rng(6)
        y = rng.integers(0, 2, 100)
        result = bootstrap_auc_difference(y, rng.normal(size=100), rng.normal(size=100),
                                          n_resamples=0)
        assert result["n_resamples"] == 0
        assert np.isnan(result["ci_lower_2.5pct"])


class TestRegistry:
    """The model zoo must be constructible and self-describing."""

    def test_core_models_present(self) -> None:
        specs = available_models()
        for key in ("logistic_regression", "random_forest", "gradient_boosting"):
            assert key in specs

    def test_every_spec_builds(self) -> None:
        for key in available_models():
            assert hasattr(build_model(key), "fit")

    def test_unknown_key_raises(self) -> None:
        with pytest.raises(KeyError):
            get_model_spec("nope")


class TestReactionAnalytics:
    """Descriptive analytics must be well-formed on a synthetic panel."""

    @pytest.fixture(scope="class")
    def panel(self) -> pd.DataFrame:
        rng = np.random.default_rng(21)
        n = 900
        sentiment = rng.normal(0.1, 0.35, n)
        return pd.DataFrame(
            {
                "ticker": rng.choice(["AAA", "BBB", "CCC"], n),
                "session_date": rng.choice(pd.bdate_range("2020-01-01", periods=200), n),
                "mean_sentiment": sentiment,
                "headline_count": rng.integers(3, 30, n),
                "same_day_return": sentiment * 0.01 + rng.normal(0, 0.015, n),
                "forward_return_1d": rng.normal(0, 0.015, n),
                "forward_return_2d": rng.normal(0, 0.02, n),
                "forward_return_5d": rng.normal(0, 0.03, n),
                "abnormal_news_volume": rng.lognormal(0, 0.3, n),
                "volatility_20d": rng.lognormal(-4, 0.3, n),
            }
        )

    def test_buckets_cover_the_range(self, panel) -> None:
        buckets = sentiment_bucket(panel["mean_sentiment"])
        assert set(buckets.unique()) <= {"Positive", "Neutral", "Negative"}

    def test_returns_by_sentiment_totals(self, panel) -> None:
        table = returns_by_sentiment(panel)
        assert table["observations"].sum() == len(panel)

    def test_contemporaneous_link_is_detected(self, panel) -> None:
        """The fixture builds sentiment into the same-day return only."""
        comparison = contemporaneous_vs_forward(panel)
        same_day = comparison.loc[comparison["column"] == "same_day_return"].iloc[0]
        next_day = comparison.loc[comparison["column"] == "forward_return_1d"].iloc[0]
        assert same_day["pearson_r"] > next_day["pearson_r"]
        assert same_day["significant_at_5pct"]

    def test_spread_test_reports_status(self, panel) -> None:
        result = sentiment_spread_test(panel)
        assert result["status"] in {"ok", "insufficient_data"}
        if result["status"] == "ok":
            assert isinstance(result["significant_at_5pct"], bool)

    def test_spread_test_handles_tiny_groups(self) -> None:
        tiny = pd.DataFrame(
            {"mean_sentiment": [0.9, -0.9], "forward_return_1d": [0.01, -0.01]}
        )
        assert sentiment_spread_test(tiny)["status"] == "insufficient_data"


class TestSnapshotIntegration:
    """Checks that run only when the bundled snapshot is present."""

    def test_dataset_joins_cleanly(self, snapshot_available: bool) -> None:
        if not snapshot_available:
            pytest.skip("bundled snapshot not present in this checkout")
        from src.features.dataset import build_dataset

        dataset = build_dataset(horizon=1)
        assert len(dataset) > 1000
        assert dataset.market_features and dataset.sentiment_features
        assert not set(dataset.market_features) & set(dataset.sentiment_features)

        combined = dataset.features(("market", "sentiment"))
        assert np.isfinite(combined.to_numpy()).all()
        assert len(combined) == len(dataset.target)

    def test_target_matches_forward_return_sign(self, snapshot_available: bool) -> None:
        if not snapshot_available:
            pytest.skip("bundled snapshot not present in this checkout")
        from src.features.dataset import build_dataset

        dataset = build_dataset(horizon=1)
        expected = (dataset.frame["forward_return_1d"] > 0).astype(int)
        pd.testing.assert_series_equal(dataset.target, expected, check_names=False)

    def test_no_feature_perfectly_predicts_the_target(self, snapshot_available: bool) -> None:
        """A near-perfect correlation would mean a future value leaked in."""
        if not snapshot_available:
            pytest.skip("bundled snapshot not present in this checkout")
        from src.features.dataset import build_dataset

        dataset = build_dataset(horizon=1)
        combined = dataset.features(("market", "sentiment"))
        correlations = combined.corrwith(dataset.target.astype(float)).abs()
        assert correlations.max() < 0.30, (
            f"'{correlations.idxmax()}' correlates {correlations.max():.3f} with the "
            "target, which suggests leakage."
        )

    def test_news_sessions_never_precede_the_price_window(self, snapshot_available: bool) -> None:
        if not snapshot_available:
            pytest.skip("bundled snapshot not present in this checkout")
        from src.data.loaders import load_news_daily, load_prices

        news = load_news_daily()
        prices = load_prices()
        assert news["session_date"].min() >= prices["session_date"].min()
        assert news["session_date"].max() <= prices["session_date"].max()
