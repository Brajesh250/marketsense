"""Tests for timestamp-to-trading-session alignment.

These are the leakage tests for this project. If a message published after the
closing bell is attributed to that session, the model is handed information the
market had not yet seen when the price was set.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.alignment import (
    align_to_sessions,
    assign_trading_sessions,
    effective_session_date,
    to_exchange_time,
)


class TestTimezoneConversion:
    """UTC timestamps must land in exchange local time, honouring DST."""

    def test_converts_to_new_york(self) -> None:
        stamps = pd.Series(pd.to_datetime(["2020-03-02 14:30:00+00:00"], utc=True))
        local = to_exchange_time(stamps)
        assert local.iloc[0].hour == 9
        assert local.iloc[0].minute == 30

    def test_handles_daylight_saving_shift(self) -> None:
        # 2020-01-15 is EST (UTC-5); 2020-07-15 is EDT (UTC-4).
        stamps = pd.Series(
            pd.to_datetime(
                ["2020-01-15 18:00:00+00:00", "2020-07-15 18:00:00+00:00"], utc=True
            )
        )
        local = to_exchange_time(stamps)
        assert local.iloc[0].hour == 13   # EST
        assert local.iloc[1].hour == 14   # EDT


class TestEffectiveSessionDate:
    """Post-close messages must roll to the next calendar day."""

    def test_before_close_keeps_same_day(self) -> None:
        stamps = pd.Series(pd.to_datetime(["2020-03-02 14:30:00+00:00"], utc=True))
        result = effective_session_date(to_exchange_time(stamps))
        assert result.iloc[0] == pd.Timestamp("2020-03-02")

    def test_after_close_rolls_forward(self) -> None:
        # 22:15 UTC = 17:15 EST, after the 16:00 close.
        stamps = pd.Series(pd.to_datetime(["2020-03-02 22:15:00+00:00"], utc=True))
        result = effective_session_date(to_exchange_time(stamps))
        assert result.iloc[0] == pd.Timestamp("2020-03-03")

    def test_exactly_at_close_rolls_forward(self) -> None:
        # 21:00 UTC = 16:00 EST exactly; the bell has rung.
        stamps = pd.Series(pd.to_datetime(["2020-03-02 21:00:00+00:00"], utc=True))
        result = effective_session_date(to_exchange_time(stamps))
        assert result.iloc[0] == pd.Timestamp("2020-03-03")

    def test_one_minute_before_close_stays(self) -> None:
        stamps = pd.Series(pd.to_datetime(["2020-03-02 20:59:00+00:00"], utc=True))
        result = effective_session_date(to_exchange_time(stamps))
        assert result.iloc[0] == pd.Timestamp("2020-03-02")


class TestSessionRolling:
    """Candidate dates must roll forward over non-trading days."""

    def test_weekend_rolls_to_monday(self, trading_sessions) -> None:
        candidates = pd.Series([pd.Timestamp("2020-03-07")])  # Saturday
        result = align_to_sessions(candidates, trading_sessions)
        assert result.iloc[0] == pd.Timestamp("2020-03-09")   # Monday

    def test_trading_day_is_unchanged(self, trading_sessions) -> None:
        candidates = pd.Series([pd.Timestamp("2020-03-04")])
        result = align_to_sessions(candidates, trading_sessions)
        assert result.iloc[0] == pd.Timestamp("2020-03-04")

    def test_missing_session_rolls_forward(self) -> None:
        """A holiday gap in the calendar must be skipped, not filled."""
        sessions = pd.DatetimeIndex(["2020-03-02", "2020-03-03", "2020-03-05"])
        candidates = pd.Series([pd.Timestamp("2020-03-04")])
        result = align_to_sessions(candidates, sessions)
        assert result.iloc[0] == pd.Timestamp("2020-03-05")

    def test_after_last_session_is_dropped(self, trading_sessions) -> None:
        candidates = pd.Series([pd.Timestamp("2021-01-01")])
        result = align_to_sessions(candidates, trading_sessions)
        assert pd.isna(result.iloc[0])

    def test_empty_calendar_returns_nat(self) -> None:
        result = align_to_sessions(
            pd.Series([pd.Timestamp("2020-03-04")]), pd.DatetimeIndex([])
        )
        assert pd.isna(result.iloc[0])


class TestFullPipeline:
    """The combined alignment must never attribute news to a past session."""

    def test_sessions_are_never_before_publication(
        self, synthetic_messages, trading_sessions
    ) -> None:
        result = assign_trading_sessions(
            synthetic_messages["created_at"], trading_sessions
        )
        for _, row in result.dropna(subset=["session_date"]).iterrows():
            publication_date = row["local_time"].tz_localize(None).normalize()
            assert row["session_date"] >= publication_date, (
                "a message was attributed to a session before it was published"
            )

    def test_post_close_never_lands_on_publication_day(
        self, synthetic_messages, trading_sessions
    ) -> None:
        result = assign_trading_sessions(
            synthetic_messages["created_at"], trading_sessions
        )
        after_close = result.loc[result["after_close"]].dropna(subset=["session_date"])
        assert not after_close.empty
        for _, row in after_close.iterrows():
            publication_date = row["local_time"].tz_localize(None).normalize()
            assert row["session_date"] > publication_date

    def test_expected_sessions_for_fixture(
        self, synthetic_messages, trading_sessions
    ) -> None:
        result = assign_trading_sessions(
            synthetic_messages["created_at"], trading_sessions
        )
        expected = [
            pd.Timestamp("2020-03-02"),  # 09:30 ET Monday
            pd.Timestamp("2020-03-02"),  # 15:00 ET Monday
            pd.Timestamp("2020-03-03"),  # 17:15 ET Monday, after close
            pd.Timestamp("2020-03-09"),  # 18:45 ET Friday, after close, over the weekend
            pd.Timestamp("2020-03-09"),  # Saturday
        ]
        assert list(result["session_date"]) == expected

    def test_flags_after_close_correctly(self, synthetic_messages, trading_sessions) -> None:
        result = assign_trading_sessions(
            synthetic_messages["created_at"], trading_sessions
        )
        assert list(result["after_close"]) == [False, False, True, True, False]
