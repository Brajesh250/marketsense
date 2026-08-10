"""Chronological splitting for a multi-ticker news panel.

With many tickers observed on the same session, cutting on row position would
place one trading day in two partitions at once. Every cut here is made on the
sorted list of unique **dates**, so a session belongs to exactly one block and
the blocks are strictly ordered in time.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from config.settings import CV_SPLITS, TRAIN_FRACTION, VALIDATION_FRACTION


@dataclass(frozen=True)
class DateSplit:
    """Train / validation / test partitions cut on calendar dates."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_valid: pd.DataFrame
    y_valid: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    bounds: dict[str, tuple[str, str]]
    test_mask: pd.Series

    @property
    def sizes(self) -> dict[str, int]:
        """Row count of each partition."""
        return {
            "train": len(self.X_train),
            "validation": len(self.X_valid),
            "test": len(self.X_test),
        }

    @property
    def train_plus_validation(self) -> tuple[pd.DataFrame, pd.Series]:
        """Concatenated train+validation set, used for the final refit."""
        return (
            pd.concat([self.X_train, self.X_valid]),
            pd.concat([self.y_train, self.y_valid]),
        )


def split_by_date(
    features: pd.DataFrame,
    target: pd.Series,
    dates: pd.DatetimeIndex,
    train_fraction: float = TRAIN_FRACTION,
    validation_fraction: float = VALIDATION_FRACTION,
) -> DateSplit:
    """Cut a panel into train / validation / test blocks on the date axis.

    Args:
        features: Feature matrix with a positional index.
        target: Aligned labels.
        dates: Session date for every row.
        train_fraction: Share of distinct sessions used for training.
        validation_fraction: Share of distinct sessions used for validation.

    Returns:
        A :class:`DateSplit`.

    Raises:
        ValueError: On misaligned inputs, bad fractions or too few sessions.
    """
    if not (len(features) == len(target) == len(dates)):
        raise ValueError("features, target and dates must have the same length.")
    if train_fraction <= 0 or validation_fraction < 0:
        raise ValueError("fractions must be positive.")
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError("train + validation must leave room for a test set.")

    unique_dates = pd.DatetimeIndex(sorted(pd.unique(dates)))
    if len(unique_dates) < 60:
        raise ValueError(f"Need at least 60 distinct sessions, got {len(unique_dates)}.")

    train_cut = unique_dates[int(len(unique_dates) * train_fraction) - 1]
    valid_cut = unique_dates[
        int(len(unique_dates) * (train_fraction + validation_fraction)) - 1
    ]

    train_mask = dates <= train_cut
    valid_mask = (dates > train_cut) & (dates <= valid_cut)
    test_mask = dates > valid_cut

    def block(mask) -> tuple[pd.DataFrame, pd.Series]:
        sub_features = features.loc[mask].copy()
        sub_target = target.loc[mask].copy()
        block_dates = pd.DatetimeIndex(dates[mask])
        sub_features.index = block_dates
        sub_target.index = block_dates
        order = sub_features.index.argsort(kind="stable")
        return sub_features.iloc[order], sub_target.iloc[order]

    X_train, y_train = block(train_mask)
    X_valid, y_valid = block(valid_mask)
    X_test, y_test = block(test_mask)

    train_start = unique_dates[0]
    valid_start = unique_dates[unique_dates.get_loc(train_cut) + 1]
    test_start = unique_dates[unique_dates.get_loc(valid_cut) + 1]

    return DateSplit(
        X_train=X_train, y_train=y_train,
        X_valid=X_valid, y_valid=y_valid,
        X_test=X_test, y_test=y_test,
        bounds={
            "train": (str(train_start.date()), str(train_cut.date())),
            "validation": (str(valid_start.date()), str(valid_cut.date())),
            "test": (str(test_start.date()), str(unique_dates[-1].date())),
        },
        test_mask=pd.Series(test_mask, index=features.index),
    )


def time_series_cv(n_splits: int = CV_SPLITS) -> TimeSeriesSplit:
    """Return an expanding-window cross-validator."""
    return TimeSeriesSplit(n_splits=n_splits)


def assert_no_overlap(split: DateSplit) -> None:
    """Raise if any session appears in more than one partition.

    Raises:
        AssertionError: If the partitions are not strictly ordered in time.
    """
    blocks = [
        ("train", split.X_train),
        ("validation", split.X_valid),
        ("test", split.X_test),
    ]
    populated = [(name, frame) for name, frame in blocks if not frame.empty]

    for name, frame in populated:
        if not frame.index.is_monotonic_increasing:
            raise AssertionError(f"{name} partition is not sorted ascending.")

    for (earlier_name, earlier), (later_name, later) in zip(populated, populated[1:]):
        if earlier.index[-1] >= later.index[0]:
            raise AssertionError(
                f"{earlier_name} ends {earlier.index[-1].date()}, which is not "
                f"strictly before {later_name} starting {later.index[0].date()}."
            )
