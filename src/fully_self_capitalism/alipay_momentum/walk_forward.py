"""Deterministic expanding-window validation and non-overlapping outer tests."""

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class WalkForwardWindow:
    window_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def build_walk_forward_windows(
    dates: Iterable[pd.Timestamp],
    *,
    initial_train_days: int = 756,
    validation_days: int = 252,
    test_days: int = 252,
) -> tuple[WalkForwardWindow, ...]:
    """Build expanding training and trailing validation before each outer test."""
    index = pd.DatetimeIndex(dates).drop_duplicates().sort_values()
    for value in (initial_train_days, validation_days, test_days):
        if value <= 0:
            raise ValueError("walk-forward lengths must be positive")
    first_test = initial_train_days + validation_days
    windows = []
    window_id = 0
    for test_start_position in range(first_test, len(index), test_days):
        test_end_position = min(test_start_position + test_days - 1, len(index) - 1)
        validation_start_position = test_start_position - validation_days
        validation_end_position = test_start_position - 1
        train_end_position = validation_start_position - 1
        if train_end_position < 0:
            continue
        windows.append(
            WalkForwardWindow(
                window_id=window_id,
                train_start=index[0],
                train_end=index[train_end_position],
                validation_start=index[validation_start_position],
                validation_end=index[validation_end_position],
                test_start=index[test_start_position],
                test_end=index[test_end_position],
            )
        )
        window_id += 1
    if not windows:
        raise ValueError("history is too short for one walk-forward window")
    return tuple(windows)
