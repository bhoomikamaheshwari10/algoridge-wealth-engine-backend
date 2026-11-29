"""Date and data-cleaning helpers shared by all providers and services."""
from datetime import date
from typing import Dict, Optional, Tuple

import pandas as pd

from app.modules.module2_market_analysis.exceptions import (
    InsufficientDataError,
    InvalidRequestError,
)

# Supported period codes -> number of years (None = all available history)
PERIOD_YEARS = {"1y": 1, "3y": 3, "5y": 5, "10y": 10, "max": None}


def get_start_date(period: str, today: Optional[date] = None) -> Optional[date]:
    """Convert '5y' into a start date. 'max' returns None (no start limit)."""
    key = (period or "").strip().lower()
    if key not in PERIOD_YEARS:
        allowed = ", ".join(PERIOD_YEARS.keys())
        raise InvalidRequestError(
            f"Invalid period '{period}'. Allowed values: {allowed}."
        )
    years = PERIOD_YEARS[key]
    if years is None:
        return None
    today = today or date.today()
    return (pd.Timestamp(today) - pd.DateOffset(years=years)).date()


def clean_series(
    series: pd.Series, allow_non_positive: bool = False
) -> Tuple[pd.Series, Dict[str, int]]:
    """Make a raw series safe for calculations.

    Steps: convert to numbers -> drop missing -> drop zero/negative prices
    (invalid for prices; pass allow_non_positive=True for interest rates)
    -> remove duplicate dates (keep the last) -> sort by date.

    Returns (clean_series, quality_report). Nothing is invented or filled in.
    """
    raw_points = len(series)
    s = pd.to_numeric(series, errors="coerce")
    s.index = pd.to_datetime(s.index)
    if s.index.tz is not None:
        s.index = s.index.tz_localize(None)

    before = len(s)
    s = s.dropna()
    dropped_missing = before - len(s)

    dropped_non_positive = 0
    if not allow_non_positive:
        before = len(s)
        s = s[s > 0]
        dropped_non_positive = before - len(s)

    before = len(s)
    s = s[~s.index.duplicated(keep="last")]
    dropped_duplicates = before - len(s)

    s = s.sort_index()

    if s.empty:
        raise InsufficientDataError("No valid data points remain after cleaning.")

    quality = {
        "raw_points": raw_points,
        "valid_points": len(s),
        "dropped_missing": dropped_missing,
        "dropped_non_positive": dropped_non_positive,
        "dropped_duplicates": dropped_duplicates,
    }
    return s, quality