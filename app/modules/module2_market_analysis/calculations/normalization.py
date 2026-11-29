"""Normalising and aligning series so different investments can be compared."""
from typing import Dict

import pandas as pd

from app.modules.module2_market_analysis.calculations.returns import (
    require_valid_prices,
)
from app.modules.module2_market_analysis.exceptions import (
    InsufficientDataError,
    InvalidRequestError,
)

# pandas resample codes for each supported frequency
RESAMPLE_RULES = {"daily": None, "weekly": "W-FRI", "monthly": "ME"}


def normalize_to_base(prices: pd.Series, base: float = 100.0) -> pd.Series:
    """Rescale so the first value equals `base` (default 100).

    This lets a Rs 3,500 stock and a Rs 45 NAV share one chart.
    """
    require_valid_prices(prices)
    return prices / prices.iloc[0] * base


def align_series(series_map: Dict[str, pd.Series], frequency: str) -> pd.DataFrame:
    """Put several series on one common frequency and common dates.

    1. Convert each series to the chosen frequency (last value in each period).
    2. Keep only dates where EVERY series has a value (inner join).
    Because of step 2 the table starts at the LATEST first-date of all series,
    so everything is compared over the same window.
    """
    key = (frequency or "").strip().lower()
    if key not in RESAMPLE_RULES:
        raise InvalidRequestError(
            f"Unsupported frequency '{frequency}'. Allowed: {', '.join(RESAMPLE_RULES)}."
        )
    if len(series_map) < 2:
        raise InvalidRequestError("At least 2 series are needed to align.")

    rule = RESAMPLE_RULES[key]
    resampled = {}
    for name, s in series_map.items():
        resampled[name] = s if rule is None else s.resample(rule).last()

    df = pd.DataFrame(resampled).dropna(how="any")
    if len(df) < 2:
        raise InsufficientDataError(
            "The selected investments have fewer than 2 overlapping dates."
        )
    return df