"""Total return, CAGR and periodic returns.

All results are FRACTIONS: 0.25 means +25%.
"""
from typing import Optional

import pandas as pd

from app.modules.module2_market_analysis.exceptions import (
    InsufficientDataError,
    InvalidRequestError,
)

# Annualisation assumptions (periods in one year)
PERIODS_PER_YEAR = {"daily": 252, "weekly": 52, "monthly": 12}
DAYS_PER_YEAR = 365.25


def get_periods_per_year(frequency: str) -> int:
    key = (frequency or "").strip().lower()
    if key not in PERIODS_PER_YEAR:
        allowed = ", ".join(PERIODS_PER_YEAR.keys())
        raise InvalidRequestError(
            f"Unsupported frequency '{frequency}'. Allowed: {allowed}."
        )
    return PERIODS_PER_YEAR[key]


def require_valid_prices(prices: pd.Series, min_points: int = 2) -> None:
    """Shared safety check used by the calculation functions."""
    if not isinstance(prices, pd.Series):
        raise InvalidRequestError("Prices must be a pandas Series.")
    if len(prices) < min_points:
        raise InsufficientDataError(
            f"At least {min_points} data points are required; got {len(prices)}."
        )
    if (prices <= 0).any():
        raise InvalidRequestError(
            "Prices must be positive for return calculations."
        )


def total_return(prices: pd.Series) -> float:
    """(last / first) - 1.  Example: 100 -> 121 gives 0.21 (21%)."""
    require_valid_prices(prices)
    return float(prices.iloc[-1] / prices.iloc[0] - 1)


def cagr(prices: pd.Series, min_years: float = 1.0) -> Optional[float]:
    """Compound Annual Growth Rate = (last/first) ** (1/years) - 1.

    Years are measured with real calendar dates (days / 365.25).
    Returns None when the history is shorter than `min_years`, because
    annualising a few months of data is misleading.
    """
    require_valid_prices(prices)
    days = (prices.index[-1] - prices.index[0]).days
    years = days / DAYS_PER_YEAR
    if years <= 0:
        raise InsufficientDataError("History must span more than one day.")
    if years < min_years:
        return None
    return float((prices.iloc[-1] / prices.iloc[0]) ** (1 / years) - 1)


def periodic_returns(prices: pd.Series) -> pd.Series:
    """Simple return for each period: price_t / price_(t-1) - 1."""
    require_valid_prices(prices)
    return prices.pct_change().dropna()