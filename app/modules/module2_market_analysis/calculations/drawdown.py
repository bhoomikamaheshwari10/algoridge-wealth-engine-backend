"""Maximum drawdown."""
from typing import Optional

import pandas as pd

from app.modules.module2_market_analysis.calculations.returns import (
    require_valid_prices,
)


def drawdown_series(prices: pd.Series) -> pd.Series:
    """For every date: how far below the highest value so far (<= 0)."""
    require_valid_prices(prices)
    running_peak = prices.cummax()
    return prices / running_peak - 1


def max_drawdown(prices: pd.Series) -> dict:
    """Worst peak-to-trough fall.

    Returns the depth (negative fraction), the peak date, the trough date and
    the recovery date (None if the old peak was never regained).
    """
    dd = drawdown_series(prices)
    trough_date = dd.idxmin()
    peak_date = prices.loc[:trough_date].idxmax()
    peak_value = prices.loc[peak_date]

    after = prices.loc[trough_date:]
    recovered = after[after >= peak_value]
    recovery_date: Optional[pd.Timestamp] = recovered.index[0] if len(recovered) else None

    return {
        "max_drawdown": float(dd.min()),
        "peak_date": peak_date.date().isoformat(),
        "trough_date": trough_date.date().isoformat(),
        "recovery_date": recovery_date.date().isoformat() if recovery_date is not None else None,
    }