"""Volatility."""
import numpy as np
import pandas as pd

from app.modules.module2_market_analysis.exceptions import InsufficientDataError


def annualized_volatility(returns: pd.Series, periods_per_year: int) -> float:
    """Sample standard deviation of periodic returns x sqrt(periods per year).

    Use 252 for daily stock data, 12 for monthly data, 365 for daily crypto.
    Never feed daily returns with a monthly factor (or vice versa).
    """
    r = returns.dropna()
    if len(r) < 2:
        raise InsufficientDataError(
            "At least 2 return observations are needed to compute volatility."
        )
    return float(r.std(ddof=1) * np.sqrt(periods_per_year))