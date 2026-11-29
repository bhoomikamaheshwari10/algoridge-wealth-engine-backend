from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.modules.module2_market_analysis.calculations.correlation import correlation_matrix
from app.modules.module2_market_analysis.calculations.drawdown import max_drawdown
from app.modules.module2_market_analysis.calculations.normalization import (
    align_series, normalize_to_base,
)
from app.modules.module2_market_analysis.calculations.returns import (
    cagr, periodic_returns, total_return,
)
from app.modules.module2_market_analysis.calculations.risk_metrics import annualized_volatility
from app.modules.module2_market_analysis.exceptions import (
    InsufficientDataError, InvalidRequestError,
)
from app.modules.module2_market_analysis.utils.date_utils import clean_series, get_start_date


def make(values, start="2024-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="D"), dtype=float)


def test_total_return():
    assert total_return(make([100, 110, 121])) == pytest.approx(0.21)


def test_cagr_two_years():
    s = pd.Series([100, 121], index=pd.to_datetime(["2021-01-01", "2023-01-01"]))
    assert cagr(s) == pytest.approx(0.10, abs=0.001)


def test_cagr_none_when_under_one_year():
    s = pd.Series([100, 110], index=pd.to_datetime(["2024-01-01", "2024-06-01"]))
    assert cagr(s) is None


def test_periodic_returns():
    r = periodic_returns(make([100, 110, 99]))
    assert list(r.round(6)) == [0.1, -0.1]


def test_annualized_volatility_monthly():
    r = pd.Series([0.01, -0.01, 0.01, -0.01])
    assert annualized_volatility(r, 12) == pytest.approx(0.04)


def test_volatility_needs_two_returns():
    with pytest.raises(InsufficientDataError):
        annualized_volatility(pd.Series([0.01]), 12)


def test_max_drawdown():
    result = max_drawdown(make([100, 120, 90, 130]))
    assert result["max_drawdown"] == pytest.approx(-0.25)
    assert result["peak_date"] == "2024-01-02"
    assert result["trough_date"] == "2024-01-03"
    assert result["recovery_date"] == "2024-01-04"


def test_max_drawdown_not_recovered():
    result = max_drawdown(make([100, 120, 90, 100]))
    assert result["recovery_date"] is None


def test_normalize_to_base():
    assert list(normalize_to_base(make([50, 60, 75]))) == pytest.approx([100, 120, 150])


def test_correlation_perfect_and_inverse():
    a = pd.Series([0.01, 0.02, -0.01, 0.03, 0.00, 0.015])
    df = pd.DataFrame({"A": a, "B": 2 * a, "C": -a})
    corr, n = correlation_matrix(df, min_overlap=3)
    assert corr.loc["A", "B"] == pytest.approx(1.0)
    assert corr.loc["A", "C"] == pytest.approx(-1.0)
    assert n == 6


def test_correlation_insufficient_overlap():
    a = pd.Series([0.01, 0.02, -0.01, 0.03, 0.00])
    df = pd.DataFrame({"A": a, "B": a * 1.5})
    with pytest.raises(InsufficientDataError):
        correlation_matrix(df)  # default needs 12


def test_align_series_monthly():
    daily = pd.Series(
        np.arange(100, 100 + len(pd.bdate_range("2024-01-01", "2024-06-28")), dtype=float),
        index=pd.bdate_range("2024-01-01", "2024-06-28"),
    )
    monthly = pd.Series(
        [10.0, 11.0, 12.0, 13.0],
        index=pd.to_datetime(["2024-03-31", "2024-04-30", "2024-05-31", "2024-06-30"]),
    )
    df = align_series({"daily": daily, "monthly": monthly}, "monthly")
    assert len(df) == 4
    assert df.index[0] == pd.Timestamp("2024-03-31")


def test_clean_series():
    idx = pd.to_datetime(
        ["2024-01-03", "2024-01-01", "2024-01-02", "2024-01-02", "2024-01-04", "2024-01-05"]
    )
    raw = pd.Series([3, 1, 2, 2.5, -5, np.nan], index=idx)
    clean, q = clean_series(raw)
    assert list(clean) == [1.0, 2.5, 3.0]
    assert q["dropped_missing"] == 1
    assert q["dropped_non_positive"] == 1
    assert q["dropped_duplicates"] == 1


def test_period_to_start_date():
    assert get_start_date("1y", today=date(2026, 11, 27)) == date(2025, 11, 27)
    assert get_start_date("max") is None


def test_invalid_period():
    with pytest.raises(InvalidRequestError):
        get_start_date("2y")