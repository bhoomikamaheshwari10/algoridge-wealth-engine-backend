
import pandas as pd
import pytest

from app.modules.module6_adaptive_stress_lab.services.cvar_service import (
    calculate_cvar,
)


def make_returns():
    # 100 observations with a few significant negative returns.
    values = [-0.01] * 95 + [-0.05, -0.06, -0.07, -0.08, -0.10]
    return pd.Series(values)


def test_calculates_95_percent_cvar():
    result = calculate_cvar(make_returns(), 0.95)

    assert result.confidence_level == pytest.approx(0.95)
    assert result.value_at_risk_pct == pytest.approx(5.0)
    assert result.conditional_value_at_risk_pct == pytest.approx(7.2)
    assert result.observations == 100
    assert result.tail_observations == 5


def test_calculates_99_percent_cvar():
    result = calculate_cvar(make_returns(), 0.99)

    assert result.value_at_risk_pct == pytest.approx(10.0)
    assert result.conditional_value_at_risk_pct == pytest.approx(10.0)
    assert result.tail_observations == 1


def test_cvar_supports_positive_and_negative_returns():
    returns = pd.Series(
        [0.02, 0.01, -0.01, -0.02, -0.03] * 4
    )

    result = calculate_cvar(returns, 0.95)

    assert result.value_at_risk_pct > 0
    assert result.conditional_value_at_risk_pct >= (
        result.value_at_risk_pct
    )


@pytest.mark.parametrize(
    "confidence",
    [0, 1, -0.1, 1.1, float("nan"), float("inf"), True],
)
def test_invalid_confidence_level_is_rejected(confidence):
    with pytest.raises(ValueError, match="Confidence level"):
        calculate_cvar(make_returns(), confidence)


def test_insufficient_observations_are_rejected():
    with pytest.raises(ValueError, match="At least 20"):
        calculate_cvar(pd.Series([-0.01] * 10))


def test_non_series_input_is_rejected():
    with pytest.raises(ValueError, match="pandas Series"):
        calculate_cvar([-0.01] * 30)


def test_non_finite_returns_are_rejected():
    returns = pd.Series([-0.01] * 25 + [float("inf")])

    with pytest.raises(ValueError, match="non-finite"):
        calculate_cvar(returns)


def test_returns_below_negative_100_percent_are_rejected():
    returns = pd.Series([-0.01] * 25 + [-1.1])

    with pytest.raises(ValueError, match="below -100%"):
        calculate_cvar(returns)


def test_missing_returns_are_dropped():
    returns = pd.Series([-0.02] * 20 + [float("nan")] * 5)

    result = calculate_cvar(returns)

    assert result.observations == 20
