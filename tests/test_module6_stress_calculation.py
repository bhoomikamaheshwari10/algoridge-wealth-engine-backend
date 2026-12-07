
import pandas as pd
import pytest

from app.modules.module6_adaptive_stress_lab.services.historical_data_service import (
    HistoricalScenarioData,
)
from app.modules.module6_adaptive_stress_lab.services.stress_calculation_service import (
    calculate_historical_portfolio_stress,
)


def make_data():
    dates = pd.to_datetime([
        "2020-01-02",
        "2020-01-03",
        "2020-01-04",
    ])

    returns = pd.DataFrame(
        {
            "stock:TCS.NS": [-0.10, 0.05, -0.05],
            "stock:INFY.NS": [-0.20, 0.10, -0.10],
        },
        index=dates,
    )

    prices = pd.DataFrame(
        {
            "stock:TCS.NS": [100, 90, 94.5],
            "stock:INFY.NS": [200, 160, 176],
        },
        index=dates,
    )

    return HistoricalScenarioData(
        scenario_id="test_crisis",
        prices=prices,
        returns=returns,
        included_assets=[
            {"id": "stock:TCS.NS"},
            {"id": "stock:INFY.NS"},
        ],
        unavailable_assets=[],
        notes=[],
    )


def make_holdings():
    return [
        {
            "id": "stock:TCS.NS",
            "name": "TCS",
            "weight_pct": 60.0,
        },
        {
            "id": "stock:INFY.NS",
            "name": "Infosys",
            "weight_pct": 40.0,
        },
    ]


def test_calculates_historical_portfolio_returns():
    result = calculate_historical_portfolio_stress(
        make_data(),
        make_holdings(),
        initial_portfolio_value=100_000,
    )

    expected_returns = pd.Series(
        [-0.14, 0.07, -0.07],
        index=make_data().returns.index,
    )

    pd.testing.assert_series_equal(
        result.portfolio_returns,
        expected_returns,
    )

    expected_ending = 100_000 * 0.86 * 1.07 * 0.93

    assert result.ending_portfolio_value == pytest.approx(expected_ending)
    assert result.total_profit_loss == pytest.approx(
        expected_ending - 100_000
    )



def test_holding_contributions_are_calculated():
    result = calculate_historical_portfolio_stress(
        make_data(),
        make_holdings(),
    )

    assert len(result.holding_contributions) == 2

    tcs = next(
        item for item in result.holding_contributions
        if item["asset_id"] == "stock:TCS.NS"
    )

    assert tcs["weight_pct"] == pytest.approx(60.0)

    expected_tcs_contribution = 100_000 * 0.60 * (
        -0.10
        + 0.86 * 0.05
        + (0.86 * 1.07) * -0.05
    )

    assert tcs["profit_loss"] == pytest.approx(
        expected_tcs_contribution
    )


def test_holding_contributions_reconcile_with_portfolio_profit_loss():
    result = calculate_historical_portfolio_stress(
        make_data(),
        make_holdings(),
        initial_portfolio_value=100_000,
    )

    total_contributions = sum(
        item["profit_loss"]
        for item in result.holding_contributions
    )

    assert total_contributions == pytest.approx(
        result.total_profit_loss
    )



def test_missing_historical_holding_is_rejected():
    data = make_data()
    data.included_assets = [
        {"id": "stock:TCS.NS"},
    ]

    with pytest.raises(ValueError, match="complete portfolio"):
        calculate_historical_portfolio_stress(
            data,
            make_holdings(),
        )


def test_unavailable_historical_assets_are_rejected():
    data = make_data()
    data.unavailable_assets = [
        {"id": "stock:INFY.NS", "reason": "No data"}
    ]

    with pytest.raises(ValueError, match="unavailable holdings"):
        calculate_historical_portfolio_stress(
            data,
            make_holdings(),
        )


@pytest.mark.parametrize(
    "weights",
    [
        [40.0, 40.0],
        [60.0, 50.0],
        [-10.0, 110.0],
    ],
)
def test_invalid_portfolio_weights_are_rejected(weights):
    holdings = make_holdings()

    for holding, weight in zip(holdings, weights):
        holding["weight_pct"] = weight

    with pytest.raises(ValueError):
        calculate_historical_portfolio_stress(
            make_data(),
            holdings,
        )


def test_invalid_initial_value_is_rejected():
    with pytest.raises(ValueError, match="positive finite"):
        calculate_historical_portfolio_stress(
            make_data(),
            make_holdings(),
            initial_portfolio_value=0,
        )


def test_missing_return_values_are_rejected():
    data = make_data()
    data.returns.iloc[0, 0] = float("nan")

    with pytest.raises(ValueError, match="missing values"):
        calculate_historical_portfolio_stress(
            data,
            make_holdings(),
        )


def test_non_finite_returns_are_rejected():
    data = make_data()
    data.returns.iloc[0, 0] = float("inf")

    with pytest.raises(ValueError, match="non-finite"):
        calculate_historical_portfolio_stress(
            data,
            make_holdings(),
        )
