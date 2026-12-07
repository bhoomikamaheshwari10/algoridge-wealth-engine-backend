
from datetime import date

import pytest

from app.modules.module6_adaptive_stress_lab.scenarios.definitions import (
    ScenarioDefinition,
    ScenarioKind,
)
from app.modules.module6_adaptive_stress_lab.services.shock_engine import (
    apply_hypothetical_shocks,
)


def make_scenario(shocks=None):
    return ScenarioDefinition(
        scenario_id="equity_stress",
        name="Equity Stress",
        kind=ScenarioKind.HYPOTHETICAL,
        description="Hypothetical market stress test",
        asset_class_shocks=shocks or {
            "equity": -0.20,
            "debt": 0.0,
            "gold": 0.05,
        },
    )


def make_holdings():
    return [
        {
            "id": "stock:TCS.NS",
            "name": "TCS",
            "asset_class": "equity",
            "weight_pct": 60.0,
        },
        {
            "id": "bond:GSEC",
            "name": "Government Bond",
            "asset_class": "debt",
            "weight_pct": 30.0,
        },
        {
            "id": "gold:GOLD",
            "name": "Gold",
            "asset_class": "gold",
            "weight_pct": 10.0,
        },
    ]


def test_equity_decline_calculates_portfolio_impact():
    result = apply_hypothetical_shocks(
        make_holdings(),
        make_scenario(),
        initial_portfolio_value=100_000,
    )

    # Equity: 60,000 -> 48,000
    # Debt:   30,000 -> 30,000
    # Gold:   10,000 -> 10,500
    assert result.initial_portfolio_value == pytest.approx(100_000)
    assert result.stressed_portfolio_value == pytest.approx(88_500)
    assert result.portfolio_profit_loss == pytest.approx(-11_500)
    assert result.portfolio_return_pct == pytest.approx(-11.5)


def test_holding_level_shocks_are_calculated():
    result = apply_hypothetical_shocks(
        make_holdings(),
        make_scenario(),
    )

    equity = next(
        item for item in result.holdings
        if item.asset_class == "equity"
    )
    gold = next(
        item for item in result.holdings
        if item.asset_class == "gold"
    )

    assert equity.shock_pct == pytest.approx(-20.0)
    assert equity.stressed_value == pytest.approx(48_000)
    assert equity.profit_loss == pytest.approx(-12_000)

    assert gold.shock_pct == pytest.approx(5.0)
    assert gold.stressed_value == pytest.approx(10_500)
    assert gold.profit_loss == pytest.approx(500)


def test_unconfigured_asset_class_receives_zero_shock():
    holdings = [
        {
            "id": "stock:TCS.NS",
            "name": "TCS",
            "asset_class": "equity",
            "weight_pct": 100.0,
        }
    ]

    scenario = make_scenario({"debt": -0.05})

    result = apply_hypothetical_shocks(holdings, scenario)

    assert result.stressed_portfolio_value == pytest.approx(100_000)
    assert result.portfolio_return_pct == pytest.approx(0.0)
    assert len(result.notes) == 1
    assert "zero-percent shock" in result.notes[0]


def test_invalid_portfolio_total_is_rejected():
    holdings = [
        {
            "id": "stock:TCS.NS",
            "name": "TCS",
            "asset_class": "equity",
            "weight_pct": 80.0,
        }
    ]

    with pytest.raises(ValueError, match="must total 100"):
        apply_hypothetical_shocks(holdings, make_scenario())


@pytest.mark.parametrize("value", [0, -100, float("inf"), float("nan"), True])
def test_invalid_initial_portfolio_value_is_rejected(value):
    with pytest.raises(ValueError, match="positive finite"):
        apply_hypothetical_shocks(
            make_holdings(),
            make_scenario(),
            initial_portfolio_value=value,
        )


@pytest.mark.parametrize("weight", [-1, 101, float("inf"), float("nan")])
def test_invalid_holding_weight_is_rejected(weight):
    holdings = [
        {
            "id": "stock:TCS.NS",
            "name": "TCS",
            "asset_class": "equity",
            "weight_pct": weight,
        }
    ]

    with pytest.raises(ValueError):
        apply_hypothetical_shocks(holdings, make_scenario())


def test_historical_scenario_is_rejected():
    scenario = ScenarioDefinition(
        scenario_id="historical_test",
        name="Historical Test",
        kind=ScenarioKind.HISTORICAL,
        description="Historical scenario",
        start_date=date(2020, 1, 1),
        end_date=date(2020, 12, 31),
    )

    with pytest.raises(ValueError, match="Only hypothetical"):
        apply_hypothetical_shocks(make_holdings(), scenario)
