
import pandas as pd
import pytest

from app.modules.module6_adaptive_stress_lab.scenarios.definitions import (
    ScenarioKind,
    get_scenario,
)
from app.modules.module6_adaptive_stress_lab.services.comparison_service import (
    compare_portfolios,
)
from app.modules.module6_adaptive_stress_lab.services.historical_data_service import (
    HistoricalScenarioData,
)


BASELINE = [
    {
        "id": "stock:TCS.NS",
        "name": "TCS",
        "asset_class": "equity",
        "weight_pct": 60.0,
    },
    {
        "id": "gold:GOLD",
        "name": "Gold",
        "asset_class": "gold",
        "weight_pct": 40.0,
    },
]

ALTERNATIVE = [
    {
        "id": "stock:TCS.NS",
        "name": "TCS",
        "asset_class": "equity",
        "weight_pct": 30.0,
    },
    {
        "id": "gold:GOLD",
        "name": "Gold",
        "asset_class": "gold",
        "weight_pct": 70.0,
    },
]


def make_historical_data(scenario_id="covid_market_shock"):
    return HistoricalScenarioData(
        scenario_id=scenario_id,
        prices=pd.DataFrame({
            "stock:TCS.NS": [100, 95, 90, 92],
            "gold:GOLD": [100, 102, 104, 103],
        }),
        returns=pd.DataFrame({
            "stock:TCS.NS": [-0.05, -0.0526, 0.0222],
            "gold:GOLD": [0.02, 0.0196, -0.0096],
        }),
        included_assets=[
            {
                "id": "stock:TCS.NS",
                "name": "TCS",
                "asset_class": "equity",
                "weight_pct": 60.0,
            },
            {
                "id": "gold:GOLD",
                "name": "Gold",
                "asset_class": "gold",
                "weight_pct": 40.0,
            },
        ],
        unavailable_assets=[],
        notes=["Test historical data"],
    )


def make_alternative_historical_data():
    return HistoricalScenarioData(
        scenario_id="covid_market_shock",
        prices=pd.DataFrame({
            "stock:TCS.NS": [100, 95, 90, 92],
            "gold:GOLD": [100, 102, 104, 103],
        }),
        returns=pd.DataFrame({
            "stock:TCS.NS": [-0.05, -0.0526, 0.0222],
            "gold:GOLD": [0.02, 0.0196, -0.0096],
        }),
        included_assets=[
            {
                "id": "stock:TCS.NS",
                "name": "TCS",
                "asset_class": "equity",
                "weight_pct": 30.0,
            },
            {
                "id": "gold:GOLD",
                "name": "Gold",
                "asset_class": "gold",
                "weight_pct": 70.0,
            },
        ],
        unavailable_assets=[],
        notes=["Alternative test historical data"],
    )


def test_hypothetical_comparison():
    scenario = get_scenario("equity_decline_20")

    result = compare_portfolios(
        scenario=scenario,
        baseline_weights=BASELINE,
        alternative_weights=ALTERNATIVE,
    )

    assert result.scenario_kind == ScenarioKind.HYPOTHETICAL.value
    assert result.baseline_return_pct == pytest.approx(-12.0)
    assert result.alternative_return_pct == pytest.approx(-6.0)
    assert result.return_difference_pct == pytest.approx(6.0)
    assert result.baseline_profit_loss == pytest.approx(-12000.0)
    assert result.alternative_profit_loss == pytest.approx(-6000.0)


def test_historical_comparison():
    scenario = get_scenario("covid_market_shock")

    result = compare_portfolios(
        scenario=scenario,
        baseline_weights=BASELINE,
        alternative_weights=ALTERNATIVE,
        historical_data=make_historical_data(),
        alternative_historical_data=make_alternative_historical_data(),
    )

    assert result.scenario_kind == ScenarioKind.HISTORICAL.value
    assert result.baseline_result.scenario_id == scenario.scenario_id
    assert result.alternative_result.scenario_id == scenario.scenario_id
    assert result.baseline_return_pct != result.alternative_return_pct
    assert result.return_difference_pct == pytest.approx(
        result.alternative_return_pct - result.baseline_return_pct
    )


def test_historical_comparison_requires_data():
    scenario = get_scenario("covid_market_shock")

    with pytest.raises(ValueError, match="Historical data is required"):
        compare_portfolios(
            scenario=scenario,
            baseline_weights=BASELINE,
            alternative_weights=ALTERNATIVE,
        )


def test_historical_comparison_rejects_wrong_scenario_data():
    scenario = get_scenario("covid_market_shock")

    with pytest.raises(ValueError, match="does not match"):
        compare_portfolios(
            scenario=scenario,
            baseline_weights=BASELINE,
            alternative_weights=ALTERNATIVE,
            historical_data=make_historical_data(
                "global_financial_crisis"
            ),
            alternative_historical_data=make_alternative_historical_data(),
        )


def test_comparison_rejects_identical_portfolios():
    scenario = get_scenario("equity_decline_20")

    with pytest.raises(ValueError, match="must differ"):
        compare_portfolios(
            scenario=scenario,
            baseline_weights=BASELINE,
            alternative_weights=BASELINE.copy(),
        )


def test_comparison_requires_both_portfolios():
    scenario = get_scenario("equity_decline_20")

    with pytest.raises(ValueError, match="Both baseline and alternative"):
        compare_portfolios(
            scenario=scenario,
            baseline_weights=[],
            alternative_weights=ALTERNATIVE,
        )
