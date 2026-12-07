
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.modules.module6_adaptive_stress_lab.agent.graph import (
    build_stress_graph,
    run_stress_analysis,
)
from app.modules.module6_adaptive_stress_lab.agent.nodes import (
    StressWorkflowError,
)
from app.modules.module6_adaptive_stress_lab.scenarios.definitions import (
    get_scenario,
)
from app.modules.module6_adaptive_stress_lab.services.historical_data_service import (
    HistoricalScenarioData,
)


@pytest.fixture
def baseline_weights():
    return [
        {
            "id": "stock:AAA",
            "name": "Asset AAA",
            "asset_class": "equity",
            "weight_pct": 60.0,
        },
        {
            "id": "stock:BBB",
            "name": "Asset BBB",
            "asset_class": "debt",
            "weight_pct": 40.0,
        },
    ]


@pytest.fixture
def alternative_weights():
    return [
        {
            "id": "stock:CCC",
            "name": "Asset CCC",
            "asset_class": "equity",
            "weight_pct": 50.0,
        },
        {
            "id": "stock:DDD",
            "name": "Asset DDD",
            "asset_class": "debt",
            "weight_pct": 50.0,
        },
    ]


def make_historical_data(baseline_weights, scenario):
    """Build deterministic historical data for workflow tests."""

    index = pd.date_range("2020-01-01", periods=31, freq="D")
    columns = [holding["id"] for holding in baseline_weights]

    returns = pd.DataFrame(
        {
            asset_id: np.linspace(-0.02, 0.015, 30)
            for asset_id in columns
        },
        index=index[1:],
    )

    prices = (1 + returns).cumprod()

    return HistoricalScenarioData(
        scenario_id=scenario.scenario_id,
        prices=prices,
        returns=returns,
        included_assets=[
    {"id": asset_id} for asset_id in columns
],
        unavailable_assets=[],
        notes=["Mock historical data used for testing."],
    )


def test_graph_compiles():
    graph = build_stress_graph()

    assert graph is not None


def test_hypothetical_workflow_runs_successfully(baseline_weights):
    result = run_stress_analysis(
        scenario_id="equity_decline_20",
        baseline_weights=baseline_weights,
    )

    assert result["scenario"].scenario_id == "equity_decline_20"
    assert result["baseline_result"] is not None
    assert result.get("cvar_95") is None
    assert result.get("cvar_99") is None


def test_hypothetical_workflow_compares_portfolios(
    baseline_weights,
    alternative_weights,
):
    result = run_stress_analysis(
        scenario_id="equity_decline_20",
        baseline_weights=baseline_weights,
        alternative_weights=alternative_weights,
    )

    assert result["comparison_result"] is not None
    assert result["comparison_result"].scenario_id == "equity_decline_20"


def test_hypothetical_workflow_without_alternative(
    baseline_weights,
):
    result = run_stress_analysis(
        scenario_id="equity_decline_20",
        baseline_weights=baseline_weights,
    )

    assert result["comparison_result"] is None


def test_historical_workflow_runs_successfully(
    monkeypatch,
    baseline_weights,
):
    from app.modules.module6_adaptive_stress_lab.agent import nodes

    scenario = get_scenario("covid_market_shock")

    def fake_loader(baseline_weights, scenario, frequency):
        return make_historical_data(baseline_weights, scenario)

    monkeypatch.setattr(
        nodes,
        "load_historical_scenario_data",
        fake_loader,
    )

    result = run_stress_analysis(
        scenario_id="covid_market_shock",
        baseline_weights=baseline_weights,
    )

    assert result["baseline_result"] is not None
    assert result["cvar_95"] is not None
    assert result["cvar_99"] is not None
    assert result["scenario"].scenario_id == scenario.scenario_id


def test_historical_workflow_compares_both_portfolios(
    monkeypatch,
    baseline_weights,
    alternative_weights,
):
    from app.modules.module6_adaptive_stress_lab.agent import nodes

    calls = []

    def fake_loader(baseline_weights, scenario, frequency):
        calls.append([holding["id"] for holding in baseline_weights])
        return make_historical_data(baseline_weights, scenario)

    monkeypatch.setattr(
        nodes,
        "load_historical_scenario_data",
        fake_loader,
    )

    result = run_stress_analysis(
        scenario_id="covid_market_shock",
        baseline_weights=baseline_weights,
        alternative_weights=alternative_weights,
    )

    assert result["comparison_result"] is not None
    assert len(calls) == 2
    assert calls[0] == ["stock:AAA", "stock:BBB"]
    assert calls[1] == ["stock:CCC", "stock:DDD"]


def test_unknown_scenario_is_rejected(baseline_weights):
    with pytest.raises(StressWorkflowError):
        run_stress_analysis(
            scenario_id="unknown_scenario",
            baseline_weights=baseline_weights,
        )


def test_empty_baseline_portfolio_is_rejected():
    with pytest.raises(ValueError):
        run_stress_analysis(
            scenario_id="equity_decline_20",
            baseline_weights=[],
        )


def test_invalid_frequency_is_rejected(baseline_weights):
    with pytest.raises(ValueError):
        run_stress_analysis(
            scenario_id="equity_decline_20",
            baseline_weights=baseline_weights,
            frequency=" ",
        )
