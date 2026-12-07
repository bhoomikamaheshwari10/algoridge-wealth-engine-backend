
from types import SimpleNamespace

import pandas as pd

from app.modules.module6_adaptive_stress_lab.services import (
    stress_analysis_service,
)
from app.modules.module6_adaptive_stress_lab.services.historical_data_service import (
    HistoricalScenarioData,
)


def make_historical_data():
    return HistoricalScenarioData(
        scenario_id="covid_market_shock",
        prices=pd.DataFrame({"stock:TCS.NS": [100, 95, 90]}),
        returns=pd.DataFrame({"stock:TCS.NS": [-0.05, -0.0526]}),
        included_assets=[
            {
                "id": "stock:TCS.NS",
                "name": "TCS",
                "asset_class": "equity",
                "weight_pct": 100.0,
            }
        ],
        unavailable_assets=[],
        notes=["Historical test data"],
    )


def test_historical_analysis_combines_stress_and_cvar(monkeypatch):
    historical_data = make_historical_data()
    baseline_weights = [
        {
            "id": "stock:TCS.NS",
            "name": "TCS",
            "asset_class": "equity",
            "weight_pct": 100.0,
        }
    ]

    fake_stress_result = SimpleNamespace(
        portfolio_returns=pd.Series(
            [-0.01, -0.02, 0.01, -0.03] * 10
        ),
        notes=["Historical stress calculated"],
    )

    fake_cvar_95 = SimpleNamespace(
        confidence_level=0.95,
        conditional_value_at_risk_pct=3.0,
    )
    fake_cvar_99 = SimpleNamespace(
        confidence_level=0.99,
        conditional_value_at_risk_pct=3.0,
    )

    stress_calls = {}
    cvar_calls = []

    def fake_stress_calculation(**kwargs):
        stress_calls.update(kwargs)
        return fake_stress_result

    def fake_calculate_cvar(returns, confidence_level):
        cvar_calls.append((returns, confidence_level))
        return fake_cvar_95 if confidence_level == 0.95 else fake_cvar_99

    monkeypatch.setattr(
        stress_analysis_service,
        "calculate_historical_portfolio_stress",
        fake_stress_calculation,
    )
    monkeypatch.setattr(
        stress_analysis_service,
        "calculate_cvar",
        fake_calculate_cvar,
    )

    result = stress_analysis_service.analyze_historical_stress(
        historical_data=historical_data,
        baseline_weights=baseline_weights,
        initial_portfolio_value=100_000,
    )

    assert result.stress_result is fake_stress_result
    assert result.cvar_95 is fake_cvar_95
    assert result.cvar_99 is fake_cvar_99

    assert stress_calls["historical_data"] is historical_data
    assert stress_calls["baseline_weights"] == baseline_weights
    assert stress_calls["initial_portfolio_value"] == 100_000

    assert len(cvar_calls) == 2
    assert cvar_calls[0][1] == 0.95
    assert cvar_calls[1][1] == 0.99
    assert all(call[0] is fake_stress_result.portfolio_returns for call in cvar_calls)


def test_historical_analysis_preserves_stress_notes(monkeypatch):
    fake_stress_result = SimpleNamespace(
        portfolio_returns=pd.Series([-0.01, -0.02, 0.01, -0.03] * 10),
        notes=["Original stress note"],
    )

    monkeypatch.setattr(
        stress_analysis_service,
        "calculate_historical_portfolio_stress",
        lambda **kwargs: fake_stress_result,
    )

    monkeypatch.setattr(
        stress_analysis_service,
        "calculate_cvar",
        lambda returns, confidence_level: SimpleNamespace(
            confidence_level=confidence_level
        ),
    )

    result = stress_analysis_service.analyze_historical_stress(
        historical_data=make_historical_data(),
        baseline_weights=[],
    )

    assert "Original stress note" in result.notes
    assert any("historical periodic portfolio returns" in note for note in result.notes)
    assert any("not a forecast" in note for note in result.notes)

    # The service must not modify the original stress result's notes.
    assert fake_stress_result.notes == ["Original stress note"]
