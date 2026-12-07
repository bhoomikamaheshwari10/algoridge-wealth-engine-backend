
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.database.connection import get_db


@pytest.fixture
def client():
    def override_get_db():
        yield None

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def make_portfolio(
    user_id="demo-medium",
    is_active=True,
    portfolio_id="test-portfolio-id",
):
    return SimpleNamespace(
        id=portfolio_id,
        user_id=user_id,
        is_active=is_active,
        baseline_weights=[
            {
                "id": "etf:NIFTYBEES.NS",
                "name": "Nippon India ETF Nifty 50 BeES",
                "asset_class": "equity",
                "weight_pct": 100.0,
            }
        ],
        initial_investment_amount=100000,
        frequency="weekly",
    )


def test_list_stress_scenarios(client):
    response = client.get("/api/v1/stress/scenarios")

    assert response.status_code == 200

    data = response.json()
    assert data["total"] == 4
    assert any(
        scenario["scenario_id"] == "equity_decline_20"
        for scenario in data["scenarios"]
    )


@patch(
    "app.modules.module6_adaptive_stress_lab.routes.run_stress_lab_tool"
)
@patch(
    "app.modules.module6_adaptive_stress_lab.routes.get_user_portfolio"
)
def test_hypothetical_stress_analysis(
    mock_get_portfolio,
    mock_stress_tool,
    client,
):
    mock_get_portfolio.return_value = make_portfolio()

    mock_stress_tool.return_value = {
        "scenario": {
            "scenario_id": "equity_decline_20",
            "name": "20% Equity Market Decline",
            "description": "Test scenario",
            "kind": "hypothetical",
        },
        "baseline_result": {
            "stressed_portfolio_value": 80000,
            "portfolio_profit_loss": -20000,
            "portfolio_return_pct": -20,
        },
        "cvar_95": None,
        "cvar_99": None,
        "comparison": None,
        "notes": [],
        "interpretation_limitations": [],
    }

    response = client.post(
        "/api/v1/stress/portfolios/test-portfolio-id/analyze"
        "?user_id=demo-medium",
        json={"scenario_id": "equity_decline_20"},
    )

    assert response.status_code == 200
    assert response.json()["baseline_result"]["portfolio_return_pct"] == -20
    mock_stress_tool.assert_called_once()


@patch(
    "app.modules.module6_adaptive_stress_lab.routes.get_user_portfolio"
)
def test_inactive_portfolio_is_rejected(
    mock_get_portfolio,
    client,
):
    mock_get_portfolio.return_value = make_portfolio(is_active=False)

    response = client.post(
        "/api/v1/stress/portfolios/test-portfolio-id/analyze"
        "?user_id=demo-medium",
        json={"scenario_id": "equity_decline_20"},
    )

    assert response.status_code == 400


@patch(
    "app.modules.module6_adaptive_stress_lab.routes.get_user_portfolio"
)
def test_portfolio_not_owned_by_user_is_rejected(
    mock_get_portfolio,
    client,
):
    mock_get_portfolio.return_value = None

    response = client.post(
        "/api/v1/stress/portfolios/test-portfolio-id/analyze"
        "?user_id=demo-medium",
        json={"scenario_id": "equity_decline_20"},
    )

    assert response.status_code == 404



@patch(
    "app.modules.module6_adaptive_stress_lab.routes.get_user_portfolio"
)
def test_unknown_scenario_is_rejected(
    mock_get_portfolio,
    client,
):
    mock_get_portfolio.return_value = make_portfolio()

    response = client.post(
        "/api/v1/stress/portfolios/test-portfolio-id/analyze"
        "?user_id=demo-medium",
        json={"scenario_id": "unknown_scenario"},
    )

    assert response.status_code == 422



def test_extra_request_fields_are_rejected(client):
    response = client.post(
        "/api/v1/stress/portfolios/test-portfolio-id/analyze"
        "?user_id=demo-medium",
        json={
            "scenario_id": "equity_decline_20",
            "unexpected_field": "not_allowed",
        },
    )

    assert response.status_code == 422
