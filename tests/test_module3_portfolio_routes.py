
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.modules.module3_portfolio_optimization import routes
from app.modules.module3_portfolio_optimization.optimizers import OptimizationError


@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    app.include_router(routes.router)

    app.dependency_overrides[routes.get_db] = lambda: None

    monkeypatch.setattr(
        routes,
        "resolve_user_id",
        lambda user_id, authorization: user_id or "test-user",
    )
    monkeypatch.setattr(
        routes,
        "load_profile_limits",
        lambda db, uid: object(),
    )

    return TestClient(app)


def valid_request():
    return {
        "candidates": [
            {"asset_type": "stock", "symbol": "TCS.NS"},
            {"asset_type": "stock", "symbol": "INFY.NS"},
            {"asset_type": "stock", "symbol": "RELIANCE.NS"},
        ],
        "period": "5y",
        "frequency": "weekly",
    }


def portfolio(key, label):
    return {
        "key": key,
        "label": label,
        "method": "Test optimization method",
        "weights": [
            {
                "id": "EQ",
                "name": "Equity Fund",
                "asset_class": "equity",
                "weight_pct": 40.0,
            },
            {
                "id": "GOLD",
                "name": "Gold Fund",
                "asset_class": "gold",
                "weight_pct": 20.0,
            },
            {
                "id": "DEBT",
                "name": "Debt Fund",
                "asset_class": "debt",
                "weight_pct": 40.0,
            },
        ],
        "expected_return_pct": 9.0,
        "volatility_pct": 5.0,
        "sharpe_ratio": 0.5,
        "cvar_95_period_loss_pct": 2.0,
        "equity_pct": 40.0,
        "gold_commodity_pct": 20.0,
        "holdings_count": 3,
        "effective_holdings": 2.78,
        "largest_weight_pct": 40.0,
        "binding_constraints": [],
        "excluded_holdings": [],
        "warnings": [],
    }


def valid_response():
    return {
        "user_id": "test-user",
        "risk_category": "medium",
        "risk_category_label": "Medium",
        "recommended_portfolio_key": "balanced",
        "max_equity_pct": 50,
        "frequency": "weekly",
        "periods_per_year": 52,
        "window": {
            "requested_period": "5y",
            "start_date": "2025-01-01",
            "end_date": "2025-12-31",
            "aligned_points": 53,
            "return_observations": 52,
            "history_years": 1.0,
            "limited_by": None,
        },
        "historical_weight": 0.5,
        "risk_free_rate_pct": 4.0,
        "constraints": ["Fully invested (weights add to 100%), no shorting."],
        "portfolios": [
            portfolio("lower_risk", "Lower Risk"),
            portfolio("balanced", "Balanced"),
            portfolio("growth", "Growth"),
        ],
        "warnings": [],
        "methodology": ["Test methodology."],
        "retrieved_at": "2026-12-03T00:00:00+00:00",
        "disclaimer": "Test disclaimer.",
    }


def test_build_endpoint_returns_three_portfolios(client, monkeypatch):
    monkeypatch.setattr(
        routes,
        "build_portfolios",
        lambda limits, payload, historical_weight: valid_response(),
    )

    response = client.post(
        "/api/v1/portfolio/build?user_id=test-user",
        json=valid_request(),
    )

    assert response.status_code == 200

    body = response.json()

    assert body["recommended_portfolio_key"] == "balanced"
    assert len(body["portfolios"]) == 3

    assert [p["key"] for p in body["portfolios"]] == [
        "lower_risk",
        "balanced",
        "growth",
    ]


def test_build_endpoint_returns_422_for_optimization_error(
    client, monkeypatch
):
    def raise_optimization_error(*args):
        raise OptimizationError("No feasible portfolio found.")

    monkeypatch.setattr(
        routes,
        "build_portfolios",
        raise_optimization_error,
    )

    response = client.post(
        "/api/v1/portfolio/build?user_id=test-user",
        json=valid_request(),
    )

    assert response.status_code == 422
    assert response.json()["detail"]["error_code"] == "optimization_failed"
    assert "No feasible portfolio found." in response.json()["detail"]["message"]


def test_build_endpoint_rejects_fewer_than_three_candidates(client):
    payload = valid_request()
    payload["candidates"] = payload["candidates"][:2]

    response = client.post(
        "/api/v1/portfolio/build?user_id=test-user",
        json=payload,
    )

    assert response.status_code == 422
