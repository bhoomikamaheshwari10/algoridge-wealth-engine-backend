
from unittest.mock import Mock

from fastapi.testclient import TestClient

from app.main import app
from app.database.connection import get_db
from app.modules.module5_ai_explanations.routes import get_agent_graph


def test_general_explanation_endpoint(monkeypatch):
    mock_graph = Mock()
    mock_graph.invoke.return_value = {
        "answer": "Diversification helps reduce concentration risk.",
        "retrieved_documents": [
            {
                "source": "financial_basics.pdf",
                "page": 2,
                "score": 0.91,
            }
        ],
    }

    monkeypatch.setattr(
        "app.modules.module5_ai_explanations.routes.get_agent_graph",
        lambda: mock_graph,
    )

    app.dependency_overrides[get_db] = lambda: None

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/ai/explanations?user_id=test-user",
                json={
                    "question": "Explain diversification in simple terms."
                },
            )

        assert response.status_code == 200
        data = response.json()

        assert data["answer"] == (
            "Diversification helps reduce concentration risk."
        )
        assert data["portfolio_id"] is None
        assert data["has_portfolio_context"] is False
        assert len(data["sources"]) == 1
        assert data["sources"][0]["source"] == "financial_basics.pdf"
        assert data["sources"][0]["page"] == 2
        mock_graph.invoke.assert_called_once()
    finally:
        app.dependency_overrides.clear()


def test_agent_failure_returns_service_unavailable(monkeypatch):
    from app.modules.module5_ai_explanations.agent.graph import (
        AgentWorkflowError,
    )

    mock_graph = Mock()
    mock_graph.invoke.side_effect = AgentWorkflowError(
        "Agent unavailable."
    )

    monkeypatch.setattr(
        "app.modules.module5_ai_explanations.routes.get_agent_graph",
        lambda: mock_graph,
    )

    app.dependency_overrides[get_db] = lambda: None

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/ai/explanations?user_id=test-user",
                json={
                    "question": "Explain diversification."
                },
            )

        assert response.status_code == 503
    finally:
        app.dependency_overrides.clear()
