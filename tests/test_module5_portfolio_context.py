
import pytest

from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.connection import Base
from app.database.models import (
    SavedPortfolio,
    PortfolioSnapshot,
    RiskAlert,
)
from app.modules.module5_ai_explanations.services.portfolio_context_service import (
    get_portfolio_context,
    PortfolioContextError,
)


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    TestingSession = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    session = TestingSession()

    yield session

    session.close()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def portfolio(db):
    item = SavedPortfolio(
        user_id="user-1",
        name="Test Portfolio",
        selected_portfolio_key="balanced",
        selected_portfolio_label="Balanced",
        baseline_weights=[
            {"name": "Test Stock", "weight_pct": 100}
        ],
        frequency="daily",
        period="1y",
        is_active=True,
    )

    db.add(item)
    db.commit()
    db.refresh(item)

    return item


def test_returns_own_portfolio_context(db, portfolio):
    context = get_portfolio_context(
        db,
        user_id="user-1",
        portfolio_id=portfolio.id,
    )

    assert context["portfolio"]["portfolio_name"] == "Test Portfolio"
    assert context["portfolio"]["selected_strategy"] == "Balanced"
    assert context["latest_snapshot"] is None
    assert context["active_alerts"] == []
    assert context["has_monitoring_data"] is False


def test_prevents_access_to_another_users_portfolio(db, portfolio):
    with pytest.raises(PortfolioContextError, match="Portfolio not found"):
        get_portfolio_context(
            db,
            user_id="user-2",
            portfolio_id=portfolio.id,
        )


def test_returns_latest_snapshot(db, portfolio):
    snapshot = PortfolioSnapshot(
        portfolio_id=portfolio.id,
        user_id="user-1",
        current_value=120000.0,
        total_return_pct=20.0,
        annualized_volatility_pct=8.0,
        concentration_hhi=0.4,
        largest_holding_pct=60.0,
        current_weights=[
            {"name": "Test Stock", "weight_pct": 100}
        ],
        holdings_performance=[],
        data_as_of=datetime.now(timezone.utc),
    )

    db.add(snapshot)
    db.commit()

    context = get_portfolio_context(
        db,
        user_id="user-1",
        portfolio_id=portfolio.id,
    )

    assert context["has_monitoring_data"] is True
    assert context["latest_snapshot"]["current_value"] == 120000.0
    assert context["latest_snapshot"]["total_return_pct"] == 20.0


def test_returns_only_active_alerts(db, portfolio):
    active_alert = RiskAlert(
        portfolio_id=portfolio.id,
        user_id="user-1",
        alert_type="concentration",
        severity="warning",
        title="High concentration",
        message="Portfolio concentration is elevated.",
        metric_value=0.6,
        threshold_value=0.5,
        is_active=True,
        is_read=False,
    )

    inactive_alert = RiskAlert(
        portfolio_id=portfolio.id,
        user_id="user-1",
        alert_type="volatility",
        severity="info",
        title="Old alert",
        message="This alert is no longer active.",
        is_active=False,
        is_read=True,
    )

    db.add_all([active_alert, inactive_alert])
    db.commit()

    context = get_portfolio_context(
        db,
        user_id="user-1",
        portfolio_id=portfolio.id,
    )

    assert len(context["active_alerts"]) == 1
    assert context["active_alerts"][0]["title"] == "High concentration"
