
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.database.models import Base, SavedPortfolio, RiskAlert
from app.modules.module4_portfolio_monitoring.risk_alert_service import (
    generate_risk_alerts,
)

# Isolated in-memory database: does not touch algoridge.db.
engine = create_engine("sqlite:///:memory:")
Base.metadata.create_all(engine)

with Session(engine) as db:
    portfolio = SavedPortfolio(
        user_id="test-user",
        name="Lifecycle Test",
        selected_portfolio_key="balanced",
        selected_portfolio_label="Balanced",
        baseline_weights=[],
        is_active=True,
    )
    db.add(portfolio)
    db.commit()
    db.refresh(portfolio)

    active_result = {
        "current_weights": [
            {
                "id": "etf:TEST",
                "name": "Test ETF",
                "baseline_weight_pct": 30.0,
                "current_weight_pct": 42.0,
            }
        ],
        "annualized_volatility_pct": 10.0,
    }

    # 1. First detection creates two alerts.
    first = generate_risk_alerts(db, portfolio, active_result)
    assert len(first) == 2, f"Expected 2 alerts, got {len(first)}"
    print("PASS: New risk conditions create alerts")

    # 2. Repeated detection must not create duplicates.
    second = generate_risk_alerts(db, portfolio, active_result)
    assert len(second) == 0, f"Expected 0 duplicates, got {len(second)}"
    assert db.query(RiskAlert).count() == 2
    print("PASS: Repeated conditions do not create duplicates")

    # 3. Clearing all conditions resolves existing alerts.
    cleared_result = {
        "current_weights": [
            {
                "id": "etf:TEST",
                "name": "Test ETF",
                "baseline_weight_pct": 30.0,
                "current_weight_pct": 30.0,
            }
        ],
        "annualized_volatility_pct": 10.0,
    }

    resolved = generate_risk_alerts(db, portfolio, cleared_result)
    assert len(resolved) == 0
    assert db.query(RiskAlert).filter(
        RiskAlert.is_active.is_(False)
    ).count() == 2
    print("PASS: Cleared conditions resolve old alerts")

    # 4. A returning condition creates a fresh alert.
    third = generate_risk_alerts(db, portfolio, active_result)
    assert len(third) == 2
    assert db.query(RiskAlert).count() == 4
    assert db.query(RiskAlert).filter(
        RiskAlert.is_active.is_(True)
    ).count() == 2
    print("PASS: Returning conditions create fresh alerts")

print("\nAll 4 alert lifecycle tests passed.")
