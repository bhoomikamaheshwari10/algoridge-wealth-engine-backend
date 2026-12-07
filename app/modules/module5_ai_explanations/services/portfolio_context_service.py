
from app.database.models import (
    SavedPortfolio,
    PortfolioSnapshot,
    RiskAlert,
)


class PortfolioContextError(Exception):
    """Raised when portfolio context cannot be retrieved."""


def get_portfolio_context(
    db,
    user_id: str,
    portfolio_id: str,
) -> dict:
    """
    Retrieve verified portfolio information for AI explanations.

    Only data belonging to the authenticated user is returned.
    """

    portfolio = (
        db.query(SavedPortfolio)
        .filter(
            SavedPortfolio.id == portfolio_id,
            SavedPortfolio.user_id == user_id,
        )
        .first()
    )

    if portfolio is None:
        raise PortfolioContextError("Portfolio not found.")

    latest_snapshot = (
        db.query(PortfolioSnapshot)
        .filter(
            PortfolioSnapshot.portfolio_id == portfolio_id,
            PortfolioSnapshot.user_id == user_id,
        )
        .order_by(PortfolioSnapshot.data_as_of.desc())
        .first()
    )

    alerts = (
        db.query(RiskAlert)
        .filter(
            RiskAlert.portfolio_id == portfolio_id,
            RiskAlert.user_id == user_id,
            RiskAlert.is_active.is_(True),
        )
        .order_by(RiskAlert.created_at.desc())
        .limit(20)
        .all()
    )

    portfolio_data = {
        "portfolio_id": portfolio.id,
        "portfolio_name": portfolio.name,
        "selected_strategy": portfolio.selected_portfolio_label,
        "period": portfolio.period,
        "frequency": portfolio.frequency,
        "baseline_weights": portfolio.baseline_weights,
        "is_active": portfolio.is_active,
    }

    snapshot_data = None

    if latest_snapshot is not None:
        snapshot_data = {
            "current_value": latest_snapshot.current_value,
            "total_return_pct": latest_snapshot.total_return_pct,
            "annualized_volatility_pct": (
                latest_snapshot.annualized_volatility_pct
            ),
            "concentration_hhi": latest_snapshot.concentration_hhi,
            "largest_holding_pct": latest_snapshot.largest_holding_pct,
            "current_weights": latest_snapshot.current_weights,
            "holdings_performance": latest_snapshot.holdings_performance,
            "data_as_of": latest_snapshot.data_as_of.isoformat(),
        }

    alert_data = [
        {
            "alert_type": alert.alert_type,
            "severity": alert.severity,
            "title": alert.title,
            "message": alert.message,
            "metric_value": alert.metric_value,
            "threshold_value": alert.threshold_value,
            "created_at": alert.created_at.isoformat(),
        }
        for alert in alerts
    ]

    return {
        "portfolio": portfolio_data,
        "latest_snapshot": snapshot_data,
        "active_alerts": alert_data,
        "has_monitoring_data": latest_snapshot is not None,
    }
