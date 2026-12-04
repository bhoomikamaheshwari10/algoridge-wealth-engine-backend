
"""Database queries for portfolio monitoring history and risk alerts."""

from app.database.models import PortfolioSnapshot, RiskAlert


def get_portfolio_snapshots(
    db,
    user_id: str,
    portfolio_id: str,
    limit: int = 30,
    offset: int = 0,
):
    """Return monitoring snapshots belonging to this user and portfolio."""

    query = db.query(PortfolioSnapshot).filter(
        PortfolioSnapshot.user_id == user_id,
        PortfolioSnapshot.portfolio_id == portfolio_id,
    )

    total = query.count()

    snapshots = (
        query.order_by(PortfolioSnapshot.data_as_of.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    return total, snapshots


def get_portfolio_alerts(
    db,
    user_id: str,
    portfolio_id: str,
    unread_only: bool = False,
    limit: int = 50,
    offset: int = 0,
):
    """Return alerts belonging to this user and portfolio."""

    query = db.query(RiskAlert).filter(
        RiskAlert.user_id == user_id,
        RiskAlert.portfolio_id == portfolio_id,
    )

    if unread_only:
        query = query.filter(RiskAlert.is_read.is_(False))

    total = query.count()

    alerts = (
        query.order_by(RiskAlert.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    return total, alerts

def mark_alert_as_read(db, user_id: str, alert_id: str):
    """Mark an alert as read, checking user ownership."""

    alert = (
        db.query(RiskAlert)
        .filter(
            RiskAlert.id == alert_id,
            RiskAlert.user_id == user_id,
        )
        .first()
    )

    if alert is None:
        return None

    alert.is_read = True
    db.commit()
    db.refresh(alert)

    return alert
