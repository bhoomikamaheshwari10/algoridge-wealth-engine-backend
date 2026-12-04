
import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database.connection import Base


def utc_now():
    return datetime.now(timezone.utc)


class InvestorProfile(Base):
    """One row per questionnaire submission. Old versions are kept."""
    __tablename__ = "investor_profiles"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True,
        default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(String(128), index=True)
    version: Mapped[int] = mapped_column(Integer)
    answers: Mapped[dict] = mapped_column(JSON)
    result: Mapped[dict] = mapped_column(JSON)
    risk_category: Mapped[str] = mapped_column(String(10), index=True)
    score_raw: Mapped[float] = mapped_column(Float)
    scoring_version: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )


class SavedPortfolio(Base):
    """A portfolio explicitly selected and saved by a user."""
    __tablename__ = "saved_portfolios"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True,
        default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(String(128), index=True)

    name: Mapped[str] = mapped_column(String(100))
    selected_portfolio_key: Mapped[str] = mapped_column(String(50))
    selected_portfolio_label: Mapped[str] = mapped_column(String(100))

    # Original allocation, retained as the monitoring baseline.
    baseline_weights: Mapped[list] = mapped_column(JSON)

    # User-provided starting amount, if supplied.
    initial_investment_amount: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )

    frequency: Mapped[str] = mapped_column(
        String(10), default="daily"
    )
    period: Mapped[str] = mapped_column(
        String(10), default="1y"
    )

    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, index=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class PortfolioSnapshot(Base):
    """A historical result from one portfolio monitoring run."""
    __tablename__ = "portfolio_snapshots"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True,
        default=lambda: str(uuid.uuid4())
    )
    portfolio_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("saved_portfolios.id", ondelete="CASCADE"),
        index=True
    )
    user_id: Mapped[str] = mapped_column(String(128), index=True)

    current_value: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    total_return_pct: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    annualized_volatility_pct: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )

    concentration_hhi: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    largest_holding_pct: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )

    # Current weights and individual holding performance.
    current_weights: Mapped[list] = mapped_column(JSON)
    holdings_performance: Mapped[list] = mapped_column(JSON)

    data_as_of: Mapped[datetime] = mapped_column(
        DateTime(timezone=True)
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )


class RiskAlert(Base):
    """A risk condition detected during portfolio monitoring."""
    __tablename__ = "risk_alerts"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True,
        default=lambda: str(uuid.uuid4())
    )
    portfolio_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("saved_portfolios.id", ondelete="CASCADE"),
        index=True
    )
    user_id: Mapped[str] = mapped_column(String(128), index=True)

    alert_type: Mapped[str] = mapped_column(String(50), index=True)
    severity: Mapped[str] = mapped_column(String(20), index=True)
    title: Mapped[str] = mapped_column(String(150))
    message: Mapped[str] = mapped_column(String(1000))

    metric_value: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    threshold_value: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )

    is_read: Mapped[bool] = mapped_column(Boolean, default=False)

    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False, index=True
    )
    resolved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )
