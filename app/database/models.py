import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.database.connection import Base


class InvestorProfile(Base):
    """One row per questionnaire submission. Old versions are kept."""
    __tablename__ = "investor_profiles"

    id: Mapped[str] = mapped_column(String(36), primary_key=True,
                                    default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(String(128), index=True)
    version: Mapped[int] = mapped_column(Integer)
    answers: Mapped[dict] = mapped_column(JSON)       # what the user submitted
    result: Mapped[dict] = mapped_column(JSON)        # full engine result + explanation
    risk_category: Mapped[str] = mapped_column(String(10), index=True)  # for Modules 3-4
    score_raw: Mapped[float] = mapped_column(Float)
    scoring_version: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc))