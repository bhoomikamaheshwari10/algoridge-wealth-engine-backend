"""Reads the user's latest Module 1 profile and turns it into portfolio limits.

Module 3 only READS Module 1's saved data. It never changes it.
"""
from typing import Optional

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import InvestorProfile
from app.modules.module1_investor_profiling.risk_engine import CATEGORY_LABEL, MAX_EQUITY_PCT
from app.modules.module3_portfolio_optimization.schemas import (
    CodeLabelOut,
    ProfileLimitsResponse,
)


def _code_label(item) -> Optional[CodeLabelOut]:
    if isinstance(item, dict) and "code" in item and "label" in item:
        return CodeLabelOut(code=item["code"], label=item["label"])
    return None


def load_profile_limits(db: Session, user_id: str) -> ProfileLimitsResponse:
    row = db.scalar(
        select(InvestorProfile)
        .where(InvestorProfile.user_id == user_id)
        .order_by(InvestorProfile.version.desc())
    )
    if row is None:
        raise HTTPException(
            404,
            detail={
                "error_code": "profile_not_found",
                "message": "No investor profile was found for this user. Complete the "
                           "risk questionnaire (Module 1) first.",
            },
        )

    result = row.result or {}
    category = row.risk_category
    # If an old profile lacks the field, fall back to the cap table (and to the
    # lowest cap if the category is unknown): never allow more risk than intended.
    fallback = MAX_EQUITY_PCT.get(category, min(MAX_EQUITY_PCT.values()))
    max_equity = int(result.get("max_equity_pct", fallback))
    summary = result.get("profile_summary") or {}
    budget = result.get("investment_budget_inr")

    notes = [
        f"Your risk profile allows at most {max_equity}% in equity, so at least "
        f"{100 - max_equity}% of any portfolio must be in non-equity holdings such as "
        "debt funds, liquid funds or gold.",
        "This limit applies to all three portfolios. It comes from your questionnaire "
        "and cannot be changed by the optimizer.",
    ]

    return ProfileLimitsResponse(
        user_id=user_id,
        profile_id=row.id,
        profile_version=row.version,
        scoring_version=row.scoring_version,
        risk_category=category,
        risk_category_label=CATEGORY_LABEL.get(category, category),
        max_equity_pct=max_equity,
        min_non_equity_pct=100 - max_equity,
        investment_budget_inr=float(budget) if budget is not None else None,
        investment_horizon=_code_label(summary.get("investment_horizon")),
        risk_attitude=_code_label(summary.get("risk_attitude")),
        profile_created_at=row.created_at,
        notes=notes,
    )