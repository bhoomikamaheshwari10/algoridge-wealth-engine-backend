from fastapi import APIRouter, Depends, Header, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.security import resolve_user_id
from app.database.connection import get_db
from app.database.models import InvestorProfile
from app.modules.module1_investor_profiling.explanation import generate_explanation
from app.modules.module1_investor_profiling.risk_engine import OPTIONS, assess
from app.modules.module1_investor_profiling.schemas import (
    OptionItem, ProfileRequest, ProfileResponse)

router = APIRouter(prefix="/api/v1", tags=["Module 1 - Investor Profiling"])


def _to_response(row: InvestorProfile) -> dict:
    return {
        "profile_id": row.id,
        "version": row.version,
        **row.result,
        "answers": row.answers,
        "created_at": row.created_at,
    }


@router.get("/options", response_model=dict[str, list[OptionItem]])
def get_options():
    """Allowed values and display labels for every question."""
    return {field: [{"value": v, "label": l} for v, l in items]
            for field, items in OPTIONS.items()}


@router.post("/profile", response_model=ProfileResponse, status_code=201)
def submit_profile(payload: ProfileRequest,
                   authorization: str | None = Header(default=None),
                   db: Session = Depends(get_db)):
    user_id = resolve_user_id(payload.user_id, authorization)
    answers = payload.model_dump(exclude={"user_id"})

    result = assess(answers)                                   # Python decides
    text, source = generate_explanation(result, answers)       # LLM only explains
    result["explanation"] = text
    result["explanation_source"] = source

    last = db.scalar(select(func.max(InvestorProfile.version))
                     .where(InvestorProfile.user_id == user_id))
    row = InvestorProfile(
        user_id=user_id, version=(last or 0) + 1, answers=answers, result=result,
        risk_category=result["risk_category"], score_raw=result["score_raw"],
        scoring_version=result["scoring_version"])
    db.add(row)
    db.commit()
    db.refresh(row)
    return _to_response(row)


@router.get("/profile/{user_id}", response_model=ProfileResponse)
def get_latest_profile(user_id: str,
                       authorization: str | None = Header(default=None),
                       db: Session = Depends(get_db)):
    uid = resolve_user_id(user_id, authorization)
    row = db.scalar(select(InvestorProfile).where(InvestorProfile.user_id == uid)
                    .order_by(InvestorProfile.version.desc()))
    if row is None:
        raise HTTPException(404, "No profile found for this user")
    return _to_response(row)


@router.get("/profile/{user_id}/history", response_model=list[ProfileResponse])
def get_profile_history(user_id: str,
                        authorization: str | None = Header(default=None),
                        db: Session = Depends(get_db)):
    uid = resolve_user_id(user_id, authorization)
    rows = db.scalars(select(InvestorProfile).where(InvestorProfile.user_id == uid)
                      .order_by(InvestorProfile.version)).all()
    return [_to_response(r) for r in rows]