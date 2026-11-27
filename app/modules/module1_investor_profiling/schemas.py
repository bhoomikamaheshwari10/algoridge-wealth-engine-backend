from datetime import datetime
from typing import Literal, Optional, Union

from pydantic import BaseModel, Field


class ProfileRequest(BaseModel):
    # Dev auth mode: required. Google auth mode: ignored/optional (taken from the token).
    user_id: Optional[str] = Field(default=None, min_length=1, max_length=128)

    age: int = Field(ge=18, le=80)
    employment_type: Literal["student", "salaried", "self_employed", "retired"]
    dependents: int = Field(ge=0, le=10)
    monthly_income: Literal["under_25k", "25k_50k", "50k_1l", "1l_2l", "above_2l"]
    emergency_fund: Literal["none", "under_3m", "3_6m", "over_6m"]
    loan_status: Literal["none", "small", "moderate", "heavy"]
    investment_budget: float = Field(ge=1000)
    financial_goal: Literal["long_term_wealth", "retirement", "house_or_car",
                            "child_education", "short_term_savings"]
    investment_duration: Literal["under_1", "1_3", "3_5", "5_10", "over_10"]
    market_reaction: Literal["sell_all", "sell_some", "hold", "buy_more"]
    acceptable_loss: Literal[5, 10, 20, 30]
    investment_experience: Literal["never", "fd_only", "mutual_funds_gold", "stocks"]


class CapOut(BaseModel):
    code: str
    maximum_category: str
    reason: str


class FlagOut(BaseModel):
    code: str
    message: str


class CodeLabel(BaseModel):
    code: Union[str, int]
    label: str


class ProfileSummary(BaseModel):
    investment_horizon: CodeLabel
    investment_experience: CodeLabel
    risk_attitude: CodeLabel


class ProfileResponse(BaseModel):
    profile_id: str
    version: int
    scoring_version: str
    score_raw: Union[int, float]
    score_category: str
    score_category_label: str
    risk_category: str
    risk_category_label: str
    caps_applied: list[CapOut]
    flags: list[FlagOut]
    explanation: str
    explanation_source: str          # "template" or "llm"
    investment_budget_inr: float
    budget_to_annual_income_ratio: float
    profile_summary: ProfileSummary
    breakdown: dict[str, Union[int, float]]
    max_equity_pct: int
    answers: dict
    created_at: datetime


class OptionItem(BaseModel):
    value: Union[str, int]
    label: str