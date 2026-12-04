
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field, ConfigDict


class PortfolioHoldingInput(BaseModel):
    id: str = Field(min_length=3, max_length=100)
    name: str = Field(min_length=1, max_length=150)
    asset_class: str = Field(min_length=1, max_length=30)
    weight_pct: float = Field(gt=0, le=100)

class CandidateRefInput(BaseModel):
    asset_type: str = Field(min_length=1, max_length=30)
    symbol: str = Field(min_length=1, max_length=100)


class SavePortfolioRequest(BaseModel):
    name: str = Field(default="My Portfolio", min_length=1, max_length=100)

    selected_portfolio_key: str = Field(min_length=1, max_length=50)
    selected_portfolio_label: str = Field(min_length=1, max_length=100)

    candidates: List[CandidateRefInput] = Field(min_length=3, max_length=15)

    weights: List[PortfolioHoldingInput] = Field(min_length=1, max_length=15)

    initial_investment_amount: Optional[float] = Field(
        default=None, gt=0
    )

    period: str = Field(default="1y", pattern=r"^(1y|3y|5y|10y|max)$")
    frequency: str = Field(default="daily", pattern=r"^(daily|weekly|monthly)$")


class SavedPortfolioResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    name: str
    selected_portfolio_key: str
    selected_portfolio_label: str
    baseline_weights: list
    initial_investment_amount: Optional[float]
    period: str
    frequency: str
    is_active: bool
    created_at: datetime


class PortfolioListResponse(BaseModel):
    total: int
    portfolios: List[SavedPortfolioResponse]


class MonitoringResponse(BaseModel):
    portfolio_id: str
    portfolio_name: str
    current_value: Optional[float]
    total_return_pct: Optional[float]
    annualized_volatility_pct: Optional[float]
    concentration_hhi: Optional[float]
    largest_holding_pct: Optional[float]
    current_weights: list
    holdings_performance: list
    data_as_of: datetime
    warnings: List[str]


class RiskAlertResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    portfolio_id: str
    alert_type: str
    severity: str
    title: str
    message: str
    metric_value: Optional[float]
    threshold_value: Optional[float]
    is_read: bool
    is_active: bool
    resolved_at: Optional[datetime]
    created_at: datetime

class RiskAlertListResponse(BaseModel):
    total: int
    alerts: List[RiskAlertResponse]

class SnapshotHistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    portfolio_id: str
    current_value: Optional[float]
    total_return_pct: Optional[float]
    annualized_volatility_pct: Optional[float]
    concentration_hhi: Optional[float]
    largest_holding_pct: Optional[float]
    current_weights: list
    holdings_performance: list
    data_as_of: datetime
    created_at: datetime


class SnapshotHistoryResponse(BaseModel):
    total: int
    snapshots: List[SnapshotHistoryItem]
