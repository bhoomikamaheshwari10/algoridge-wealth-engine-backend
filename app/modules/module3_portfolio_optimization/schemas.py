"""Request/response shapes for Module 3 (Portfolio Optimization)."""
from datetime import datetime
from typing import List, Optional, Union

from pydantic import BaseModel, Field

from app.modules.module2_market_analysis.schemas import AssetType, SeriesKind


class CodeLabelOut(BaseModel):
    code: Union[str, int]
    label: str


class ProfileLimitsResponse(BaseModel):
    user_id: str
    profile_id: str
    profile_version: int
    scoring_version: str
    risk_category: str
    risk_category_label: str
    max_equity_pct: int
    min_non_equity_pct: int
    investment_budget_inr: Optional[float] = None
    investment_horizon: Optional[CodeLabelOut] = None
    risk_attitude: Optional[CodeLabelOut] = None
    profile_created_at: datetime
    notes: List[str]


# ---------- Step 3: candidates ----------

class CandidateRef(BaseModel):
    asset_type: AssetType
    symbol: str = Field(
        min_length=1,
        max_length=30,
        pattern=r"^[A-Za-z0-9.\-^=&_]+$",
        description="Symbol or scheme code, exactly as returned by Module 2 search",
    )


class CandidateCheckRequest(BaseModel):
    candidates: List[CandidateRef] = Field(min_length=3, max_length=15)
    period: str = Field(default="5y", description="1y, 3y, 5y, 10y or max")
    frequency: str = Field(default="weekly", description="daily, weekly or monthly")

    model_config = {
        "json_schema_extra": {
            "example": {
                "candidates": [
                    {"asset_type": "stock", "symbol": "TCS.NS"},
                    {"asset_type": "etf", "symbol": "NIFTYBEES.NS"},
                    {"asset_type": "etf", "symbol": "GOLDBEES.NS"},
                ],
                "period": "5y",
                "frequency": "weekly",
            }
        }
    }


class CandidateInfo(BaseModel):
    id: str = Field(description="asset_type:symbol, used to match this candidate everywhere")
    identifier: str
    name: str
    asset_type: AssetType
    series_kind: SeriesKind
    asset_class: str = Field(description="equity, debt, gold or commodity")
    counts_toward_equity_cap: bool
    classification_basis: str
    currency: Optional[str] = None
    unit: str
    source: str
    latest_price: float
    latest_date: str
    history_start: str
    own_history_years: float
    annualized_return_pct: Optional[float] = Field(
        default=None, description="CAGR over the common window (price/NAV return). Not a forecast."
    )
    annualized_volatility_pct: Optional[float] = None
    max_weight_pct: float
    fractional_units: bool = Field(description="True for mutual funds, which can be bought in fractions")
    notes: List[str]


class CandidateWindow(BaseModel):
    requested_period: str
    start_date: str
    end_date: str
    aligned_points: int
    return_observations: int
    history_years: float
    limited_by: Optional[str] = None


class ClassCount(BaseModel):
    asset_class: str
    count: int
    max_total_weight_pct: float


class FeasibilityInfo(BaseModel):
    max_equity_pct: int
    feasible: bool
    max_investable_pct: float = Field(description="Most of the money this selection can hold under the limits")
    extra_non_equity_candidates_needed: int
    message: str


class CandidateCheckResponse(BaseModel):
    user_id: str
    risk_category: str
    risk_category_label: str
    max_equity_pct: int
    frequency: str
    periods_per_year: int
    window: CandidateWindow
    candidates: List[CandidateInfo]
    class_summary: List[ClassCount]
    feasibility: FeasibilityInfo
    warnings: List[str]
    methodology: List[str]
    retrieved_at: str
    disclaimer: str
    
    # ---------- Step 4: estimates ----------

class MarketProxyInfo(BaseModel):
    identifier: str
    name: str
    annualized_return_pct: float
    risk_free_rate_pct: float
    risk_free_source: str
    market_premium_pct: float = Field(description="Market return minus the risk-free rate")


class EstimateRow(BaseModel):
    id: str
    name: str
    asset_class: str
    historical_return_pct: float = Field(description="Compound annual growth in the window. Not a forecast")
    beta: float = Field(description="Sensitivity to the Nifty 50: 1 moves with the market, 0 is unrelated")
    capm_return_pct: float
    blended_return_pct: float
    historical_minus_capm_pp: float
    volatility_pct: float = Field(description="Annualised, from the shrunk covariance")
    sample_volatility_pct: float


class CovarianceInfo(BaseModel):
    method: str
    shrinkage_intensity: float
    ids: List[str]
    labels: List[str]
    correlation: List[List[Optional[float]]]
    note: str


class EstimatesResponse(BaseModel):
    frequency: str
    periods_per_year: int
    window: CandidateWindow
    default_method: str
    historical_weight: float
    market: MarketProxyInfo
    rows: List[EstimateRow]
    covariance: CovarianceInfo
    warnings: List[str]
    methodology: List[str]
    retrieved_at: str
    disclaimer: str
    
    # ---------- Step 5: optimizer preview ----------

class WeightRow(BaseModel):
    id: str
    name: str
    asset_class: str
    weight_pct: float


class PreviewPortfolio(BaseModel):
    key: str
    label: str
    method: str
    weights: List[WeightRow]
    expected_return_pct: float = Field(description="From the blended estimate. Not a forecast")
    volatility_pct: float
    sharpe_ratio: Optional[float] = None
    cvar_95_weekly_loss_pct: float = Field(
        description="Average loss in the worst 5% of weeks (re-centred scenarios)"
    )
    equity_pct: float
    holdings_count: int
    effective_holdings: float
    largest_weight_pct: float
    binding_constraints: List[str]


class OptimizerPreviewResponse(BaseModel):
    user_id: str
    risk_category: str
    risk_category_label: str
    max_equity_pct: int
    frequency: str
    periods_per_year: int
    window: CandidateWindow
    historical_weight: float
    risk_free_rate_pct: float
    constraints: List[str]
    portfolios: List[PreviewPortfolio]
    warnings: List[str]
    methodology: List[str]
    retrieved_at: str
    disclaimer: str
    
    
# ---------- Step 6: final portfolio builder ----------

class ExcludedHolding(BaseModel):
    id: str
    name: str
    initial_weight_pct: float
    reason: str


class FinalPortfolio(BaseModel):
    key: str
    label: str
    method: str
    weights: List[WeightRow]

    expected_return_pct: float
    volatility_pct: float
    sharpe_ratio: Optional[float] = None
    cvar_95_period_loss_pct: float

    equity_pct: float
    gold_commodity_pct: float

    holdings_count: int
    effective_holdings: float
    largest_weight_pct: float

    binding_constraints: List[str]
    excluded_holdings: List[ExcludedHolding]
    warnings: List[str]


class FinalPortfolioResponse(BaseModel):
    user_id: str
    risk_category: str
    risk_category_label: str
    recommended_portfolio_key: Optional[str] = None

    max_equity_pct: int
    frequency: str
    periods_per_year: int
    window: CandidateWindow

    historical_weight: float
    risk_free_rate_pct: float

    constraints: List[str]
    portfolios: List[FinalPortfolio]

    warnings: List[str]
    methodology: List[str]
    retrieved_at: str
    disclaimer: str
