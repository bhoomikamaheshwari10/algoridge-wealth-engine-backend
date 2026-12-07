"""Pydantic schemas for Module 2 (request/response shapes seen in Swagger)."""
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class AssetType(str, Enum):
    # Market-traded
    STOCK = "stock"
    MUTUAL_FUND = "mutual_fund"
    ETF = "etf"
    GOLD = "gold"
    SILVER = "silver"
    COMMODITY = "commodity"
    REIT = "reit"
    INVIT = "invit"
    CRYPTO = "crypto"
    FOREX = "forex"
    INDEX = "index"
    # Fixed income
    GOVERNMENT_BOND = "government_bond"
    CORPORATE_BOND = "corporate_bond"
    GSEC = "gsec"
    TBILL = "tbill"
    FIXED_DEPOSIT = "fixed_deposit"
    # Long-term / retirement
    PPF = "ppf"
    EPF = "epf"
    NPS = "nps"


class DataFrequency(str, Enum):
    DAILY = "daily"
    MONTHLY = "monthly"
    PERIODIC = "periodic"  # irregular: rates published when they change


class SeriesKind(str, Enum):
    """What the numbers actually ARE. Never mix these up."""
    MARKET_PRICE = "market_price"
    NAV = "nav"
    COMMODITY_PRICE = "commodity_price"
    YIELD = "yield"
    INTEREST_RATE = "interest_rate"


class ComparisonBasis(str, Enum):
    PRICE_RETURN = "price_return"  # returns computed from a price/NAV series
    RATE_LEVEL = "rate_level"      # rates/yields compared as levels, not returns


class ImplementationStatus(str, Enum):
    AVAILABLE = "available"  # a working provider is registered
    PLANNED = "planned"      # defined, but no provider yet


class CategoryInfo(BaseModel):
    id: AssetType
    name: str
    group: str = Field(description="market_traded | fixed_income | long_term")
    description: str
    data_frequency: DataFrequency
    series_kind: SeriesKind
    historical_data_supported: bool
    comparison_supported: bool
    comparison_basis: ComparisonBasis
    geography: str
    primary_source: str
    status: ImplementationStatus = ImplementationStatus.PLANNED
    notes: Optional[str] = Field(
        default=None, description="Data limitations the client should know about"
    )


class CategoriesResponse(BaseModel):
    total: int
    available_count: int
    categories: List[CategoryInfo]
    disclaimer: str

    model_config = {
        "json_schema_extra": {
            "example": {
                "total": 18,
                "available_count": 0,
                "categories": [
                    {
                        "id": "stock",
                        "name": "Stocks / Equities",
                        "group": "market_traded",
                        "description": "Listed company shares.",
                        "data_frequency": "daily",
                        "series_kind": "market_price",
                        "historical_data_supported": True,
                        "comparison_supported": True,
                        "comparison_basis": "price_return",
                        "geography": "India (NSE/BSE) + international",
                        "primary_source": "Yahoo Finance via yfinance",
                        "status": "planned",
                        "notes": "yfinance is unofficial; data may be delayed.",
                    }
                ],
                "disclaimer": "Educational analysis only. Not investment advice.",
            }
        }
    }
    # ---------- Step 4: search + history ----------

class SearchResultItem(BaseModel):
    identifier: str = Field(description="Symbol or scheme code to use in /history")
    name: str
    asset_type: AssetType
    exchange: Optional[str] = None
    market: Optional[str] = None
    currency: Optional[str] = None
    source: Optional[str] = None



class SearchResponse(BaseModel):
    query: str
    asset_type: Optional[AssetType] = None
    count: int
    results: List[SearchResultItem]

    total: int = 0
    limit: int = 15
    offset: int = 0
    has_more: bool = False
    total_is_exact: bool = False



class HistoryPoint(BaseModel):
    date: str = Field(description="YYYY-MM-DD")
    value: float


class DataQuality(BaseModel):
    raw_points: int
    valid_points: int
    dropped_missing: int
    dropped_non_positive: int
    dropped_duplicates: int


class HistoryResponse(BaseModel):
    identifier: str
    name: str
    asset_type: AssetType
    series_kind: SeriesKind
    currency: Optional[str] = None
    unit: str
    source: str
    native_frequency: DataFrequency
    returned_frequency: str
    period: str
    start_date: str
    end_date: str
    first_value: float
    latest_value: float
    latest_date: str
    points_count: int
    data_quality: DataQuality
    notes: List[str]
    retrieved_at: str = Field(description="UTC time this data was fetched")
    data: List[HistoryPoint]
    disclaimer: str
    # ---------- Step 6: single-investment analysis ----------

class AnalysisMetrics(BaseModel):
    total_return_pct: float = Field(description="Total change from first to last value, in %")
    cagr_pct: Optional[float] = Field(
        default=None, description="Compound annual growth rate in %. Null if history is under ~11 months"
    )
    annualized_volatility_pct: Optional[float] = Field(
        default=None, description="Std deviation of periodic returns, annualized, in %"
    )
    max_drawdown_pct: float = Field(description="Worst peak-to-trough fall, in % (negative)")
    max_drawdown_peak_date: str
    max_drawdown_trough_date: str
    max_drawdown_recovery_date: Optional[str] = Field(
        default=None, description="Null if the old peak has not been regained"
    )
    best_period_return_pct: float
    best_period_date: str
    worst_period_return_pct: float
    worst_period_date: str
    positive_periods_pct: float = Field(description="Share of periods with a positive return, in %")
    return_period_unit: str = Field(description="day, week or month")
    periods_per_year_used: int


class DataCoverage(BaseModel):
    requested_period: str
    requested_start_date: Optional[str] = None
    first_data_date: str
    last_data_date: str
    history_years: float
    points_count: int
    shorter_than_requested: bool
    data_quality: DataQuality


class AnalysisResponse(BaseModel):
    analysis_type: str = Field(default="price_return", description="price_return or rate_level")
    identifier: str
    name: str
    asset_type: AssetType
    series_kind: SeriesKind
    currency: Optional[str] = None
    unit: str
    source: str
    native_frequency: DataFrequency
    analysis_frequency: str
    first_value: float
    latest_value: float
    latest_date: str
    metrics: AnalysisMetrics
    coverage: DataCoverage
    methodology: List[str]
    notes: List[str]
    retrieved_at: str
    disclaimer: str
    
    # ---------- Step 7: comparison ----------

class CompareInvestmentRef(BaseModel):
    asset_type: AssetType
    symbol: str = Field(
        min_length=1,
        max_length=30,
        pattern=r"^[A-Za-z0-9.\-^=&_]+$",
        description="Symbol or scheme code, e.g. TCS.NS or 120503",
    )


class CompareRequest(BaseModel):
    investments: List[CompareInvestmentRef] = Field(min_length=2, max_length=10)
    period: str = Field(default="5y", description="1y, 3y, 5y, 10y or max")
    frequency: str = Field(default="monthly", description="daily, weekly or monthly")

    model_config = {
        "json_schema_extra": {
            "example": {
                "investments": [
                    {"asset_type": "stock", "symbol": "TCS.NS"},
                    {"asset_type": "stock", "symbol": "INFY.NS"},
                    {"asset_type": "stock", "symbol": "RELIANCE.NS"},
                ],
                "period": "5y",
                "frequency": "monthly",
            }
        }
    }


class ComparisonMetrics(BaseModel):
    total_return_pct: float
    cagr_pct: Optional[float] = Field(
        default=None, description="Null if the common window is under ~11 months"
    )
    annualized_volatility_pct: Optional[float] = None
    max_drawdown_pct: float
    max_drawdown_peak_date: str
    max_drawdown_trough_date: str
    max_drawdown_recovery_date: Optional[str] = None


class CompareInvestmentResult(BaseModel):
    id: str = Field(description="Unique key used in the chart data, e.g. stock:TCS.NS")
    identifier: str
    name: str
    asset_type: AssetType
    series_kind: SeriesKind
    currency: Optional[str] = None
    unit: str
    source: str
    native_frequency: DataFrequency
    history_start: str = Field(
        description="First date of this investment's own history at the comparison "
        "frequency (month-end label when monthly)"
    )
    history_end: str
    first_value: float = Field(description="Value at the start of the common window")
    last_value: float = Field(description="Value at the end of the common window")
    metrics: ComparisonMetrics


class ComparisonWindow(BaseModel):
    requested_period: str
    requested_start_date: Optional[str] = None
    start_date: str
    end_date: str
    aligned_points: int
    history_years: float
    shorter_than_requested: bool
    limited_by: Optional[str] = Field(
        default=None,
        description="id of the investment whose later start date shortened the window",
    )


class NormalizedSeries(BaseModel):
    id: str
    label: str
    values: List[float] = Field(description="One value per date in `dates`, starting at 100")


class PerformanceChart(BaseModel):
    base_value: float
    dates: List[str]
    series: List[NormalizedSeries]


class BarPoint(BaseModel):
    id: str
    label: str
    value: Optional[float] = None


class BarCharts(BaseModel):
    total_return_pct: List[BarPoint]
    annualized_volatility_pct: List[BarPoint]
    max_drawdown_pct: List[BarPoint]


class CorrelationResult(BaseModel):
    ids: List[str]
    labels: List[str]
    matrix: List[List[Optional[float]]] = Field(
        description="matrix[i][j] = correlation between ids[i] and ids[j], from -1 to +1"
    )
    observations: int = Field(description="Number of overlapping return observations used")
    return_frequency: str


class RateInvestmentResult(BaseModel):
    id: str
    identifier: str
    name: str
    asset_type: AssetType
    series_kind: SeriesKind
    currency: Optional[str] = None
    unit: str
    source: str
    native_frequency: DataFrequency
    history_start: str
    history_end: str
    first_rate_pct: float
    latest_rate_pct: float
    average_rate_pct: float = Field(description="Simple average of the rate values in the common window")
    minimum_rate_pct: float
    maximum_rate_pct: float
    change_over_window_pp: float = Field(description="Last rate minus first rate, in percentage points")
    number_of_rate_changes: int
    accrual_total_return_pct: Optional[float] = Field(
        default=None,
        description="Illustration only: growth of 100 at the declared rate over the window. "
        "Null for series where this does not apply",
    )


class RateVsMarketRow(BaseModel):
    market_id: str
    market_label: str
    rate_id: str
    rate_label: str
    market_total_return_pct: float
    market_cagr_pct: Optional[float] = None
    rate_average_pct: float
    rate_accrual_total_return_pct: Optional[float] = None
    cagr_minus_average_rate_pp: Optional[float] = Field(
        default=None, description="Market CAGR minus the average declared rate, in percentage points"
    )


class RateLevelChart(BaseModel):
    dates: List[str]
    series: List[NormalizedSeries] = Field(description="values are the rate in % per year")


class CompareCharts(BaseModel):
    performance: PerformanceChart
    bars: BarCharts
    correlation_matrix: Optional[CorrelationResult] = None
    rate_levels: Optional[RateLevelChart] = None


class CompareResponse(BaseModel):
    period: str
    requested_frequency: str
    comparison_frequency: str
    window: ComparisonWindow
    comparison_type: str = "market"
    investments: List[CompareInvestmentResult]
    rate_investments: List[RateInvestmentResult] = []
    rate_vs_market: List[RateVsMarketRow] = []
    charts: CompareCharts
    warnings: List[str]
    methodology: List[str]
    retrieved_at: str
    disclaimer: str
    
    # ---------- Step 8: standalone correlation ----------

class CorrelationRequest(CompareRequest):
    """Same inputs as /compare: 2 to 10 investments, a period and a frequency."""


class CorrelationPair(BaseModel):
    id_a: str
    label_a: str
    id_b: str
    label_b: str
    correlation: float = Field(description="-1 to +1")
    direction: str = Field(description="positive (move together) or negative (move opposite)")
    strength: str = Field(description="very weak, weak, moderate, strong or very strong")


class CorrelationAnalysisResponse(BaseModel):
    period: str
    comparison_frequency: str
    window: ComparisonWindow
    correlation: CorrelationResult
    pairs: List[CorrelationPair] = Field(description="Sorted from strongest to weakest")
    warnings: List[str]
    methodology: List[str]
    retrieved_at: str
    disclaimer: str
    
    # ---------- Step 12: rate-based analysis ----------

class RateChange(BaseModel):
    date: str
    from_rate_pct: float
    to_rate_pct: float


class RateAnalysisResponse(BaseModel):
    analysis_type: str = Field(default="rate_level", description="price_return or rate_level")
    identifier: str
    name: str
    asset_type: AssetType
    series_kind: SeriesKind
    currency: Optional[str] = None
    unit: str
    source: str
    native_frequency: DataFrequency
    analysis_frequency: str
    latest_rate_pct: float
    latest_date: str
    first_rate_pct: float
    average_rate_pct: float = Field(description="Simple average of the monthly rate values in the window")
    minimum_rate_pct: float
    maximum_rate_pct: float
    change_over_window_pp: float = Field(description="Last rate minus first rate, in percentage points")
    number_of_rate_changes: int
    rate_changes: List[RateChange] = Field(description="The most recent changes (at most 12)")
    coverage: DataCoverage
    methodology: List[str]
    notes: List[str]
    retrieved_at: str
    disclaimer: str