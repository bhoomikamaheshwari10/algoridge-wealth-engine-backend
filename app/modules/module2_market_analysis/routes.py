import logging
from typing import Optional,Union

from fastapi import APIRouter, HTTPException, Query

from app.modules.module2_market_analysis.catalog import CATEGORIES
from app.modules.module2_market_analysis.exceptions import MarketDataError
from app.modules.module2_market_analysis.schemas import (
    AnalysisResponse,
    AssetType,
    CategoriesResponse,
    CompareRequest,
    CompareResponse,
    CorrelationAnalysisResponse,
    CorrelationRequest,
    HistoryResponse,
    ImplementationStatus,
    RateAnalysisResponse,
    SearchResponse,
    SearchResultItem,
)
from app.modules.module2_market_analysis.services.analysis_service import analyze_investment
from app.modules.module2_market_analysis.services.comparison_service import compare_investments
from app.modules.module2_market_analysis.services.correlation_service import correlate_investments
from app.modules.module2_market_analysis.services.history_service import (
    DISCLAIMER,
    get_history_response,
)
from app.modules.module2_market_analysis.services.registry import is_available
from app.modules.module2_market_analysis.services.search_service import search_investments

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/market-analysis",
    tags=["Module 2 - Market Analysis"],
)

ERROR_RESPONSES = {
    404: {"description": "Investment or data not found"},
    422: {"description": "Invalid input"},
    429: {"description": "Data provider rate limit"},
    501: {"description": "Asset type not supported yet"},
    502: {"description": "Data provider error"},
    504: {"description": "Data provider timeout"},
}

IDENTIFIER_PATTERN = r"^[A-Za-z0-9.\-^=&_]+$"


def _http_error(exc: MarketDataError) -> HTTPException:
    return HTTPException(
        status_code=exc.status_code,
        detail={"error_code": exc.error_code, "message": exc.message},
    )


def _unexpected_error() -> HTTPException:
    return HTTPException(
        status_code=500,
        detail={
            "error_code": "internal_error",
            "message": "Something went wrong on the server. Please try again later.",
        },
    )


@router.get(
    "/categories",
    response_model=CategoriesResponse,
    summary="List supported investment categories",
)
def list_categories():
    """Every investment category, its data frequency, what the numbers
    represent, and whether a working data provider exists yet."""
    items = []
    for cat in CATEGORIES:
        status = (
            ImplementationStatus.AVAILABLE
            if is_available(cat.id)
            else ImplementationStatus.PLANNED
        )
        items.append(cat.model_copy(update={"status": status}))

    return CategoriesResponse(
        total=len(items),
        available_count=sum(1 for c in items if c.status == ImplementationStatus.AVAILABLE),
        categories=items,
        disclaimer=DISCLAIMER,
    )


@router.get(
    "/search",
    response_model=SearchResponse,
    responses=ERROR_RESPONSES,
    summary="Search investments by name, symbol or code",
)

async def search(
    query: str = Query(..., min_length=2, max_length=50, examples=["TCS"]),
    asset_type: Optional[AssetType] = Query(
        None,
        description="Limit the search to one category",
    ),
    limit: int = Query(15, ge=1, le=50),
    offset: int = Query(0, ge=0),
):
    try:
        search_result = await search_investments(
            query,
            asset_type,
            limit + offset + 1,
        )
    except MarketDataError as exc:
        raise _http_error(exc)
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected error in /search")
        raise _unexpected_error()

    page = search_result.results[offset:offset + limit]

    if search_result.total_is_exact:
        has_more = offset + limit < search_result.total
    else:
        has_more = len(search_result.results) > offset + limit

    return SearchResponse(
        query=query,
        asset_type=asset_type,
        count=len(page),
        results=[
            SearchResultItem(
                identifier=item.identifier,
                name=item.name,
                asset_type=item.asset_type,
                exchange=item.exchange,
                market=item.market,
                currency=item.currency,
                source=item.source,
            )
            for item in page
        ],
        total=search_result.total,
        limit=limit,
        offset=offset,
        has_more=has_more,
        total_is_exact=search_result.total_is_exact,
    )

@router.get(
    "/history",
    response_model=HistoryResponse,
    responses=ERROR_RESPONSES,
    summary="Historical prices / NAV / rates for one investment",
)
def history(
    asset_type: AssetType = Query(..., description="e.g. stock"),
    identifier: str = Query(
        ...,
        min_length=1,
        max_length=30,
        pattern=IDENTIFIER_PATTERN,
        description="Symbol or scheme code, e.g. TCS.NS",
        examples=["TCS.NS"],
    ),
    period: str = Query("1y", description="1y, 3y, 5y, 10y or max"),
    frequency: str = Query("daily", description="daily, weekly or monthly"),
):
    try:
        return get_history_response(asset_type, identifier, period, frequency)
    except MarketDataError as exc:
        raise _http_error(exc)
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected error in /history")
        raise _unexpected_error()


@router.get(
    "/analyze",
    response_model=Union[AnalysisResponse, RateAnalysisResponse],
    responses=ERROR_RESPONSES,
    summary="Return, risk and coverage metrics for one investment",
)
def analyze(
    asset_type: AssetType = Query(..., description="e.g. stock or mutual_fund"),
    identifier: str = Query(
        ...,
        min_length=1,
        max_length=30,
        pattern=IDENTIFIER_PATTERN,
        description="Symbol or scheme code, e.g. TCS.NS or 120503",
        examples=["TCS.NS"],
    ),
    period: str = Query("1y", description="1y, 3y, 5y, 10y or max"),
    frequency: str = Query("daily", description="daily, weekly or monthly"),
):
    """Total return, CAGR, volatility, maximum drawdown, best/worst period and
    data coverage, with a plain-English explanation of each formula."""
    try:
        return analyze_investment(asset_type, identifier, period, frequency)
    except MarketDataError as exc:
        raise _http_error(exc)
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected error in /analyze")
        raise _unexpected_error()
    
    

@router.post(
    "/compare",
    response_model=CompareResponse,
    responses=ERROR_RESPONSES,
    summary="Compare several investments",
)
def compare(payload: CompareRequest):
    """Compare 2 to 10 investments over the same dates.

    Returns metrics for each investment, normalized performance lines (base 100),
    bar-chart data for return/volatility/drawdown, a correlation matrix, and
    warnings about currency, data type and history-length differences."""
    try:
        return compare_investments(payload.investments, payload.period, payload.frequency)
    except MarketDataError as exc:
        raise _http_error(exc)
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected error in /compare")
        raise _unexpected_error()
    
    

@router.post(
    "/correlation",
    response_model=CorrelationAnalysisResponse,
    responses=ERROR_RESPONSES,
    summary="Correlation between investments",
)
def correlation(payload: CorrelationRequest):
    """How closely do these investments' periodic returns move together?

    Returns the correlation matrix and a ranked list of pairs with direction and
    strength. Correlation measures historical co-movement only. It does not show
    causation and does not guarantee future diversification."""
    try:
        return correlate_investments(payload.investments, payload.period, payload.frequency)
    except MarketDataError as exc:
        raise _http_error(exc)
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected error in /correlation")
        raise _unexpected_error()