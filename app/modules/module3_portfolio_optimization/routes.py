import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from sqlalchemy.orm import Session

from app.core.security import resolve_user_id
from app.database.connection import get_db
from app.modules.module2_market_analysis.exceptions import MarketDataError
from app.modules.module3_portfolio_optimization.candidate_service import check_candidates
from app.modules.module3_portfolio_optimization.estimates_service import build_estimates
from app.modules.module3_portfolio_optimization.estimators import DEFAULT_HISTORICAL_WEIGHT
from app.modules.module3_portfolio_optimization.optimizer_preview_service import build_preview
from app.modules.module3_portfolio_optimization.profile_bridge import load_profile_limits
from app.modules.module3_portfolio_optimization.portfolio_builder import build_portfolios
from app.modules.module3_portfolio_optimization.optimizers import OptimizationError
from app.modules.module3_portfolio_optimization.schemas import (
    CandidateCheckRequest,
    CandidateCheckResponse,
    EstimatesResponse,
    OptimizerPreviewResponse,
    ProfileLimitsResponse,
    FinalPortfolioResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/portfolio",
    tags=["Module 3 - Portfolio Optimization"],
)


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
    "/constraints",
    response_model=ProfileLimitsResponse,
    summary="Portfolio limits from the user's risk profile (Module 1)",
)
def get_constraints(
    user_id: str | None = Query(default=None, description="Required in dev auth mode"),
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    """The user's risk category, maximum equity share and default budget, read from
    their latest saved Module 1 profile. Module 3 applies these limits to every
    portfolio it builds."""
    uid = resolve_user_id(user_id, authorization)
    return load_profile_limits(db, uid)


@router.post(
    "/candidates/check",
    response_model=CandidateCheckResponse,
    summary="Check a set of candidate investments before optimizing",
)
def check_candidate_set(
    payload: CandidateCheckRequest,
    user_id: str | None = Query(default=None, description="Required in dev auth mode"),
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    """Loads each candidate's history through Module 2, classifies it (equity, debt, gold,
    commodity), shows its weight limit, and checks whether the selection can satisfy the
    user's equity cap."""
    uid = resolve_user_id(user_id, authorization)
    limits = load_profile_limits(db, uid)
    try:
        return check_candidates(limits, payload)
    except MarketDataError as exc:
        raise _http_error(exc)
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected error in /candidates/check")
        raise _unexpected_error()


@router.post(
    "/estimates",
    response_model=EstimatesResponse,
    summary="Expected returns and risk estimates (before optimizing)",
)
def estimates(
    payload: CandidateCheckRequest,
    historical_weight: float = Query(
        DEFAULT_HISTORICAL_WEIGHT, ge=0.0, le=1.0,
        description="Share of the historical estimate in the blend (0 to 1)",
    ),
):
    """The numbers the optimizer will use: historical, CAPM and blended expected returns
    (estimates from past data, not forecasts), betas against the Nifty 50, volatilities and a
    shrunk correlation matrix. Nothing is optimized here."""
    try:
        return build_estimates(payload, historical_weight)
    except MarketDataError as exc:
        raise _http_error(exc)
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected error in /estimates")
        raise _unexpected_error()
    
    

@router.post(
    "/optimizer-preview",
    response_model=OptimizerPreviewResponse,
    summary="Preview of the optimizers under the user's limits (before the three portfolios)",
)
def optimizer_preview(
    payload: CandidateCheckRequest,
    user_id: str | None = Query(default=None, description="Required in dev auth mode"),
    authorization: str | None = Header(default=None),
    historical_weight: float = Query(
        DEFAULT_HISTORICAL_WEIGHT, ge=0.0, le=1.0,
        description="Share of the historical estimate in the blend (0 to 1)",
    ),
    db: Session = Depends(get_db),
):
    """Four portfolios built by the optimizers under the user's Module 1 limits: minimum
    variance, a halfway point, maximum expected return and minimum CVaR. A preview of the
    machinery, not the final three portfolios."""
    uid = resolve_user_id(user_id, authorization)
    limits = load_profile_limits(db, uid)
    try:
        return build_preview(limits, payload, historical_weight)
    except MarketDataError as exc:
        raise _http_error(exc)
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected error in /optimizer-preview")
        raise _unexpected_error()
    
@router.post(
    "/build",
    response_model=FinalPortfolioResponse,
    summary="Build the final Lower Risk, Balanced and Growth portfolios",
)
def build_final_portfolios(
    payload: CandidateCheckRequest,
    user_id: str | None = Query(default=None, description="Required in dev auth mode"),
    authorization: str | None = Header(default=None),
    historical_weight: float = Query(
        DEFAULT_HISTORICAL_WEIGHT, ge=0.0, le=1.0,
        description="Share of the historical estimate in the blend (0 to 1)",
    ),
    db: Session = Depends(get_db),
):
    """Builds the final three portfolios using Module 1 limits and Module 2 market data."""
    uid = resolve_user_id(user_id, authorization)
    limits = load_profile_limits(db, uid)

    try:
        return build_portfolios(limits, payload, historical_weight)
    except MarketDataError as exc:
        raise _http_error(exc)
    except OptimizationError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error_code": "optimization_error",
                "message": str(exc),
            },
        )
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected error in /build")
        raise _unexpected_error()
