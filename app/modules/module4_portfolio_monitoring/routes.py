
import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from sqlalchemy.orm import Session

from app.core.security import resolve_user_id
from app.database.connection import get_db
from app.modules.module4_portfolio_monitoring.monitoring_service import (
    monitor_saved_portfolio,
)
from app.modules.module4_portfolio_monitoring.portfolio_service import (
    save_selected_portfolio,
    get_user_portfolios,
    get_user_portfolio,
    deactivate_user_portfolio,
)
from app.modules.module4_portfolio_monitoring.schemas import (
    SavePortfolioRequest,
    SavedPortfolioResponse,
    PortfolioListResponse,
    MonitoringResponse,
    RiskAlertResponse,

)
from app.modules.module2_market_analysis.exceptions import (
    DataUnavailableError,
    InsufficientDataError,
    InvalidRequestError,
)
from app.modules.module4_portfolio_monitoring.risk_alert_service import (
    generate_risk_alerts,
)
from app.modules.module4_portfolio_monitoring.monitoring_history_service import (
    get_portfolio_snapshots,
    get_portfolio_alerts,
    mark_alert_as_read
)
from app.modules.module4_portfolio_monitoring.schemas import (
    SnapshotHistoryResponse,
    RiskAlertListResponse,
)
logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/monitoring",
    tags=["Module 4 - Portfolio Risk & Monitoring"],
)


@router.post(
    "/portfolios",
    response_model=SavedPortfolioResponse,
    status_code=201,
    summary="Save a selected portfolio for monitoring",
)
def save_portfolio(
    payload: SavePortfolioRequest,
    user_id: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    uid = resolve_user_id(user_id, authorization)

    try:
        return save_selected_portfolio(db, uid, payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        db.rollback()
        logger.exception("Failed to save selected portfolio")
        raise HTTPException(
            status_code=500,
            detail="Unable to save portfolio."
        )


@router.get(
    "/portfolios",
    response_model=PortfolioListResponse,
    summary="List the user's saved portfolios",
)
def list_portfolios(
        user_id: str | None = Query(default=None),
        authorization: str | None = Header(default=None),
        db: Session = Depends(get_db),
):
    uid = resolve_user_id(user_id, authorization)
    portfolios = get_user_portfolios(db, uid)

    return {
        "total": len(portfolios),
        "portfolios": portfolios,
    }


@router.get(
    "/portfolios/{portfolio_id}",
    response_model=SavedPortfolioResponse,
    summary="Get one saved portfolio",
)
def get_portfolio(
    portfolio_id: str,
    user_id: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    uid = resolve_user_id(user_id, authorization)

    portfolio = get_user_portfolio(db, uid, portfolio_id)

    if portfolio is None:
        raise HTTPException(
            status_code=404,
            detail="Portfolio not found."
        )

    return portfolio

@router.post(
    "/portfolios/{portfolio_id}/monitor",
    response_model=MonitoringResponse,
)
def monitor_portfolio(
    portfolio_id: str,
    user_id: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    uid = resolve_user_id(user_id, authorization)

    portfolio = get_user_portfolio(db, uid, portfolio_id)

    if portfolio is None:
        raise HTTPException(
            status_code=404,
            detail="Portfolio not found.",
        )

    if not portfolio.is_active:
        raise HTTPException(
            status_code=400,
            detail="This portfolio is inactive.",
        )

    try:
        monitoring_result = monitor_saved_portfolio(db, portfolio)

        alerts = generate_risk_alerts(
            db=db,
            portfolio=portfolio,
            monitoring_result=monitoring_result,
        )

        monitoring_result["warnings"].append(
            f"{len(alerts)} new risk alert(s) generated."
        )

        return monitoring_result

    except (
        ValueError,
        InvalidRequestError,
        InsufficientDataError,
        DataUnavailableError,
    ) as exc:
        db.rollback()
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        )

    except Exception:
        db.rollback()
        logger.exception("Portfolio monitoring failed.")
        raise HTTPException(
            status_code=500,
            detail="Unable to monitor this portfolio right now.",
        )

@router.get(
    "/portfolios/{portfolio_id}/history",
    response_model=SnapshotHistoryResponse,
)
def portfolio_monitoring_history(
    portfolio_id: str,
    user_id: str | None = Query(default=None),
authorization: str | None = Header(default=None),
    limit: int = Query(default=30, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    uid = resolve_user_id(user_id, authorization)

    portfolio = get_user_portfolio(db, uid, portfolio_id)

    if portfolio is None:
        raise HTTPException(status_code=404, detail="Portfolio not found.")

    total, snapshots = get_portfolio_snapshots(
        db=db,
        user_id=uid,
        portfolio_id=portfolio_id,
        limit=limit,
        offset=offset,
    )

    return {
        "total": total,
        "snapshots": snapshots,
    }

@router.get(
    "/portfolios/{portfolio_id}/alerts",
    response_model=RiskAlertListResponse,
)
def portfolio_risk_alerts(
    portfolio_id: str,
    user_id: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
    unread_only: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    uid = resolve_user_id(user_id, authorization)

    portfolio = get_user_portfolio(db, uid, portfolio_id)

    if portfolio is None:
        raise HTTPException(status_code=404, detail="Portfolio not found.")

    total, alerts = get_portfolio_alerts(
        db=db,
        user_id=uid,
        portfolio_id=portfolio_id,
        unread_only=unread_only,
        limit=limit,
        offset=offset,
    )

    return {
        "total": total,
        "alerts": alerts,
    }

@router.patch(
    "/alerts/{alert_id}/read",
    response_model=RiskAlertResponse,
)
def mark_risk_alert_read(
    alert_id: str,
    user_id: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    uid = resolve_user_id(user_id, authorization)

    alert = mark_alert_as_read(
        db=db,
        user_id=uid,
        alert_id=alert_id,
    )

    if alert is None:
        raise HTTPException(
            status_code=404,
            detail="Alert not found.",
        )

    return alert

@router.delete(
    "/portfolios/{portfolio_id}",
    response_model=SavedPortfolioResponse,
)
def deactivate_portfolio(
    portfolio_id: str,
    user_id: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    uid = resolve_user_id(user_id, authorization)
    portfolio = deactivate_user_portfolio(
        db=db,
        user_id=uid,
        portfolio_id=portfolio_id,
    )

    if portfolio is None:
        raise HTTPException(
            status_code=404,
            detail="Portfolio not found.",
        )

    return portfolio
