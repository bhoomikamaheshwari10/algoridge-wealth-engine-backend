
"""FastAPI routes for Module 6 Adaptive Stress Lab."""

import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from sqlalchemy.orm import Session

from app.core.security import resolve_user_id
from app.database.connection import get_db
from app.modules.module4_portfolio_monitoring.portfolio_service import (
    get_user_portfolio,
)
from app.modules.module6_adaptive_stress_lab.agent.graph import (
    StressWorkflowError,
    run_stress_analysis,
)
from app.modules.module6_adaptive_stress_lab.scenarios.definitions import (
    list_scenarios,
)
from app.modules.module6_adaptive_stress_lab.services.tool_service import (
    run_stress_lab_tool,
)
from app.modules.module6_adaptive_stress_lab.schemas import (
    StressAnalysisRequest,
    StressAnalysisResponse,
    StressScenarioListResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/stress",
    tags=["Module 6 - Adaptive Portfolio Stress Lab"],
)


@router.get(
    "/scenarios",
    response_model=StressScenarioListResponse,
    summary="List available stress scenarios",
)
def get_stress_scenarios():
    scenarios = list_scenarios()

    return {
        "total": len(scenarios),
        "scenarios": [
            {
                "scenario_id": scenario.scenario_id,
                "name": scenario.name,
                "description": scenario.description,
                "kind": scenario.kind.value,
            }
            for scenario in scenarios
        ],
    }


@router.post(
    "/portfolios/{portfolio_id}/analyze",
    response_model=StressAnalysisResponse,
    summary="Analyze a saved portfolio under a stress scenario",
)
def analyze_saved_portfolio(
    portfolio_id: str,
    payload: StressAnalysisRequest,
    user_id: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    uid = resolve_user_id(user_id, authorization)

    portfolio = get_user_portfolio(
        db=db,
        user_id=uid,
        portfolio_id=portfolio_id,
    )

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

    alternative_weights = None

    if payload.alternative_portfolio_id:
        if payload.alternative_portfolio_id == portfolio_id:
            raise HTTPException(
                status_code=422,
                detail="Baseline and alternative portfolios must differ.",
            )

        alternative_portfolio = get_user_portfolio(
            db=db,
            user_id=uid,
            portfolio_id=payload.alternative_portfolio_id,
        )

        if alternative_portfolio is None:
            raise HTTPException(
                status_code=404,
                detail="Alternative portfolio not found.",
            )

        if not alternative_portfolio.is_active:
            raise HTTPException(
                status_code=400,
                detail="The alternative portfolio is inactive.",
            )

        alternative_weights = alternative_portfolio.baseline_weights

    try:
        result = run_stress_lab_tool(
            scenario_id=payload.scenario_id,
            baseline_weights=portfolio.baseline_weights,
            alternative_weights=alternative_weights,
            initial_portfolio_value=(
                portfolio.initial_investment_amount or 100_000.0
            ),
            frequency="daily",
        )

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        )

    except StressWorkflowError:
        logger.exception("Module 6 stress workflow failed.")
        raise HTTPException(
            status_code=422,
            detail="Unable to complete the requested stress analysis.",
        )

    except Exception:
        logger.exception("Unexpected Module 6 stress analysis error.")
        raise HTTPException(
            status_code=500,
            detail="Unable to analyze this portfolio right now.",
        )
