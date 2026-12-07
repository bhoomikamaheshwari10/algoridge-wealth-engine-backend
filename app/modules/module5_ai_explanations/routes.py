
import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from sqlalchemy.orm import Session

from app.core.security import resolve_user_id
from app.database.connection import get_db

from app.modules.module5_ai_explanations.schemas import (
    ExplanationRequest,
    ExplanationResponse,
    ExplanationSource,
)
from app.modules.module5_ai_explanations.services.portfolio_context_service import (
    get_portfolio_context,
    PortfolioContextError,
)
from app.modules.module5_ai_explanations.agent.graph import (
    AgentWorkflowError,
    get_agent_graph,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/ai",
    tags=["Module 5 - AI Explanations"],
)


@router.post(
    "/explanations",
    response_model=ExplanationResponse,
    summary="Generate an AI financial explanation",
)
def generate_explanation(
    request: ExplanationRequest,
    user_id: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    """
    Generate a general or portfolio-specific financial explanation.

    Portfolio context is retrieved only after verifying ownership
    through the authenticated user ID.
    """

    uid = resolve_user_id(user_id, authorization)

    portfolio_context = None

    if request.portfolio_id:
        try:
            portfolio_context = get_portfolio_context(
                db=db,
                user_id=uid,
                portfolio_id=request.portfolio_id,
            )

        except PortfolioContextError:
            raise HTTPException(
                status_code=404,
                detail="Portfolio not found.",
            )

        except Exception as exc:
            logger.exception("Unable to retrieve portfolio context")

            raise HTTPException(
                status_code=500,
                detail="Unable to retrieve portfolio information.",
            ) from exc

    try:
        result = get_agent_graph().invoke({
            "question": request.question,
            "portfolio_context": portfolio_context,
            "tool_requests": [],
        })

        answer = result.get("answer")

        if not answer:
            raise AgentWorkflowError(
                "The agent returned an empty explanation."
            )

        documents = result.get("retrieved_documents", [])

        sources = [
            ExplanationSource(
                source=document["source"],
                page=document.get("page"),
                relevance_score=document.get("score"),
            )
            for document in documents
            if document.get("source")
        ]

        return ExplanationResponse(
            answer=answer,
            portfolio_id=request.portfolio_id,
            has_portfolio_context=portfolio_context is not None,
            sources=sources,
        )

    except AgentWorkflowError as exc:
        logger.exception("AI explanation workflow failed")

        raise HTTPException(
            status_code=503,
            detail="AI explanation service is temporarily unavailable.",
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected AI explanation error")

        raise HTTPException(
            status_code=500,
            detail="Unable to generate the explanation.",
        ) from exc
