
import pytest
from pydantic import ValidationError

from app.modules.module5_ai_explanations.schemas import (
    ExplanationRequest,
    ExplanationResponse,
    ExplanationSource,
)


def test_valid_general_explanation_request():
    request = ExplanationRequest(
        question="Explain portfolio diversification."
    )

    assert request.question == "Explain portfolio diversification."
    assert request.portfolio_id is None


def test_valid_portfolio_explanation_request():
    request = ExplanationRequest(
        question="Explain my portfolio risk.",
        portfolio_id="portfolio-123",
    )

    assert request.portfolio_id == "portfolio-123"


def test_question_is_trimmed():
    request = ExplanationRequest(
        question="  Explain diversification.  "
    )

    assert request.question == "Explain diversification."


@pytest.mark.parametrize(
    "question",
    ["", "  ", "ab", None],
)
def test_invalid_question_is_rejected(question):
    with pytest.raises(ValidationError):
        ExplanationRequest(question=question)


def test_question_maximum_length():
    with pytest.raises(ValidationError):
        ExplanationRequest(question="x" * 4001)


def test_empty_portfolio_id_is_rejected():
    with pytest.raises(ValidationError):
        ExplanationRequest(
            question="Explain my portfolio.",
            portfolio_id="   ",
        )


def test_extra_request_fields_are_rejected():
    with pytest.raises(ValidationError):
        ExplanationRequest(
            question="Explain diversification.",
            tool_requests=[],
        )


def test_valid_explanation_source():
    source = ExplanationSource(
        source="finance_guide.pdf",
        page=5,
        relevance_score=0.91,
    )

    assert source.source == "finance_guide.pdf"
    assert source.page == 5
    assert source.relevance_score == 0.91


def test_explanation_response_defaults():
    response = ExplanationResponse(
        answer="Diversification spreads exposure."
    )

    assert response.has_portfolio_context is False
    assert response.sources == []
    assert response.portfolio_id is None


def test_explanation_response_with_sources():
    response = ExplanationResponse(
        answer="Portfolio volatility measures variability.",
        portfolio_id="portfolio-123",
        has_portfolio_context=True,
        sources=[
            ExplanationSource(
                source="risk_guide.pdf",
                page=3,
                relevance_score=0.88,
            )
        ],
    )

    assert response.has_portfolio_context is True
    assert len(response.sources) == 1
    assert response.sources[0].page == 3
