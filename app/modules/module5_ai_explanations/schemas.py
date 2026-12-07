
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ExplanationRequest(BaseModel):
    """Request for a general or portfolio-specific explanation."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=3,
        max_length=4000,
        description="The financial question to explain.",
    )

    portfolio_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Optional saved portfolio identifier.",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if len(value) < 3:
            raise ValueError("Question must contain at least 3 characters.")

        return value

    @field_validator("portfolio_id")
    @classmethod
    def validate_portfolio_id(
        cls,
        value: Optional[str],
    ) -> Optional[str]:
        if value is not None:
            value = value.strip()

            if not value:
                raise ValueError("Portfolio ID cannot be empty.")

        return value


class ExplanationSource(BaseModel):
    """Reference to a retrieved financial knowledge document."""

    source: str
    page: Optional[int] = None
    relevance_score: Optional[float] = None


class ExplanationResponse(BaseModel):
    """Structured response from the AI explanation agent."""

    answer: str
    portfolio_id: Optional[str] = None
    has_portfolio_context: bool = False
    sources: list[ExplanationSource] = Field(default_factory=list)
