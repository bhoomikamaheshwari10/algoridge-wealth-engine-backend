
"""Pydantic schemas for Module 6 Adaptive Stress Lab."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class StressAnalysisRequest(BaseModel):
    """Request a stress analysis for a saved portfolio."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str = Field(min_length=1, max_length=64)
    alternative_portfolio_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
    )


class StressAnalysisResponse(BaseModel):
    """AI-friendly, serialized stress analysis response."""

    scenario: dict[str, Any]
    baseline_result: dict[str, Any]
    cvar_95: dict[str, Any] | None = None
    cvar_99: dict[str, Any] | None = None
    comparison: dict[str, Any] | None = None
    notes: list[str] = Field(default_factory=list)
    interpretation_limitations: list[str] = Field(default_factory=list)


class StressScenarioResponse(BaseModel):
    """Description of an available stress scenario."""

    scenario_id: str
    name: str
    description: str
    kind: str


class StressScenarioListResponse(BaseModel):
    """List of available stress scenarios."""

    total: int
    scenarios: list[StressScenarioResponse]
