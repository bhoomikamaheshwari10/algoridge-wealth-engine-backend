
"""Typed state shared by the Module 6 stress analysis workflow."""

from typing import Any, TypedDict


class StressLabState(TypedDict, total=False):
    scenario_id: str
    baseline_weights: list[dict[str, Any]]
    alternative_weights: list[dict[str, Any]] | None
    initial_portfolio_value: float
    frequency: str

    scenario: Any
    historical_data: Any
    alternative_historical_data: Any

    baseline_result: Any
    cvar_95: Any
    cvar_99: Any
    comparison_result: Any

    notes: list[str]
    error: str
    
