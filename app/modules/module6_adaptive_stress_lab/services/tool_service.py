
"""Safe, compact tool interface for Module 6 stress analysis."""

from typing import Any

from app.modules.module6_adaptive_stress_lab.agent.graph import (
    run_stress_analysis,
)


def _serialize_historical_result(result: Any) -> dict:
    """Serialize historical results without exposing pandas objects."""

    return {
        "scenario_id": result.scenario_id,
        "initial_portfolio_value": result.initial_portfolio_value,
        "ending_portfolio_value": result.ending_portfolio_value,
        "total_profit_loss": result.total_profit_loss,
        "total_return_pct": result.total_return_pct,
        "holding_contributions": result.holding_contributions,
        "notes": result.notes,
    }


def _serialize_hypothetical_result(result: Any) -> dict:
    """Serialize hypothetical shock results."""

    return {
        "scenario_id": result.scenario_id,
        "initial_portfolio_value": result.initial_portfolio_value,
        "stressed_portfolio_value": result.stressed_portfolio_value,
        "portfolio_profit_loss": result.portfolio_profit_loss,
        "portfolio_return_pct": result.portfolio_return_pct,
        "holdings": [
            {
                "asset_id": holding.asset_id,
                "name": holding.name,
                "asset_class": holding.asset_class,
                "weight_pct": holding.weight_pct,
                "shock_pct": holding.shock_pct,
                "baseline_value": holding.baseline_value,
                "stressed_value": holding.stressed_value,
                "profit_loss": holding.profit_loss,
            }
            for holding in result.holdings
        ],
        "notes": result.notes,
    }


def _serialize_portfolio_result(result: Any, scenario_kind: str) -> dict:
    """Serialize the correct result type."""

    if scenario_kind == "historical":
        return _serialize_historical_result(result)

    return _serialize_hypothetical_result(result)


def _serialize_cvar(result: Any) -> dict | None:
    """Serialize CVaR metrics."""

    if result is None:
        return None

    return {
        "confidence_level": result.confidence_level,
        "value_at_risk_pct": result.value_at_risk_pct,
        "conditional_value_at_risk_pct": (
            result.conditional_value_at_risk_pct
        ),
        "observations": result.observations,
        "tail_observations": result.tail_observations,
        "method": result.method,
    }


def run_stress_lab_tool(
    scenario_id: str,
    baseline_weights: list[dict],
    alternative_weights: list[dict] | None = None,
    initial_portfolio_value: float = 100_000.0,
    frequency: str = "daily",
) -> dict:
    """
    Run Module 6 stress analysis and return an AI-friendly result.

    Portfolio weights must be supplied by trusted, authenticated
    backend orchestration. Do not accept arbitrary client tool requests.
    """

    result = run_stress_analysis(
        scenario_id=scenario_id,
        baseline_weights=baseline_weights,
        alternative_weights=alternative_weights,
        initial_portfolio_value=initial_portfolio_value,
        frequency=frequency,
    )

    scenario = result["scenario"]
    scenario_kind = scenario.kind.value

    response = {
        "scenario": {
            "scenario_id": scenario.scenario_id,
            "name": scenario.name,
            "description": scenario.description,
            "kind": scenario_kind,
        },
        "baseline_result": _serialize_portfolio_result(
            result["baseline_result"],
            scenario_kind,
        ),
        "cvar_95": _serialize_cvar(result.get("cvar_95")),
        "cvar_99": _serialize_cvar(result.get("cvar_99")),
        "comparison": None,
        "notes": result.get("notes", []),
        "interpretation_limitations": [
            "Results are historical simulations or hypothetical shocks.",
            "They are not forecasts or guarantees of future performance.",
            "Historical simulations exclude taxes, fees, and external cash flows.",
            "Hypothetical scenarios depend on the configured shock assumptions.",
            "These results are educational analysis, not personalized investment instructions.",
        ],
    }

    comparison = result.get("comparison_result")

    if comparison is not None:
        response["comparison"] = {
            "scenario_id": comparison.scenario_id,
            "scenario_kind": comparison.scenario_kind,
            "baseline_return_pct": comparison.baseline_return_pct,
            "alternative_return_pct": comparison.alternative_return_pct,
            "return_difference_pct": comparison.return_difference_pct,
            "baseline_profit_loss": comparison.baseline_profit_loss,
            "alternative_profit_loss": comparison.alternative_profit_loss,
            "profit_loss_difference": comparison.profit_loss_difference,
            "baseline_result": _serialize_portfolio_result(
                comparison.baseline_result,
                scenario_kind,
            ),
            "alternative_result": _serialize_portfolio_result(
                comparison.alternative_result,
                scenario_kind,
            ),
            "notes": comparison.notes,
        }

    return response
