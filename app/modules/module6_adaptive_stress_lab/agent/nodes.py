
"""LangGraph nodes for Module 6 adaptive portfolio stress analysis."""

import logging

from app.modules.module6_adaptive_stress_lab.scenarios.definitions import (
    ScenarioKind,
    get_scenario,
)
from app.modules.module6_adaptive_stress_lab.services.historical_data_service import (
    load_historical_scenario_data,
)
from app.modules.module6_adaptive_stress_lab.agent.state import StressLabState

logger = logging.getLogger(__name__)


class StressWorkflowError(Exception):
    """Raised when the stress analysis workflow fails."""



def load_scenario_node(state: StressLabState) -> dict:
    """Resolve the requested scenario and load historical data if needed."""

    scenario_id = state.get("scenario_id")

    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise StressWorkflowError("A valid scenario ID is required.")

    try:
        scenario = get_scenario(scenario_id)
    except (KeyError, ValueError) as exc:
        raise StressWorkflowError(
            f"Unknown stress scenario: {scenario_id}."
        ) from exc

    updates = {
        "scenario": scenario,
        "notes": [],
    }

    if scenario.kind == ScenarioKind.HISTORICAL:
        try:
            historical_data = load_historical_scenario_data(
                baseline_weights=state["baseline_weights"],
                scenario=scenario,
                frequency=state.get("frequency", "daily"),
            )
        except Exception as exc:
            logger.exception(
                "Historical scenario data loading failed: %s",
                scenario_id,
            )
            raise StressWorkflowError(
                "Unable to load sufficient historical scenario data."
            ) from exc

        updates["historical_data"] = historical_data
        updates["notes"] = list(historical_data.notes)

        if historical_data.unavailable_assets:
            updates["notes"].append(
                "Some holdings were unavailable for this historical period. "
                "The complete portfolio cannot be represented unless all "
                "holdings have sufficient supported data."
            )

        alternative_weights = state.get("alternative_weights")

        if alternative_weights:
            try:
                alternative_historical_data = load_historical_scenario_data(
                    baseline_weights=alternative_weights,
                    scenario=scenario,
                    frequency=state.get("frequency", "daily"),
                )
            except Exception as exc:
                logger.exception(
                    "Alternative portfolio historical data loading failed: %s",
                    scenario_id,
                )
                raise StressWorkflowError(
                    "Unable to load historical data for the alternative portfolio."
                ) from exc

            updates["alternative_historical_data"] = (
                alternative_historical_data
            )
            updates["notes"].extend(alternative_historical_data.notes)

    return updates


def compare_portfolios_node(state: StressLabState) -> dict:
    """Compare baseline and alternative portfolios under the same scenario."""

    alternative_weights = state.get("alternative_weights")

    if not alternative_weights:
        return {"comparison_result": None}

    scenario = state.get("scenario")

    if scenario is None:
        raise StressWorkflowError("Scenario must be loaded before comparison.")

    try:
        from app.modules.module6_adaptive_stress_lab.services.comparison_service import (
            compare_portfolios,
        )

        if scenario.kind == ScenarioKind.HISTORICAL:
            result = compare_portfolios(
                scenario=scenario,
                baseline_weights=state["baseline_weights"],
                alternative_weights=alternative_weights,
                initial_portfolio_value=state.get(
                    "initial_portfolio_value", 100_000.0
                ),
                historical_data=state.get("historical_data"),
                alternative_historical_data=state.get(
                    "alternative_historical_data"
                ),
            )
        else:
            result = compare_portfolios(
                scenario=scenario,
                baseline_weights=state["baseline_weights"],
                alternative_weights=alternative_weights,
                initial_portfolio_value=state.get(
                    "initial_portfolio_value", 100_000.0
                ),
            )

        return {
            "comparison_result": result,
            "notes": list(state.get("notes", [])) + result.notes,
        }

    except Exception as exc:
        logger.exception("Portfolio comparison failed")
        raise StressWorkflowError(
            "Unable to compare the baseline and alternative portfolios."
        ) from exc


def calculate_stress_node(state: StressLabState) -> dict:
    """Calculate historical or hypothetical portfolio stress metrics."""

    scenario = state.get("scenario")
    baseline_weights = state.get("baseline_weights")
    initial_value = state.get("initial_portfolio_value", 100_000.0)

    if scenario is None:
        raise StressWorkflowError("Scenario must be loaded before calculation.")

    if not baseline_weights:
        raise StressWorkflowError("Portfolio holdings are required.")

    try:
        if scenario.kind == ScenarioKind.HISTORICAL:
            from app.modules.module6_adaptive_stress_lab.services.stress_analysis_service import (
                analyze_historical_stress,
            )

            analysis = analyze_historical_stress(
                historical_data=state["historical_data"],
                baseline_weights=baseline_weights,
                initial_portfolio_value=initial_value,
            )

            return {
                "baseline_result": analysis.stress_result,
                "cvar_95": analysis.cvar_95,
                "cvar_99": analysis.cvar_99,
                "notes": list(state.get("notes", [])) + analysis.notes,
            }

        if scenario.kind == ScenarioKind.HYPOTHETICAL:
            from app.modules.module6_adaptive_stress_lab.services.shock_engine import (
                apply_hypothetical_shocks,
            )

            result = apply_hypothetical_shocks(
                baseline_weights=baseline_weights,
                scenario=scenario,
                initial_portfolio_value=initial_value,
            )

            return {
                "baseline_result": result,
                "notes": list(state.get("notes", [])) + result.notes,
            }

        raise StressWorkflowError("Unsupported scenario type.")

    except StressWorkflowError:
        raise
    except Exception as exc:
        logger.exception("Stress calculation failed")
        raise StressWorkflowError(
            "Unable to calculate portfolio stress metrics."
        ) from exc
