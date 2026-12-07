
"""LangGraph orchestration for Module 6 Adaptive Portfolio Stress Lab."""

import logging
from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from app.modules.module6_adaptive_stress_lab.agent.nodes import (
    StressWorkflowError,
    calculate_stress_node,
    compare_portfolios_node,
    load_scenario_node,
)
from app.modules.module6_adaptive_stress_lab.agent.state import StressLabState

logger = logging.getLogger(__name__)


def build_stress_graph():
    """Build the Module 6 stress analysis workflow."""

    workflow = StateGraph(StressLabState)

    workflow.add_node("load_scenario", load_scenario_node)
    workflow.add_node("calculate_stress", calculate_stress_node)
    workflow.add_node("compare_portfolios", compare_portfolios_node)

    workflow.add_edge(START, "load_scenario")
    workflow.add_edge("load_scenario", "calculate_stress")
    workflow.add_edge("calculate_stress", "compare_portfolios")
    workflow.add_edge("compare_portfolios", END)

    return workflow.compile()


@lru_cache(maxsize=1)
def get_stress_graph():
    """Return the shared production stress analysis graph."""

    return build_stress_graph()


def run_stress_analysis(
    scenario_id: str,
    baseline_weights: list[dict],
    alternative_weights: list[dict] | None = None,
    initial_portfolio_value: float = 100_000.0,
    frequency: str = "daily",
) -> StressLabState:
    """Run the complete historical or hypothetical stress workflow."""

    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise ValueError("A valid scenario ID is required.")

    if not isinstance(baseline_weights, list) or not baseline_weights:
        raise ValueError("Baseline portfolio holdings are required.")

    if alternative_weights is not None and not isinstance(
        alternative_weights, list
    ):
        raise ValueError("Alternative portfolio holdings must be a list.")

    if not isinstance(frequency, str) or not frequency.strip():
        raise ValueError("A valid data frequency is required.")

    initial_state: StressLabState = {
        "scenario_id": scenario_id.strip(),
        "baseline_weights": baseline_weights,
        "alternative_weights": alternative_weights,
        "initial_portfolio_value": initial_portfolio_value,
        "frequency": frequency.strip(),
        "notes": [],
    }

    try:
        return get_stress_graph().invoke(initial_state)

    except StressWorkflowError:
        raise

    except Exception as exc:
        logger.exception("Module 6 stress workflow failed")
        raise StressWorkflowError(
            "Unable to complete the portfolio stress analysis."
        ) from exc
