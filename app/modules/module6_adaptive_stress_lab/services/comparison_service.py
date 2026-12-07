
"""Compare two portfolio allocations under the same stress scenario."""

from dataclasses import dataclass, field

from app.modules.module6_adaptive_stress_lab.scenarios.definitions import (
    ScenarioDefinition,
    ScenarioKind,
)
from app.modules.module6_adaptive_stress_lab.services.historical_data_service import (
    HistoricalScenarioData,
)
from app.modules.module6_adaptive_stress_lab.services.shock_engine import (
    apply_hypothetical_shocks,
)
from app.modules.module6_adaptive_stress_lab.services.stress_calculation_service import (
    calculate_historical_portfolio_stress,
)


@dataclass
class PortfolioComparison:
    scenario_id: str
    scenario_kind: str
    initial_portfolio_value: float
    baseline_result: object
    alternative_result: object
    baseline_return_pct: float
    alternative_return_pct: float
    return_difference_pct: float
    baseline_profit_loss: float
    alternative_profit_loss: float
    profit_loss_difference: float
    notes: list[str] = field(default_factory=list)


def compare_portfolios(
    scenario: ScenarioDefinition,
    baseline_weights: list[dict],
    alternative_weights: list[dict],
    initial_portfolio_value: float = 100_000.0,
    historical_data: HistoricalScenarioData | None = None,
    alternative_historical_data: HistoricalScenarioData | None = None,
) -> PortfolioComparison:
    """Compare baseline and alternative allocations under one scenario."""

    if not baseline_weights or not alternative_weights:
        raise ValueError(
            "Both baseline and alternative portfolios are required."
        )

    if baseline_weights == alternative_weights:
        raise ValueError(
            "Baseline and alternative portfolios must differ."
        )

    if scenario.kind == ScenarioKind.HYPOTHETICAL:
        baseline_result = apply_hypothetical_shocks(
            baseline_weights=baseline_weights,
            scenario=scenario,
            initial_portfolio_value=initial_portfolio_value,
        )

        alternative_result = apply_hypothetical_shocks(
            baseline_weights=alternative_weights,
            scenario=scenario,
            initial_portfolio_value=initial_portfolio_value,
        )

        baseline_return = baseline_result.portfolio_return_pct
        alternative_return = alternative_result.portfolio_return_pct

        baseline_pnl = baseline_result.portfolio_profit_loss
        alternative_pnl = alternative_result.portfolio_profit_loss

        notes = (
            list(baseline_result.notes)
            + list(alternative_result.notes)
        )

    elif scenario.kind == ScenarioKind.HISTORICAL:
        if (
            historical_data is None
            or alternative_historical_data is None
        ):
            raise ValueError(
                "Historical data is required for both portfolios."
            )

        if (
            historical_data.scenario_id != scenario.scenario_id
            or alternative_historical_data.scenario_id != scenario.scenario_id
        ):
            raise ValueError(
                "Historical data does not match the requested scenario."
            )

        baseline_result = calculate_historical_portfolio_stress(
            historical_data=historical_data,
            baseline_weights=baseline_weights,
            initial_portfolio_value=initial_portfolio_value,
        )

        alternative_result = calculate_historical_portfolio_stress(
            historical_data=alternative_historical_data,
            baseline_weights=alternative_weights,
            initial_portfolio_value=initial_portfolio_value,
        )

        baseline_return = baseline_result.total_return_pct
        alternative_return = alternative_result.total_return_pct

        baseline_pnl = baseline_result.total_profit_loss
        alternative_pnl = alternative_result.total_profit_loss

        notes = (
            list(baseline_result.notes)
            + list(alternative_result.notes)
        )

    else:
        raise ValueError("Unsupported scenario kind.")

    return PortfolioComparison(
        scenario_id=scenario.scenario_id,
        scenario_kind=scenario.kind.value,
        initial_portfolio_value=float(initial_portfolio_value),
        baseline_result=baseline_result,
        alternative_result=alternative_result,
        baseline_return_pct=baseline_return,
        alternative_return_pct=alternative_return,
        return_difference_pct=alternative_return - baseline_return,
        baseline_profit_loss=baseline_pnl,
        alternative_profit_loss=alternative_pnl,
        profit_loss_difference=alternative_pnl - baseline_pnl,
        notes=list(dict.fromkeys(notes)),
    )
