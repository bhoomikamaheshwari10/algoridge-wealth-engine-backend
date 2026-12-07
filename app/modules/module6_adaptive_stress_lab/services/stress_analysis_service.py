
"""Combine historical portfolio stress analysis with CVaR risk metrics."""

from dataclasses import dataclass

from app.modules.module6_adaptive_stress_lab.services.cvar_service import (
    CVaRResult,
    calculate_cvar,
)
from app.modules.module6_adaptive_stress_lab.services.historical_data_service import (
    HistoricalScenarioData,
)
from app.modules.module6_adaptive_stress_lab.services.stress_calculation_service import (
    HistoricalStressResult,
    calculate_historical_portfolio_stress,
)


@dataclass
class HistoricalStressAnalysis:
    stress_result: HistoricalStressResult
    cvar_95: CVaRResult
    cvar_99: CVaRResult
    notes: list[str]


def analyze_historical_stress(
    historical_data: HistoricalScenarioData,
    baseline_weights: list[dict],
    initial_portfolio_value: float = 100_000.0,
) -> HistoricalStressAnalysis:
    """Calculate historical stress performance and downside risk."""

    stress_result = calculate_historical_portfolio_stress(
        historical_data=historical_data,
        baseline_weights=baseline_weights,
        initial_portfolio_value=initial_portfolio_value,
    )

    cvar_95 = calculate_cvar(
        stress_result.portfolio_returns,
        confidence_level=0.95,
    )

    cvar_99 = calculate_cvar(
        stress_result.portfolio_returns,
        confidence_level=0.99,
    )

    notes = list(stress_result.notes)

    notes.extend([
        "VaR and CVaR are calculated from historical periodic portfolio returns.",
        "CVaR represents the average loss in the empirical tail beyond the VaR threshold.",
        "Historical CVaR is not a forecast or a guarantee of future losses.",
    ])

    return HistoricalStressAnalysis(
        stress_result=stress_result,
        cvar_95=cvar_95,
        cvar_99=cvar_99,
        notes=notes,
    )
