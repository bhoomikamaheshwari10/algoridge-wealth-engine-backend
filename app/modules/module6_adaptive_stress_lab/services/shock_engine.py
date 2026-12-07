
"""Apply hypothetical asset-class shocks to a portfolio."""

from dataclasses import dataclass, field
from math import isfinite

from app.modules.module6_adaptive_stress_lab.scenarios.definitions import (
    ScenarioDefinition,
    ScenarioKind,
)


@dataclass
class ShockedHolding:
    asset_id: str
    name: str
    asset_class: str
    weight_pct: float
    shock_pct: float
    baseline_value: float
    stressed_value: float
    profit_loss: float


@dataclass
class HypotheticalShockResult:
    scenario_id: str
    initial_portfolio_value: float
    stressed_portfolio_value: float
    portfolio_profit_loss: float
    portfolio_return_pct: float
    holdings: list[ShockedHolding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def apply_hypothetical_shocks(
    baseline_weights: list[dict],
    scenario: ScenarioDefinition,
    initial_portfolio_value: float = 100_000.0,
) -> HypotheticalShockResult:
    """Calculate portfolio impact using hypothetical asset-class shocks.

    Asset classes without a configured shock are assigned a zero-percent
    shock and explicitly reported in the result notes.
    """

    if scenario.kind != ScenarioKind.HYPOTHETICAL:
        raise ValueError("Only hypothetical scenarios can use the shock engine.")

    if not baseline_weights:
        raise ValueError("Portfolio holdings are required.")

    if (
        not isinstance(initial_portfolio_value, (int, float))
        or isinstance(initial_portfolio_value, bool)
        or not isfinite(initial_portfolio_value)
        or initial_portfolio_value <= 0
    ):
        raise ValueError("Initial portfolio value must be a positive finite number.")

    total_weight = 0.0
    normalized_holdings = []

    for holding in baseline_weights:
        try:
            asset_id = str(holding["id"]).strip()
            name = str(holding.get("name", asset_id)).strip()
            asset_class = str(holding["asset_class"]).strip().lower()
            weight = float(holding["weight_pct"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("Each holding must contain a valid ID, asset class, and weight.")

        if not asset_id or not asset_class:
            raise ValueError("Holding ID and asset class cannot be empty.")

        if not isfinite(weight) or weight < 0 or weight > 100:
            raise ValueError(f"Invalid weight for holding '{asset_id}'.")

        normalized_holdings.append(
            (asset_id, name, asset_class, weight)
        )
        total_weight += weight

    if abs(total_weight - 100.0) > 0.05:
        raise ValueError(
            f"Portfolio weights must total 100%. Received {total_weight:.4f}%."
        )

    shocks = scenario.asset_class_shocks
    notes = []
    result_holdings = []

    stressed_total = 0.0

    for asset_id, name, asset_class, weight in normalized_holdings:
        shock = shocks.get(asset_class, 0.0)

        baseline_value = initial_portfolio_value * weight / 100.0
        stressed_value = baseline_value * (1.0 + shock)
        profit_loss = stressed_value - baseline_value

        stressed_total += stressed_value

        result_holdings.append(
            ShockedHolding(
                asset_id=asset_id,
                name=name,
                asset_class=asset_class,
                weight_pct=weight,
                shock_pct=shock * 100.0,
                baseline_value=baseline_value,
                stressed_value=stressed_value,
                profit_loss=profit_loss,
            )
        )

        if asset_class not in shocks:
            notes.append(
                f"No shock configured for '{asset_class}'. "
                "A zero-percent shock was applied."
            )

    portfolio_profit_loss = stressed_total - initial_portfolio_value
    portfolio_return_pct = (
        portfolio_profit_loss / initial_portfolio_value
    ) * 100.0

    return HypotheticalShockResult(
        scenario_id=scenario.scenario_id,
        initial_portfolio_value=float(initial_portfolio_value),
        stressed_portfolio_value=stressed_total,
        portfolio_profit_loss=portfolio_profit_loss,
        portfolio_return_pct=portfolio_return_pct,
        holdings=result_holdings,
        notes=list(dict.fromkeys(notes)),
    )
