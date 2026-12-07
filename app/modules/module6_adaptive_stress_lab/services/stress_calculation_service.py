
"""Calculate portfolio-level returns and losses during historical stress periods."""

from dataclasses import dataclass, field
import math

import pandas as pd

from app.modules.module6_adaptive_stress_lab.services.historical_data_service import (
    HistoricalScenarioData,
)


@dataclass
class HistoricalStressResult:
    scenario_id: str
    initial_portfolio_value: float
    ending_portfolio_value: float
    total_profit_loss: float
    total_return_pct: float
    portfolio_returns: pd.Series
    holding_contributions: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def calculate_historical_portfolio_stress(
    historical_data: HistoricalScenarioData,
    baseline_weights: list[dict],
    initial_portfolio_value: float = 100_000.0,
) -> HistoricalStressResult:
    """Calculate historical portfolio performance using fixed baseline weights.

    The portfolio is periodically rebalanced to its original weights at
    each observation. This is a historical weighted-return simulation,
    not an actual account valuation.
    """

    if not isinstance(initial_portfolio_value, (int, float)) or isinstance(
        initial_portfolio_value, bool
    ):
        raise ValueError("Initial portfolio value must be a positive finite number.")

    if not math.isfinite(initial_portfolio_value) or initial_portfolio_value <= 0:
        raise ValueError("Initial portfolio value must be a positive finite number.")

    if not baseline_weights:
        raise ValueError("Portfolio holdings are required.")

    if historical_data.returns.empty:
        raise ValueError("Historical return data is empty.")

    weights = {}

    for holding in baseline_weights:
        asset_id = str(holding.get("id", "")).strip()

        if not asset_id:
            raise ValueError("Every holding must have an asset ID.")

        if asset_id in weights:
            raise ValueError(f"Duplicate holding '{asset_id}'.")

        try:
            weight = float(holding["weight_pct"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Invalid weight for holding '{asset_id}'.")

        if not math.isfinite(weight) or weight < 0 or weight > 100:
            raise ValueError(f"Invalid weight for holding '{asset_id}'.")

        weights[asset_id] = weight / 100.0

    if abs(sum(weights.values()) - 1.0) > 0.0005:
        raise ValueError("Portfolio weights must total 100%.")

    included_ids = {
        item["id"] for item in historical_data.included_assets
    }
    expected_ids = set(weights)

    if included_ids != expected_ids:
        missing = sorted(expected_ids - included_ids)
        unexpected = sorted(included_ids - expected_ids)

        raise ValueError(
            "Historical data does not cover the complete portfolio. "
            f"Missing: {missing}; unexpected: {unexpected}."
        )

    if historical_data.unavailable_assets:
        raise ValueError(
            "Historical scenario contains unavailable holdings. "
            "A complete portfolio result cannot be calculated."
        )

    if set(historical_data.returns.columns) != expected_ids:
        raise ValueError(
            "Historical return columns do not match portfolio holdings."
        )

    if historical_data.returns.isna().any().any():
        raise ValueError("Historical returns contain missing values.")

    if not historical_data.returns.apply(
        lambda column: column.map(math.isfinite).all()
    ).all():
        raise ValueError("Historical returns contain non-finite values.")

    asset_returns = historical_data.returns[list(weights)]

    weight_series = pd.Series(weights, dtype=float)

    # Weighted portfolio return for each historical interval.
    portfolio_returns = asset_returns.mul(weight_series).sum(axis=1)

    if (portfolio_returns <= -1.0).any():
        raise ValueError("Historical portfolio return cannot be below -100%.")

    # Compound the periodic portfolio returns.
    growth = (1.0 + portfolio_returns).cumprod()

    ending_value = float(initial_portfolio_value * growth.iloc[-1])
    profit_loss = ending_value - initial_portfolio_value
    total_return_pct = (
        (ending_value / initial_portfolio_value) - 1.0
    ) * 100.0

   
    # Contribution to cumulative portfolio profit/loss.
    # This reconciles exactly with the portfolio's compounded P&L
    # under periodic rebalancing to baseline weights.
    holding_contributions = []

    portfolio_growth_before = (
        (1.0 + portfolio_returns).cumprod().shift(1, fill_value=1.0)
    )

    for asset_id, weight in weights.items():
        contribution = (
            initial_portfolio_value
            * weight
            * (
                portfolio_growth_before
                * asset_returns[asset_id]
            ).sum()
        )

        holding_contributions.append({
            "asset_id": asset_id,
            "weight_pct": weight * 100.0,
            "profit_loss": float(contribution),
        })

    notes = [
        "Historical simulation uses fixed baseline weights at each "
        "observation interval.",
        "This assumes periodic rebalancing to baseline weights.",
        "The result excludes taxes, fees, deposits, withdrawals, and "
        "other account-level cash flows.",
        "Historical simulation is not a forecast or investment advice.",
    ]

    return HistoricalStressResult(
        scenario_id=historical_data.scenario_id,
        initial_portfolio_value=float(initial_portfolio_value),
        ending_portfolio_value=ending_value,
        total_profit_loss=profit_loss,
        total_return_pct=total_return_pct,
        portfolio_returns=portfolio_returns,
        holding_contributions=holding_contributions,
        notes=notes,
    )
