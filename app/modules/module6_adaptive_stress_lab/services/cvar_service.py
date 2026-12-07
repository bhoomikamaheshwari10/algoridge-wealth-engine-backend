
"""Calculate historical Value at Risk and Conditional Value at Risk."""

from dataclasses import dataclass
import math

import pandas as pd


@dataclass
class CVaRResult:
    confidence_level: float
    value_at_risk_pct: float
    conditional_value_at_risk_pct: float
    observations: int
    tail_observations: int
    method: str


def calculate_cvar(
    returns: pd.Series,
    confidence_level: float = 0.95,
) -> CVaRResult:
    """Calculate historical VaR and CVaR from periodic portfolio returns.

    Losses are represented as positive percentages.
    CVaR is the average loss among observations at or beyond the
    empirical VaR loss threshold.
    """

    if not isinstance(returns, pd.Series):
        raise ValueError("Returns must be a pandas Series.")

    if not isinstance(confidence_level, (int, float)) or isinstance(
        confidence_level, bool
    ):
        raise ValueError("Confidence level must be between 0 and 1.")

    if not math.isfinite(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")

    clean_returns = pd.to_numeric(returns, errors="coerce").dropna()

    if len(clean_returns) < 20:
        raise ValueError(
            "At least 20 valid return observations are required for CVaR."
        )

    if not clean_returns.map(math.isfinite).all():
        raise ValueError("Returns contain non-finite values.")

    if (clean_returns < -1.0).any():
        raise ValueError("A portfolio return cannot be below -100%.")

    losses = -clean_returns.astype(float)

    var_loss = float(
        losses.quantile(confidence_level, interpolation="higher")
    )

    tail_losses = losses[losses >= var_loss]

    if tail_losses.empty:
        raise ValueError("Unable to calculate CVaR from the selected observations.")

    cvar_loss = float(tail_losses.mean())

    return CVaRResult(
        confidence_level=float(confidence_level),
        value_at_risk_pct=var_loss * 100.0,
        conditional_value_at_risk_pct=cvar_loss * 100.0,
        observations=len(clean_returns),
        tail_observations=len(tail_losses),
        method="Historical empirical tail average",
    )
