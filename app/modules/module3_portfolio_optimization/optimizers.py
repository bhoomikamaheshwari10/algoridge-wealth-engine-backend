"""Portfolio optimizers: mean-variance and CVaR, under the user's limits.

Built on PyPortfolioOpt (EfficientFrontier, EfficientCVaR) and SciPy (linprog).
Every function takes plain pandas/numpy inputs, so it can be tested with tiny
made-up numbers.

Constraints enforced on every solve:
  * fully invested (weights sum to 1), no shorting;
  * each holding at or below its maximum weight;
  * total weight of equity-class holdings at or below the user's cap (Module 1);
  * optional caps on groups of holdings (for example gold).
"""
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from pypfopt import EfficientCVaR, EfficientFrontier
from scipy.optimize import linprog

from app.modules.module2_market_analysis.exceptions import MarketDataError

SOLVER = "CLARABEL"          # accurate interior-point solver, installed with cvxpy
ZERO_CUTOFF = 1e-5           # weights below this are treated as exactly zero
CHECK_TOLERANCE = 1e-4       # allowed numerical slack when verifying constraints
DEFAULT_CVAR_BETA = 0.95


class OptimizationError(MarketDataError):
    status_code = 422
    error_code = "optimization_failed"


@dataclass
class ConstraintSpec:
    ids: List[str]
    max_weights: np.ndarray                  # upper bound per asset (0 to 1)
    equity_mask: np.ndarray                  # 1.0 where the asset counts toward the equity cap
    max_equity: float                        # for example 0.5
    class_masks: Dict[str, np.ndarray] = field(default_factory=dict)
    class_caps: Dict[str, float] = field(default_factory=dict)
    min_weights: Optional[np.ndarray] = None  # lower bounds, default 0

    def lower(self) -> np.ndarray:
        return np.zeros(len(self.ids)) if self.min_weights is None else np.asarray(self.min_weights, float)

    def bounds(self) -> List[tuple]:
        return list(zip(self.lower().tolist(), np.asarray(self.max_weights, float).tolist()))


@dataclass
class PortfolioStats:
    expected_return: float
    volatility: float
    sharpe: Optional[float]
    cvar: float                  # average loss in the worst (1 - beta) of periods
    equity_share: float
    effective_holdings: float
    largest_weight: float


# ---------- helpers ----------

def _apply_constraints(optimizer, spec: ConstraintSpec) -> None:
    equity, cap = np.asarray(spec.equity_mask, float), float(spec.max_equity)
    optimizer.add_constraint(lambda w: equity @ w <= cap)
    for name, mask in spec.class_masks.items():
        mask_array, limit = np.asarray(mask, float), float(spec.class_caps[name])
        optimizer.add_constraint(lambda w, m=mask_array, c=limit: m @ w <= c)


def _finish(weights, spec: ConstraintSpec) -> np.ndarray:
    w = np.asarray(weights, dtype=float).copy()
    w[w < ZERO_CUTOFF] = 0.0
    w = np.minimum(w, np.asarray(spec.max_weights, float))
    verify_constraints(w, spec)
    return w


def verify_constraints(w: np.ndarray, spec: ConstraintSpec) -> None:
    """Safety net: refuse any answer that breaks a limit (beyond tiny numerical slack)."""
    if abs(w.sum() - 1.0) > CHECK_TOLERANCE:
        raise OptimizationError("The optimizer's weights do not add up to 100%.")
    if (w < -CHECK_TOLERANCE).any() or (w > np.asarray(spec.max_weights, float) + CHECK_TOLERANCE).any():
        raise OptimizationError("The optimizer broke a holding limit, so the result was rejected.")
    if float(np.asarray(spec.equity_mask, float) @ w) > spec.max_equity + CHECK_TOLERANCE:
        raise OptimizationError("The optimizer broke the equity limit, so the result was rejected.")
    for name, mask in spec.class_masks.items():
        if float(np.asarray(mask, float) @ w) > spec.class_caps[name] + CHECK_TOLERANCE:
            raise OptimizationError(f"The optimizer broke the {name} limit, so the result was rejected.")


def _solve(build: Callable, spec: ConstraintSpec, run: Callable) -> np.ndarray:
    try:
        optimizer = build()
        _apply_constraints(optimizer, spec)
        run(optimizer)
        return _finish(optimizer.weights, spec)
    except OptimizationError:
        raise
    except Exception as exc:  # noqa: BLE001  (solver, infeasible and value errors)
        raise OptimizationError(
            "No portfolio satisfies all the limits for this selection "
            f"({type(exc).__name__}). Add more candidates, especially debt or gold, or relax a limit."
        )


# ---------- mean-variance ----------

def solve_min_variance(mu: pd.Series, cov: pd.DataFrame, spec: ConstraintSpec) -> np.ndarray:
    return _solve(
        lambda: EfficientFrontier(mu, cov, weight_bounds=spec.bounds(), solver=SOLVER),
        spec,
        lambda ef: ef.min_volatility(),
    )


def solve_target_return(mu: pd.Series, cov: pd.DataFrame, spec: ConstraintSpec, target: float) -> np.ndarray:
    """Lowest-variance portfolio whose expected return is at least `target`."""
    return _solve(
        lambda: EfficientFrontier(mu, cov, weight_bounds=spec.bounds(), solver=SOLVER),
        spec,
        lambda ef: ef.efficient_return(target_return=float(target)),
    )


def solve_max_return(mu: pd.Series, spec: ConstraintSpec) -> np.ndarray:
    """Highest expected return under the limits (a linear program, solved with SciPy)."""
    n = len(spec.ids)
    rows = [np.asarray(spec.equity_mask, float)]
    limits = [float(spec.max_equity)]
    for name, mask in spec.class_masks.items():
        rows.append(np.asarray(mask, float))
        limits.append(float(spec.class_caps[name]))
    result = linprog(
        c=-mu.values, A_ub=np.vstack(rows), b_ub=np.array(limits),
        A_eq=np.ones((1, n)), b_eq=np.array([1.0]), bounds=spec.bounds(), method="highs",
    )
    if not result.success:
        raise OptimizationError(
            "No portfolio satisfies all the limits for this selection. Add more candidates, "
            "especially debt or gold, or relax a limit."
        )
    return _finish(result.x, spec)


# ---------- CVaR ----------

def scenario_returns(returns: pd.DataFrame, mu: pd.Series, periods_per_year: int) -> pd.DataFrame:
    """Historical scenarios re-centred on our expected-return estimates.

    Keeps the real shape of the ups and downs (fat tails, bad weeks) but replaces the
    past average with the estimate used for expected return, so a past bull market
    (for example gold) does not hide that asset's tail risk.
    """
    periodic_mu = (1 + mu) ** (1 / periods_per_year) - 1
    return returns - returns.mean() + periodic_mu.reindex(returns.columns)


def solve_min_cvar(mu: pd.Series, scenarios: pd.DataFrame, spec: ConstraintSpec,
                   beta: float = DEFAULT_CVAR_BETA) -> np.ndarray:
    return _solve(
        lambda: EfficientCVaR(mu, scenarios, beta=beta, weight_bounds=spec.bounds(), solver=SOLVER),
        spec,
        lambda ec: ec.min_cvar(),
    )


def solve_cvar_target_return(mu: pd.Series, scenarios: pd.DataFrame, spec: ConstraintSpec,
                             target: float, beta: float = DEFAULT_CVAR_BETA) -> np.ndarray:
    """Lowest-CVaR portfolio whose expected return is at least `target`."""
    return _solve(
        lambda: EfficientCVaR(mu, scenarios, beta=beta, weight_bounds=spec.bounds(), solver=SOLVER),
        spec,
        lambda ec: ec.efficient_return(target_return=float(target)),
    )


# ---------- measuring a portfolio ----------

def historical_cvar(portfolio_returns: np.ndarray, beta: float = DEFAULT_CVAR_BETA) -> float:
    """Average loss in the worst (1 - beta) share of periods, as a positive number.

    Uses the exact scenario formula (a fractional last scenario is included
    proportionally), the same one the CVaR optimizer minimises.
    """
    losses = np.sort(-np.asarray(portfolio_returns, dtype=float))[::-1]
    tail = (1 - beta) * len(losses)
    whole = int(math.floor(tail + 1e-9))
    fraction = tail - whole
    total = losses[:whole].sum()
    if fraction > 1e-9 and whole < len(losses):
        total += fraction * losses[whole]
    return float(total / tail)


def portfolio_stats(weights: np.ndarray, mu: pd.Series, cov: pd.DataFrame,
                    scenarios: pd.DataFrame, spec: ConstraintSpec, risk_free: float,
                    beta: float = DEFAULT_CVAR_BETA) -> PortfolioStats:
    w = np.asarray(weights, dtype=float)
    expected = float(mu.values @ w)
    volatility = float(np.sqrt(w @ cov.values @ w))
    sharpe = (expected - risk_free) / volatility if volatility > 1e-9 else None
    squares = float((w ** 2).sum())
    return PortfolioStats(
        expected_return=expected,
        volatility=volatility,
        sharpe=sharpe,
        cvar=historical_cvar(scenarios.values @ w, beta),
        equity_share=float(np.asarray(spec.equity_mask, float) @ w),
        effective_holdings=1.0 / squares if squares > 0 else 0.0,
        largest_weight=float(w.max()),
    )


def binding_constraints(weights: np.ndarray, spec: ConstraintSpec, tol: float = 1e-4) -> List[str]:
    """Which limits are touching? Codes: equity_cap, class_cap:<name>, max_weight:<id>."""
    w = np.asarray(weights, dtype=float)
    found: List[str] = []
    if float(np.asarray(spec.equity_mask, float) @ w) >= spec.max_equity - tol:
        found.append("equity_cap")
    for name, mask in spec.class_masks.items():
        if float(np.asarray(mask, float) @ w) >= spec.class_caps[name] - tol:
            found.append(f"class_cap:{name}")
    for asset_id, weight, high in zip(spec.ids, w, np.asarray(spec.max_weights, float)):
        if high > 0 and weight >= high - tol:
            found.append(f"max_weight:{asset_id}")
    return found