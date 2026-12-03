"""Step 6: build the final Lower Risk, Balanced and Growth portfolios.

The 5% minimum-holding rule is applied by setting smaller positive positions'
maximum weights to zero and re-solving. We never delete and renormalize weights.
"""
from dataclasses import replace
from datetime import datetime, timezone
from typing import Callable, Dict, List

import numpy as np

from app.modules.module2_market_analysis.calculations.returns import DAYS_PER_YEAR
from app.modules.module2_market_analysis.services.history_service import DISCLAIMER
from app.modules.module3_portfolio_optimization.asset_classes import check_feasibility
from app.modules.module3_portfolio_optimization.estimates_service import load_estimation_inputs
from app.modules.module3_portfolio_optimization.estimators import periodic_returns_frame
from app.modules.module3_portfolio_optimization.optimizer_preview_service import build_spec
from app.modules.module3_portfolio_optimization.optimizers import (
    DEFAULT_CVAR_BETA,
    ConstraintSpec,
    OptimizationError,
    binding_constraints,
    portfolio_stats,
    scenario_returns,
    solve_max_return,
    solve_min_variance,
    solve_target_return,
)
from app.modules.module3_portfolio_optimization.schemas import (
    CandidateCheckRequest,
    ProfileLimitsResponse,
)

MIN_HOLDING_WEIGHT = 0.05
HOLDING_EPSILON = 1e-6
MIN_DISPLAY_WEIGHT = 0.0005
BALANCED_RETURN_POSITION = 0.50
GROWTH_RETURN_POSITION = 0.85


def _pct(value: float) -> float:
    return round(float(value) * 100, 2)


def _solve_with_minimum_holding(
    solver: Callable[[ConstraintSpec], np.ndarray],
    spec: ConstraintSpec,
    names: Dict[str, str],
) -> tuple[np.ndarray, ConstraintSpec, List[dict]]:
    """Solve, exclude every positive sub-5% position, and re-solve until stable."""
    max_weights = np.asarray(spec.max_weights, dtype=float).copy()
    working_spec = replace(spec, max_weights=max_weights)
    excluded: List[dict] = []

    for _ in range(len(spec.ids) + 1):
        weights = solver(working_spec)
        small_indices = [
            i for i, weight in enumerate(weights)
            if weight > HOLDING_EPSILON
            and weight < MIN_HOLDING_WEIGHT - HOLDING_EPSILON
        ]

        if not small_indices:
            return weights, working_spec, excluded

        for i in small_indices:
            excluded.append({
                "id": spec.ids[i],
                "name": names[spec.ids[i]],
                "initial_weight_pct": _pct(weights[i]),
                "reason": "Positive allocation was below the 5% minimum holding threshold.",
            })
            max_weights[i] = 0.0

        working_spec = replace(spec, max_weights=max_weights.copy())

    raise OptimizationError(
        "The portfolio did not stabilize after applying the 5% minimum holding rule. "
        "Try adding more eligible candidates."
    )


def _portfolio_result(
    key: str,
    label: str,
    method: str,
    weights: np.ndarray,
    spec: ConstraintSpec,
    mu,
    cov,
    scenarios,
    risk_free: float,
    names: Dict[str, str],
    classes: Dict[str, str],
    max_equity_pct: int,
    excluded: List[dict],
) -> dict:
    stats = portfolio_stats(
        weights, mu, cov, scenarios, spec, risk_free, DEFAULT_CVAR_BETA
    )
    order = np.argsort(-weights)
    holdings = int((weights >= MIN_HOLDING_WEIGHT - HOLDING_EPSILON).sum())
    warnings = []
    if holdings < 3:
        warnings.append(
            "Fewer than 3 holdings remain after applying the 5% minimum holding rule."
        )

    return {
        "key": key,
        "label": label,
        "method": method,
        "weights": [
            {
                "id": spec.ids[i],
                "name": names[spec.ids[i]],
                "asset_class": classes[spec.ids[i]],
                "weight_pct": round(float(weights[i]) * 100, 2),
            }
            for i in order if weights[i] >= MIN_DISPLAY_WEIGHT
        ],
        "expected_return_pct": _pct(stats.expected_return),
        "volatility_pct": _pct(stats.volatility),
        "sharpe_ratio": round(stats.sharpe, 2) if stats.sharpe is not None else None,
        "cvar_95_period_loss_pct": _pct(stats.cvar),
        "equity_pct": _pct(stats.equity_share),
        "gold_commodity_pct": _pct(
            sum(
                weights[i] for i, asset_id in enumerate(spec.ids)
                if classes[asset_id] in ("gold", "commodity")
            )
        ),
        "holdings_count": holdings,
        "effective_holdings": round(stats.effective_holdings, 2),
        "largest_weight_pct": _pct(stats.largest_weight),
        "binding_constraints": binding_constraints(weights, spec),
        "excluded_holdings": excluded,
        "warnings": warnings,
    }


def build_portfolios(
    limits: ProfileLimitsResponse,
    request: CandidateCheckRequest,
    historical_weight: float,
) -> dict:
    """Build the three final portfolios using the same inputs and caps as Step 5."""
    inputs = load_estimation_inputs(request, historical_weight)
    data, tables, risk_free = inputs.data, inputs.tables, inputs.risk_free
    prices = data.prices
    periods_per_year = data.periods_per_year
    ids = list(prices.columns)

    names = {candidate.id: candidate.loaded.metadata.name for candidate in data.candidates}
    classes = {
        candidate.id: candidate.classification.asset_class
        for candidate in data.candidates
    }

    feasibility = check_feasibility(
        limits.max_equity_pct,
        [
            (
                candidate.classification.counts_toward_equity_cap,
                candidate.classification.asset_class,
                candidate.max_weight,
            )
            for candidate in data.candidates
        ],
    )
    if not feasibility["feasible"]:
        raise OptimizationError(
            f"Under your {limits.max_equity_pct}% equity limit this selection can hold at most "
            f"{feasibility['max_investable_pct']}% of the money. Add at least "
            f"{feasibility['extra_non_equity_candidates_needed']} more non-equity candidate(s)."
        )

    mu, cov = tables.blended, tables.shrunk_cov
    base_spec = build_spec(data, limits.max_equity_pct)
    scenarios = scenario_returns(
        periodic_returns_frame(prices), mu, periods_per_year
    )

    # Establish the return range before applying the 5% rule. Balanced and
    # Growth retain their stated targets when small holdings are excluded.
    base_min = solve_min_variance(mu, cov, base_spec)
    base_max = solve_max_return(mu, base_spec)
    min_return = float(mu.values @ base_min)
    max_return = float(mu.values @ base_max)
    return_range = max(0.0, max_return - min_return)

    definitions = [
        (
            "lower_risk",
            "Lower Risk",
            "Minimum-variance optimisation, followed by the 5% minimum holding rule.",
            lambda spec: solve_min_variance(mu, cov, spec),
        ),
        (
            "balanced",
            "Balanced",
            "Lowest-variance portfolio targeting 50% of the return range between "
            "the minimum-variance and maximum-return portfolios.",
            lambda spec: (
                solve_min_variance(mu, cov, spec)
                if return_range <= 1e-6
                else solve_target_return(
                    mu, cov, spec,
                    min_return + BALANCED_RETURN_POSITION * return_range,
                )
            ),
        ),
        (
            "growth",
            "Growth",
            "Lowest-variance portfolio targeting 85% of the return range between "
            "the minimum-variance and maximum-return portfolios.",
            lambda spec: (
                solve_min_variance(mu, cov, spec)
                if return_range <= 1e-6
                else solve_target_return(
                    mu, cov, spec,
                    min_return + GROWTH_RETURN_POSITION * return_range,
                )
            ),
        ),
    ]

    portfolios = []
    for key, label, method, solver in definitions:
        weights, final_spec, excluded = _solve_with_minimum_holding(
            solver, base_spec, names
        )
        portfolios.append(
            _portfolio_result(
                key=key,
                label=label,
                method=method,
                weights=weights,
                spec=final_spec,
                mu=mu,
                cov=cov,
                scenarios=scenarios,
                risk_free=risk_free,
                names=names,
                classes=classes,
                max_equity_pct=limits.max_equity_pct,
                excluded=excluded,
            )
        )

    risk_key = str(limits.risk_category).strip().lower()
    recommended_key = {
        "low": "lower_risk",
        "medium": "balanced",
        "high": "growth",
    }.get(risk_key)

    response_warnings = list(data.warnings)
    if recommended_key is None:
        response_warnings.append(
            "No recommended portfolio was selected because the risk category did not "
            "match low, medium or high."
        )
    response_warnings.append(
        "These portfolios are model outputs based on historical data and estimated returns, "
        "not forecasts or personal investment recommendations."
    )

    window_start, window_end = prices.index[0], prices.index[-1]
    return {
        "user_id": limits.user_id,
        "risk_category": limits.risk_category,
        "risk_category_label": limits.risk_category_label,
        "recommended_portfolio_key": recommended_key,
        "max_equity_pct": limits.max_equity_pct,
        "frequency": data.frequency,
        "periods_per_year": periods_per_year,
        "window": {
            "requested_period": data.requested_period,
            "start_date": window_start.date().isoformat(),
            "end_date": window_end.date().isoformat(),
            "aligned_points": len(prices),
            "return_observations": len(prices) - 1,
            "history_years": round(
                (window_end - window_start).days / DAYS_PER_YEAR, 2
            ),
            "limited_by": data.limited_by,
        },
        "historical_weight": historical_weight,
        "risk_free_rate_pct": _pct(risk_free),
        "constraints": [
            "Fully invested (weights add to 100%), no shorting.",
            "Each holding remains within its individual maximum weight.",
            f"Equity total at most {limits.max_equity_pct}% (Module 1 risk profile).",
            "Combined gold and commodity allocation at most 25%.",
            "Every displayed holding has at least 5% allocation; smaller positive positions "
            "are excluded and the portfolio is re-optimized.",
        ],
        "portfolios": portfolios,
        "warnings": response_warnings,
        "methodology": [
            "Expected returns use the Step 4 blended estimates; risk uses the Step 4 "
            "Ledoit-Wolf shrinkage covariance.",
            "Lower Risk minimizes variance. Balanced and Growth minimize variance subject "
            "to target returns at 50% and 85% of the original feasible return range.",
            "The 5% rule is applied iteratively by setting sub-5% positive positions' "
            "maximum weights to zero and solving again. Weights are never renormalized "
            "after deleting holdings.",
            "All final portfolios are checked against the individual, equity and combined "
            "gold-plus-commodity limits.",
            "CVaR 95% is the average loss in the worst 5% of observed-period scenarios.",
            "effective_holdings = 1 / sum of squared portfolio weights.",
        ],
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "disclaimer": DISCLAIMER,
    }
