"""Step 5: a preview of what the optimizers produce, before the three portfolios are built.

Shows four portfolios under the user's limits: minimum variance, a point halfway along the
frontier, maximum expected return, and minimum CVaR.
"""
from datetime import datetime, timezone
from typing import Dict, List

import numpy as np

from app.modules.module2_market_analysis.calculations.returns import DAYS_PER_YEAR
from app.modules.module2_market_analysis.services.history_service import DISCLAIMER
from app.modules.module3_portfolio_optimization.asset_classes import (
    GOLD,
    COMMODITY,
    MAX_GOLD_COMMODITY_WEIGHT,
    check_feasibility,
)
from app.modules.module3_portfolio_optimization.estimates_service import load_estimation_inputs
from app.modules.module3_portfolio_optimization.estimators import periodic_returns_frame
from app.modules.module3_portfolio_optimization.optimizers import (
    DEFAULT_CVAR_BETA,
    ConstraintSpec,
    OptimizationError,
    binding_constraints,
    portfolio_stats,
    scenario_returns,
    solve_max_return,
    solve_min_cvar,
    solve_min_variance,
    solve_target_return,
)
from app.modules.module3_portfolio_optimization.schemas import (
    CandidateCheckRequest,
    CandidateWindow,
    OptimizerPreviewResponse,
    PreviewPortfolio,
    ProfileLimitsResponse,
    WeightRow,
)

HOLDING_THRESHOLD = 0.005   # a weight of at least 0.5% counts as a holding
MIDPOINT = 0.5
MIN_SHOWN = 0.0005          # weights below 0.05% are not listed


def _pct(value: float) -> float:
    return round(float(value) * 100, 2)


def build_spec(data, max_equity_pct: int) -> ConstraintSpec:
    by_id = {c.id: c for c in data.candidates}
    ids = list(data.prices.columns)

    return ConstraintSpec(
        ids=ids,
        max_weights=np.array([by_id[i].max_weight for i in ids]),
        equity_mask=np.array([
            1.0 if by_id[i].classification.counts_toward_equity_cap else 0.0
            for i in ids
        ]),
        max_equity=max_equity_pct / 100,
        class_masks={
            "gold_commodity": np.array([
                1.0 if by_id[i].classification.asset_class in (GOLD, COMMODITY) else 0.0
                for i in ids
            ])
        },
        class_caps={
            "gold_commodity": MAX_GOLD_COMMODITY_WEIGHT
        },
    )


def _readable_constraints(codes: List[str], spec: ConstraintSpec, names: Dict[str, str], max_equity_pct: int) -> List[str]:
    out = []
    for code in codes:
        if code == "equity_cap":
            out.append(f"Equity total is at your {max_equity_pct}% limit")
        elif code == "class_cap:gold_commodity":
            out.append(
                f"Combined gold and commodity allocation is at its "
                f"{MAX_GOLD_COMMODITY_WEIGHT * 100:.0f}% limit"
            )
        elif code.startswith("max_weight:"):
            asset_id = code.split(":", 1)[1]
            limit = spec.max_weights[spec.ids.index(asset_id)]
            out.append(f"{names[asset_id]} is at its maximum weight ({limit * 100:.0f}%)")
    return out


def build_preview(
    limits: ProfileLimitsResponse, request: CandidateCheckRequest, historical_weight: float
) -> OptimizerPreviewResponse:
    inputs = load_estimation_inputs(request, historical_weight)
    data, tables, risk_free = inputs.data, inputs.tables, inputs.risk_free
    prices, ppy = data.prices, data.periods_per_year
    ids = list(prices.columns)
    names = {c.id: c.loaded.metadata.name for c in data.candidates}
    classes = {c.id: c.classification.asset_class for c in data.candidates}

    feasibility = check_feasibility(
        limits.max_equity_pct,
        [
            (
                c.classification.counts_toward_equity_cap,
                c.classification.asset_class,
                c.max_weight,
            )
            for c in data.candidates
        ],
    )
    if not feasibility["feasible"]:
        raise OptimizationError(
            f"Under your {limits.max_equity_pct}% equity limit this selection can hold at most "
            f"{feasibility['max_investable_pct']}% of the money. Add at least "
            f"{feasibility['extra_non_equity_candidates_needed']} more non-equity candidate(s), such as "
            "a debt or liquid fund, or a gold ETF."
        )

    mu, cov = tables.blended, tables.shrunk_cov
    spec = build_spec(data, limits.max_equity_pct)
    scenarios = scenario_returns(periodic_returns_frame(prices), mu, ppy)

    w_min = solve_min_variance(mu, cov, spec)
    w_max = solve_max_return(mu, spec)
    r_min, r_max = float(mu.values @ w_min), float(mu.values @ w_max)
    if r_max - r_min > 1e-6:
        w_mid = solve_target_return(mu, cov, spec, r_min + MIDPOINT * (r_max - r_min))
    else:
        w_mid = w_min
    w_cvar = solve_min_cvar(mu, scenarios, spec, DEFAULT_CVAR_BETA)

    definitions = [
        ("min_variance", "Lowest risk (minimum variance)", "Mean-variance optimisation", w_min),
        ("halfway", "Halfway along the frontier", "Mean-variance: lowest variance for a return halfway "
         "between the minimum-risk and maximum-return portfolios", w_mid),
        ("max_return", "Highest expected return", "Linear program on expected return only. It ignores "
         "risk and shows the top end of the range", w_max),
        ("min_cvar", "Lowest tail risk (minimum CVaR 95%)", "CVaR optimisation on weekly scenarios", w_cvar),
    ]

    portfolios: List[PreviewPortfolio] = []
    for key, label, method, w in definitions:
        stats = portfolio_stats(w, mu, cov, scenarios, spec, risk_free, DEFAULT_CVAR_BETA)
        order = np.argsort(-w)
        portfolios.append(
            PreviewPortfolio(
                key=key,
                label=label,
                method=method,
                weights=[
                    WeightRow(id=ids[i], name=names[ids[i]], asset_class=classes[ids[i]],
                              weight_pct=round(float(w[i]) * 100, 1))
                    for i in order if w[i] >= MIN_SHOWN
                ],
                expected_return_pct=_pct(stats.expected_return),
                volatility_pct=_pct(stats.volatility),
                sharpe_ratio=round(stats.sharpe, 2) if stats.sharpe is not None else None,
                cvar_95_weekly_loss_pct=_pct(stats.cvar),
                equity_pct=_pct(stats.equity_share),
                holdings_count=int((w >= HOLDING_THRESHOLD).sum()),
                effective_holdings=round(stats.effective_holdings, 2),
                largest_weight_pct=_pct(stats.largest_weight),
                binding_constraints=_readable_constraints(
                    binding_constraints(w, spec), spec, names, limits.max_equity_pct),
            )
        )

    warnings = list(data.warnings)
    warnings.append(
        "This is a PREVIEW of the optimizers, not a recommendation. Expected returns are estimates "
        "from past data, not forecasts."
    )


    window_start, window_end = prices.index[0], prices.index[-1]
    return OptimizerPreviewResponse(
        user_id=limits.user_id,
        risk_category=limits.risk_category,
        risk_category_label=limits.risk_category_label,
        max_equity_pct=limits.max_equity_pct,
        frequency=data.frequency,
        periods_per_year=ppy,
        window=CandidateWindow(
            requested_period=data.requested_period,
            start_date=window_start.date().isoformat(),
            end_date=window_end.date().isoformat(),
            aligned_points=len(prices),
            return_observations=len(prices) - 1,
            history_years=round((window_end - window_start).days / DAYS_PER_YEAR, 2),
            limited_by=data.limited_by,
        ),
        historical_weight=historical_weight,
        risk_free_rate_pct=_pct(risk_free),
        constraints=[
            "Fully invested (weights add to 100%), no shorting",
            "Each holding at or below its maximum weight (35% single company or trust, 60% fund or ETF)",
            f"Equity total at most {limits.max_equity_pct}% (your Module 1 risk profile)",
            "Combined gold and commodity allocation at most 25%",
        ],
        portfolios=portfolios,
        warnings=warnings,
        methodology=[
            "Expected returns: the blended estimate from Step 4 (historical and CAPM). Risk: the "
            "Ledoit-Wolf shrinkage covariance from Step 4.",
            "Minimum variance and the halfway portfolio use mean-variance optimisation (PyPortfolioOpt). "
            "Maximum return is a linear program (SciPy). Minimum CVaR uses PyPortfolioOpt's CVaR optimiser.",
            "The halfway portfolio has the lowest variance among portfolios whose expected return is halfway "
            "between the minimum-variance portfolio and the maximum-return portfolio.",
            f"CVaR 95% = the average loss in the worst 5% of {data.frequency} periods. Scenarios are the real "
            "historical returns re-centred on the expected-return estimates, so a past bull market does not "
            "hide an asset's tail risk.",
            "Weights below 0.05% are not listed. A holding is counted when its weight is at least 0.5%. "
            "effective_holdings = 1 / (sum of squared weights), a measure of diversification.",
            "Every portfolio is checked against the limits after solving. A result that breaks a limit is rejected.",
        ],
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        disclaimer=DISCLAIMER,
    )
