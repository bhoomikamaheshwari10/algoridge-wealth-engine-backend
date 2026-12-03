"""Loads the inputs the optimizer needs, and shows them BEFORE any optimization (Step 4).

Data comes through Module 2 (candidate histories, the Nifty 50 as the market proxy,
and the PPF declared rate as the risk-free benchmark). The maths lives in estimators.py.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List

import numpy as np

from app.modules.module2_market_analysis.calculations.returns import DAYS_PER_YEAR
from app.modules.module2_market_analysis.exceptions import InsufficientDataError
from app.modules.module2_market_analysis.schemas import AssetType
from app.modules.module2_market_analysis.services.history_service import (
    DISCLAIMER,
    LoadedSeries,
    load_series,
)
from app.modules.module3_portfolio_optimization.data_service import (
    CandidateSet,
    load_candidate_set,
)
from app.modules.module3_portfolio_optimization.estimators import (
    EstimateTables,
    build_tables,
    to_correlation,
)
from app.modules.module3_portfolio_optimization.schemas import (
    CandidateCheckRequest,
    CandidateWindow,
    CovarianceInfo,
    EstimateRow,
    EstimatesResponse,
    MarketProxyInfo,
)

MARKET_SYMBOL = "^NSEI"
GAP_WARNING_PP = 10.0   # warn when past return and CAPM differ by more than this
LOW_BETA = 0.2


@dataclass
class EstimationInputs:
    data: CandidateSet
    tables: EstimateTables
    market: LoadedSeries
    risk_free: float


def _pct(value: float) -> float:
    return round(float(value) * 100, 2)


def load_estimation_inputs(request: CandidateCheckRequest, historical_weight: float) -> EstimationInputs:
    data = load_candidate_set(request.candidates, request.period, request.frequency)
    prices, ppy = data.prices, data.periods_per_year
    window_start = prices.index[0]

    # Market proxy (Nifty 50) and risk-free rate (PPF), both through Module 2
    market = load_series(AssetType.INDEX, MARKET_SYMBOL, request.period, data.frequency)
    rf_loaded = load_series(AssetType.PPF, "ppf", request.period, "monthly")
    rates = rf_loaded.series[rf_loaded.series.index >= window_start]
    if rates.empty:
        rates = rf_loaded.series.iloc[[-1]]
    risk_free = float(rates.mean()) / 100

    try:
        tables = build_tables(prices, market.series.pct_change(), ppy, risk_free, historical_weight)
    except ValueError as exc:
        raise InsufficientDataError(str(exc))
    return EstimationInputs(data=data, tables=tables, market=market, risk_free=risk_free)


def build_estimates(request: CandidateCheckRequest, historical_weight: float) -> EstimatesResponse:
    inputs = load_estimation_inputs(request, historical_weight)
    data, tables, market, risk_free = inputs.data, inputs.tables, inputs.market, inputs.risk_free
    prices, ppy = data.prices, data.periods_per_year
    window_start, window_end = prices.index[0], prices.index[-1]

    names = {c.id: c.loaded.metadata.name for c in data.candidates}
    classes = {c.id: c.classification.asset_class for c in data.candidates}
    shrunk_vol = np.sqrt(np.diag(tables.shrunk_cov.values))
    sample_vol = np.sqrt(np.diag(tables.sample_cov.values))
    premium = tables.market_return - risk_free

    rows: List[EstimateRow] = []
    for i, cid in enumerate(prices.columns):
        hist, capm = tables.historical[cid], tables.capm[cid]
        rows.append(
            EstimateRow(
                id=cid,
                name=names[cid],
                asset_class=classes[cid],
                historical_return_pct=_pct(hist),
                beta=round(float(tables.betas[cid]), 2),
                capm_return_pct=_pct(capm),
                blended_return_pct=_pct(tables.blended[cid]),
                historical_minus_capm_pp=_pct(hist - capm),
                volatility_pct=_pct(shrunk_vol[i]),
                sample_volatility_pct=_pct(sample_vol[i]),
            )
        )

    corr = to_correlation(tables.shrunk_cov)
    n_assets = len(prices.columns)

    warnings = list(data.warnings)
    warnings.append(
        "Expected returns here are ESTIMATES built from past prices. They are not forecasts, "
        "and an optimizer leans toward whichever estimate favours the best past performer."
    )
    if premium <= 0:
        warnings.append(
            f"Over this window the Nifty 50 ({_pct(tables.market_return)}% a year) did not beat "
            f"the risk-free rate ({_pct(risk_free)}%), so CAPM estimates sit at or below the "
            "risk-free rate for assets that move with the market."
        )
    big_gaps = [r for r in rows if abs(r.historical_minus_capm_pp) > GAP_WARNING_PP]
    if big_gaps:
        listed = "; ".join(
            f"{r.name}: past {r.historical_return_pct}% vs CAPM {r.capm_return_pct}%" for r in big_gaps
        )
        warnings.append(
            "Past return and CAPM differ by more than "
            f"{GAP_WARNING_PP:.0f} points for: {listed}. Using the past figure alone would chase "
            "these past winners or losers. The blend pulls the estimate toward the model."
        )
    if any(abs(r.beta) < LOW_BETA and r.asset_class in ("gold", "debt") for r in rows):
        warnings.append(
            "Gold and debt holdings barely move with the Nifty 50, so CAPM gives them roughly "
            "the risk-free rate. That can understate (or overstate) what they earn, which is why "
            "the blend uses both estimates."
        )

    methodology = [
        f"Window: {len(prices)} {data.frequency} dates from {window_start.date()} to "
        f"{window_end.date()} ({tables.observations_used} returns shared with the market proxy).",
        "historical_return = compound annual growth implied by the price history: "
        f"(product of (1 + {data.frequency} return)) ^ ({ppy} / number of returns) - 1.",
        "beta = covariance(asset returns, Nifty 50 returns) / variance(Nifty 50 returns). "
        "A beta of 1 moves with the market, 0 is unrelated to it.",
        "capm_return = risk-free + beta x (market return - risk-free), with risk-free = "
        f"{_pct(risk_free)}% (average PPF declared rate in the window, used as a benchmark) and "
        f"market return = {_pct(tables.market_return)}% (Nifty 50 price index, annualised).",
        f"blended_return = {historical_weight:.2f} x historical + {1 - historical_weight:.2f} x CAPM. "
        "This pulls extreme past results toward a model value.",
        "Risk: Ledoit-Wolf shrinkage covariance (toward a constant correlation, so each asset "
        f"keeps its own volatility) of {data.frequency} returns, annualised with x {ppy}. "
        "volatility_pct is the square root of its diagonal. sample_volatility_pct is the plain "
        "sample estimate, shown for comparison.",
        "None of these figures is a forecast of future returns.",
    ]

    return EstimatesResponse(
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
        default_method="blend",
        historical_weight=historical_weight,
        market=MarketProxyInfo(
            identifier=market.metadata.identifier,
            name=market.metadata.name,
            annualized_return_pct=_pct(tables.market_return),
            risk_free_rate_pct=_pct(risk_free),
            risk_free_source="PPF declared rate (Ministry of Finance), average over the window; "
                             "a benchmark, not a holding",
            market_premium_pct=_pct(premium),
        ),
        rows=rows,
        covariance=CovarianceInfo(
            method="Ledoit-Wolf shrinkage (constant-correlation target)",
            shrinkage_intensity=round(tables.shrinkage_intensity, 3),
            ids=list(prices.columns),
            labels=[names[c] for c in prices.columns],
            correlation=[[round(float(v), 3) for v in row] for row in corr.values.tolist()],
            note=(
                f"{len(prices) - 1} {data.frequency} observations is small for {n_assets} assets, "
                "so the raw correlations are noisy. Shrinkage pulls them toward a stable average. "
                "0 = raw sample estimate, 1 = fully shrunk."
            ),
        ),
        warnings=warnings,
        methodology=methodology,
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        disclaimer=DISCLAIMER,
    )