"""Builds the candidate-check report: what each candidate is, its limits, and feasibility."""
from datetime import datetime, timezone

from app.modules.module2_market_analysis.calculations.returns import (
    DAYS_PER_YEAR,
    cagr,
    periodic_returns,
)
from app.modules.module2_market_analysis.calculations.risk_metrics import annualized_volatility
from app.modules.module2_market_analysis.services.analysis_service import MIN_YEARS_FOR_CAGR
from app.modules.module2_market_analysis.services.history_service import DISCLAIMER
from app.modules.module3_portfolio_optimization.asset_classes import check_feasibility
from app.modules.module3_portfolio_optimization.data_service import load_candidate_set
from app.modules.module3_portfolio_optimization.schemas import (
    CandidateCheckRequest,
    CandidateCheckResponse,
    CandidateInfo,
    CandidateWindow,
    ClassCount,
    FeasibilityInfo,
    ProfileLimitsResponse,
)


def check_candidates(limits: ProfileLimitsResponse, request: CandidateCheckRequest) -> CandidateCheckResponse:
    data = load_candidate_set(request.candidates, request.period, request.frequency)
    df = data.prices
    ppy = data.periods_per_year
    start_ts, end_ts = df.index[0], df.index[-1]

    infos = []
    for c in data.candidates:
        prices = df[c.id]
        annual_return = cagr(prices, min_years=MIN_YEARS_FOR_CAGR)
        annual_vol = annualized_volatility(periodic_returns(prices), ppy)
        meta = c.loaded.metadata
        series = c.loaded.series
        notes = list(c.classification.notes) + [n for n in c.loaded.notes if "isolated one-day" in n]
        infos.append(
            CandidateInfo(
                id=c.id,
                identifier=meta.identifier,
                name=meta.name,
                asset_type=c.asset_type,
                series_kind=meta.series_kind,
                asset_class=c.classification.asset_class,
                counts_toward_equity_cap=c.classification.counts_toward_equity_cap,
                classification_basis=c.classification.basis,
                currency=meta.currency,
                unit=meta.unit,
                source=meta.source,
                latest_price=round(float(c.loaded.latest_value), 4),
                latest_date=c.loaded.latest_date.date().isoformat(),
                history_start=series.index[0].date().isoformat(),
                own_history_years=round((series.index[-1] - series.index[0]).days / DAYS_PER_YEAR, 2),
                annualized_return_pct=round(annual_return * 100, 2) if annual_return is not None else None,
                annualized_volatility_pct=round(annual_vol * 100, 2),
                max_weight_pct=round(c.max_weight * 100, 1),
                fractional_units=c.fractional_units,
                notes=notes,
            )
        )

    summary = {}
    for c in data.candidates:
        row = summary.setdefault(c.classification.asset_class, [0, 0.0])
        row[0] += 1
        row[1] += c.max_weight
    class_summary = [
        ClassCount(asset_class=name, count=row[0], max_total_weight_pct=round(row[1] * 100, 1))
        for name, row in sorted(summary.items())
    ]

    feas = check_feasibility(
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
    if feas["feasible"]:
        message = (
            f"This selection can be fully invested while keeping equity within your "
            f"{limits.max_equity_pct}% limit."
        )
    else:
        message = (
            f"Under your {limits.max_equity_pct}% equity limit this selection can hold at most "
            f"{feas['max_investable_pct']}% of the money. Add at least "
            f"{feas['extra_non_equity_candidates_needed']} more non-equity candidate(s), such as "
            "a debt or liquid fund, or a gold ETF."
        )
    warnings = list(data.warnings)
    if not feas["feasible"]:
        warnings.append(message)

    methodology = [
        f"Prices and NAVs come from Module 2 at {data.frequency} frequency. Only dates where every "
        f"candidate has a value are used ({len(df)} dates, {start_ts.date()} to {end_ts.date()}).",
        "Asset classes come from fixed rules (AMFI category for funds, the name for ETFs, the type "
        "for stocks and trusts). They cannot be changed by the client. When unsure, a holding counts "
        "as equity, the safe side for your equity limit.",
        "annualized_return_pct is the compound annual growth rate over the common window, from "
        "price or NAV only. It is a historical figure, not a forecast.",
        f"annualized_volatility_pct = standard deviation of {data.frequency} returns x sqrt({ppy}).",
        "Maximum weights: 35% for a single company or trust, 60% for a fund or ETF (which already "
        "holds many securities).",
    ]

    return CandidateCheckResponse(
        user_id=limits.user_id,
        risk_category=limits.risk_category,
        risk_category_label=limits.risk_category_label,
        max_equity_pct=limits.max_equity_pct,
        frequency=data.frequency,
        periods_per_year=ppy,
        window=CandidateWindow(
            requested_period=data.requested_period,
            start_date=start_ts.date().isoformat(),
            end_date=end_ts.date().isoformat(),
            aligned_points=len(df),
            return_observations=len(df) - 1,
            history_years=round((end_ts - start_ts).days / DAYS_PER_YEAR, 2),
            limited_by=data.limited_by,
        ),
        candidates=infos,
        class_summary=class_summary,
        feasibility=FeasibilityInfo(
            max_equity_pct=limits.max_equity_pct,
            feasible=feas["feasible"],
            max_investable_pct=feas["max_investable_pct"],
            extra_non_equity_candidates_needed=feas["extra_non_equity_candidates_needed"],
            message=message,
        ),
        warnings=warnings,
        methodology=methodology,
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        disclaimer=DISCLAIMER,
    )