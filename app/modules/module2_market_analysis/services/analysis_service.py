"""Single-investment analysis (Feature 4): return, risk and coverage metrics.

Reuses load_series() for data and the tested functions in calculations/.
"""
import pandas as pd

from app.modules.module2_market_analysis.calculations.drawdown import max_drawdown
from app.modules.module2_market_analysis.calculations.returns import (
    DAYS_PER_YEAR,
    cagr,
    get_periods_per_year,
    periodic_returns,
    total_return,
)
from app.modules.module2_market_analysis.calculations.risk_metrics import (
    annualized_volatility,
)
from app.modules.module2_market_analysis.exceptions import (
    InsufficientDataError,
    UnsupportedAssetTypeError,
)
from app.modules.module2_market_analysis.schemas import (
    AnalysisMetrics,
    AnalysisResponse,
    AssetType,
    DataCoverage,
    DataQuality,
    SeriesKind,
)
from app.modules.module2_market_analysis.services.history_service import (
    DISCLAIMER,
    load_series,
)
from app.modules.module2_market_analysis.services.rate_analysis_service import (
    analyze_rate_series,
)
from app.modules.module2_market_analysis.utils.date_utils import get_start_date

PERIOD_UNIT = {"daily": "day", "weekly": "week", "monthly": "month"}
# How late the first data point may be before we call the history "shorter"
COVERAGE_TOLERANCE_DAYS = {"daily": 7, "weekly": 14, "monthly": 35}
# CAGR needs roughly a year. A "1y" window is only ~364 days, so allow 0.9.
MIN_YEARS_FOR_CAGR = 0.9


def _pct(value: float) -> float:
    return round(float(value) * 100, 2)


def _periods_per_year(asset_type: AssetType, frequency: str) -> int:
    # Crypto trades every day of the year, stocks about 252 days.
    if asset_type == AssetType.CRYPTO and frequency == "daily":
        return 365
    return get_periods_per_year(frequency)


def analyze_investment(
    asset_type: AssetType, identifier: str, period: str = "1y", frequency: str = "daily"
) -> AnalysisResponse:
    loaded = load_series(asset_type, identifier, period, frequency)
    meta = loaded.metadata

    # Interest rates and yields are NOT prices. Return maths does not apply.
    if meta.series_kind in (SeriesKind.INTEREST_RATE, SeriesKind.YIELD):
        return analyze_rate_series(loaded)

    s = loaded.series
    freq = loaded.frequency
    ppy = _periods_per_year(asset_type, freq)
    unit = PERIOD_UNIT[freq]
    notes = list(loaded.notes)

    # ---- Core calculations (functions from calculations/) ----
    tr = total_return(s)
    cg = cagr(s, min_years=MIN_YEARS_FOR_CAGR)
    if cg is None:
        notes.append("CAGR is not shown because less than about 11 months of history is available.")

    rets = periodic_returns(s)
    try:
        vol = annualized_volatility(rets, ppy)
    except InsufficientDataError:
        vol = None
        notes.append("Volatility is not shown because there are too few data points.")

    dd = max_drawdown(s)

    metrics = AnalysisMetrics(
        total_return_pct=_pct(tr),
        cagr_pct=_pct(cg) if cg is not None else None,
        annualized_volatility_pct=_pct(vol) if vol is not None else None,
        max_drawdown_pct=_pct(dd["max_drawdown"]),
        max_drawdown_peak_date=dd["peak_date"],
        max_drawdown_trough_date=dd["trough_date"],
        max_drawdown_recovery_date=dd["recovery_date"],
        best_period_return_pct=_pct(rets.max()),
        best_period_date=rets.idxmax().date().isoformat(),
        worst_period_return_pct=_pct(rets.min()),
        worst_period_date=rets.idxmin().date().isoformat(),
        positive_periods_pct=round(float((rets > 0).mean() * 100), 1),
        return_period_unit=unit,
        periods_per_year_used=ppy,
    )

    # ---- Data coverage ----
    requested_start = get_start_date(period)
    first, last = s.index[0], s.index[-1]
    history_years = round((last - first).days / DAYS_PER_YEAR, 2)
    shorter = False
    if requested_start is not None:
        gap_days = (first - pd.Timestamp(requested_start)).days
        shorter = gap_days > COVERAGE_TOLERANCE_DAYS[freq]
    if shorter:
        notes.append(
            f"Only about {history_years} years of history are available, less than the "
            f"requested {loaded.period}. Metrics cover the available history only, so "
            "do not compare them directly with investments that have longer history."
        )

    coverage = DataCoverage(
        requested_period=loaded.period,
        requested_start_date=requested_start.isoformat() if requested_start else None,
        first_data_date=first.date().isoformat(),
        last_data_date=last.date().isoformat(),
        history_years=history_years,
        points_count=len(s),
        shorter_than_requested=shorter,
        data_quality=DataQuality(**loaded.quality),
    )

    # ---- Plain-English explanation of every formula used ----
    methodology = [
        f"Total return = last value / first value - 1, from {first.date()} to {last.date()}. "
        "It uses the series values only. Income paid out separately (such as dividends) "
        "is not added unless the notes say otherwise.",
        "CAGR = (last / first) ^ (1 / years) - 1, where years = calendar days / 365.25. "
        "It is the steady yearly rate that would give the same total return. It is not "
        "shown for histories shorter than about 11 months.",
        f"Periodic return = simple % change between consecutive {freq} values "
        f"(one {unit} per step).",
        f"Annualized volatility = sample standard deviation of {freq} returns x "
        f"sqrt({ppy}). It assumes {ppy} periods per year for this frequency.",
        "Maximum drawdown = the largest fall from a previous high to a later low. "
        "A recovery date of null means the old high has not been regained.",
        "All figures are historical. Past performance does not guarantee future results.",
    ]

    return AnalysisResponse(
        identifier=meta.identifier,
        name=meta.name,
        asset_type=meta.asset_type,
        series_kind=meta.series_kind,
        currency=meta.currency,
        unit=meta.unit,
        source=meta.source,
        native_frequency=meta.frequency,
        analysis_frequency=freq,
        first_value=round(float(s.iloc[0]), 4),
        latest_value=round(loaded.latest_value, 4),
        latest_date=loaded.latest_date.date().isoformat(),
        metrics=metrics,
        coverage=coverage,
        methodology=methodology,
        notes=notes,
        retrieved_at=meta.retrieved_at,
        disclaimer=DISCLAIMER,
    )