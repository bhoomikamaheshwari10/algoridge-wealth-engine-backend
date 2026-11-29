"""Analysis of interest-rate / yield series (PPF, EPF, ...).

Rates are not prices, so none of the return, volatility or drawdown formulas
are applied. We describe the rate level and how it changed instead.
"""
import pandas as pd

from app.modules.module2_market_analysis.calculations.returns import DAYS_PER_YEAR
from app.modules.module2_market_analysis.schemas import (
    DataCoverage,
    DataQuality,
    RateAnalysisResponse,
    RateChange,
)
from app.modules.module2_market_analysis.services.history_service import (
    DISCLAIMER,
    LoadedSeries,
)
from app.modules.module2_market_analysis.utils.date_utils import get_start_date

TOLERANCE_DAYS = {"daily": 7, "weekly": 14, "monthly": 35}


def analyze_rate_series(loaded: LoadedSeries) -> RateAnalysisResponse:
    meta = loaded.metadata
    s = loaded.series
    freq = loaded.frequency
    notes = list(loaded.notes)

    previous = s.shift(1)
    changed = s[(s - previous).abs() > 1e-9]
    changes = [
        RateChange(
            date=idx.date().isoformat(),
            from_rate_pct=round(float(previous.loc[idx]), 2),
            to_rate_pct=round(float(s.loc[idx]), 2),
        )
        for idx in changed.index
    ]

    requested_start = get_start_date(loaded.period)
    first, last = s.index[0], s.index[-1]
    history_years = round((last - first).days / DAYS_PER_YEAR, 2)
    shorter = (
        requested_start is not None
        and (first - pd.Timestamp(requested_start)).days > TOLERANCE_DAYS[freq]
    )
    if shorter:
        notes.append(
            f"Rate data starts on {first.date()}, later than the requested period "
            f"({loaded.period}). Figures cover the available history only."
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

    methodology = [
        "This is an interest-rate series (percent per year) that is declared or published, "
        "not a traded price. Total return, CAGR, volatility and maximum drawdown are "
        "therefore NOT calculated.",
        f"Average rate = simple average of the {freq} rate values in the window "
        f"({len(s)} values from {first.date()} to {last.date()}). Each period counts equally.",
        "A rate change is a period whose value differs from the previous period. Change "
        "over the window = last rate minus first rate, in percentage points (pp).",
        "A declared rate is not the same as a market return. Market investments can lose "
        "value, while these rates are set by the issuer or the government.",
    ]

    return RateAnalysisResponse(
        identifier=meta.identifier,
        name=meta.name,
        asset_type=meta.asset_type,
        series_kind=meta.series_kind,
        currency=meta.currency,
        unit=meta.unit,
        source=meta.source,
        native_frequency=meta.frequency,
        analysis_frequency=freq,
        latest_rate_pct=round(float(s.iloc[-1]), 2),
        latest_date=last.date().isoformat(),
        first_rate_pct=round(float(s.iloc[0]), 2),
        average_rate_pct=round(float(s.mean()), 2),
        minimum_rate_pct=round(float(s.min()), 2),
        maximum_rate_pct=round(float(s.max()), 2),
        change_over_window_pp=round(float(s.iloc[-1] - s.iloc[0]), 2),
        number_of_rate_changes=len(changes),
        rate_changes=changes[-12:],
        coverage=coverage,
        methodology=methodology,
        notes=notes,
        retrieved_at=meta.retrieved_at,
        disclaimer=DISCLAIMER,
    )