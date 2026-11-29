"""Fetch + clean + resample one investment's history.

`load_series` is reused by /analyze and /compare in later steps.
"""
from dataclasses import dataclass, field
from typing import Dict, List

import pandas as pd

from app.modules.module2_market_analysis.calculations.normalization import RESAMPLE_RULES
from app.modules.module2_market_analysis.exceptions import (
    DataUnavailableError,
    InsufficientDataError,
    InvalidRequestError,
)
from app.modules.module2_market_analysis.providers.base import SeriesMetadata
from app.modules.module2_market_analysis.schemas import (
    AssetType,
    DataQuality,
    HistoryPoint,
    HistoryResponse,
    SeriesKind,
)
from app.modules.module2_market_analysis.services.registry import require_provider
from app.modules.module2_market_analysis.utils.data_checks import (
    describe_suspects,
    find_suspect_points,
)
from app.modules.module2_market_analysis.utils.date_utils import clean_series, get_start_date

DISCLAIMER = (
    "Educational analysis based on historical data. Past performance does not "
    "guarantee future results. This is not investment advice."
)

# Finer frequency = smaller number. You cannot create daily data from monthly data.
FREQ_ORDER = {"daily": 1, "weekly": 2, "monthly": 3}


@dataclass
class LoadedSeries:
    metadata: SeriesMetadata
    series: pd.Series            # at the requested frequency
    latest_value: float          # most recent REAL data point (not resampled)
    latest_date: pd.Timestamp
    quality: Dict[str, int]
    notes: List[str] = field(default_factory=list)
    period: str = "1y"
    frequency: str = "daily"


def load_series(
    asset_type: AssetType, identifier: str, period: str = "1y", frequency: str = "daily"
) -> LoadedSeries:
    freq = (frequency or "").strip().lower()
    if freq not in RESAMPLE_RULES:
        raise InvalidRequestError(
            f"Unsupported frequency '{frequency}'. Allowed: {', '.join(RESAMPLE_RULES)}."
        )
    identifier = (identifier or "").strip()
    if not identifier:
        raise InvalidRequestError("An investment identifier (symbol or code) is required.")

    start = get_start_date(period)
    provider = require_provider(asset_type)
    hist = provider.get_history(identifier, start=start)
    meta = hist.metadata

    native = meta.frequency.value
    if native in FREQ_ORDER and FREQ_ORDER[freq] < FREQ_ORDER[native]:
        raise InvalidRequestError(
            f"This investment only has {native} data, so '{freq}' is not possible. "
            f"Use '{native}' or a coarser frequency."
        )

    # Interest rates / yields may legitimately be zero or negative; prices may not.
    allow_non_positive = meta.series_kind in (SeriesKind.INTEREST_RATE, SeriesKind.YIELD)
    clean, quality = clean_series(hist.data, allow_non_positive=allow_non_positive)

    if start is not None:
        clean = clean[clean.index >= pd.Timestamp(start)]
    if clean.empty:
        raise DataUnavailableError("No data is available for this investment in the selected period.")
    if len(clean) < 2:
        raise InsufficientDataError("Fewer than 2 data points are available for this period.")

    latest_value = float(clean.iloc[-1])
    latest_date = clean.index[-1]
    notes = list(meta.notes)
    if native == "daily" and meta.series_kind in (SeriesKind.MARKET_PRICE, SeriesKind.NAV):
        suspects = find_suspect_points(clean)
        if suspects:
            notes.append(describe_suspects(suspects))
    series = clean

    rule = RESAMPLE_RULES[freq]
    if rule is not None and native != freq:
        resampled = clean.resample(rule).last().dropna()
        # Do not label the last (possibly incomplete) period with a future date
        if len(resampled) and resampled.index[-1] > latest_date:
            labels = resampled.index.tolist()
            labels[-1] = latest_date
            resampled.index = pd.DatetimeIndex(labels)
        series = resampled
        notes.append(
            f"Converted from {native} to {freq} using the last available value in each period."
        )
        if len(series) < 2:
            raise InsufficientDataError(
                f"Only {len(series)} {freq} data point(s) in this period. Try a longer period or a finer frequency."
            )

    return LoadedSeries(
        metadata=meta,
        series=series,
        latest_value=latest_value,
        latest_date=latest_date,
        quality=quality,
        notes=notes,
        period=period.strip().lower(),
        frequency=freq,
    )


def get_history_response(
    asset_type: AssetType, identifier: str, period: str = "1y", frequency: str = "daily"
) -> HistoryResponse:
    loaded = load_series(asset_type, identifier, period, frequency)
    m = loaded.metadata
    s = loaded.series
    return HistoryResponse(
        identifier=m.identifier,
        name=m.name,
        asset_type=m.asset_type,
        series_kind=m.series_kind,
        currency=m.currency,
        unit=m.unit,
        source=m.source,
        native_frequency=m.frequency,
        returned_frequency=loaded.frequency,
        period=loaded.period,
        start_date=s.index[0].date().isoformat(),
        end_date=s.index[-1].date().isoformat(),
        first_value=round(float(s.iloc[0]), 4),
        latest_value=round(loaded.latest_value, 4),
        latest_date=loaded.latest_date.date().isoformat(),
        points_count=len(s),
        data_quality=DataQuality(**loaded.quality),
        notes=loaded.notes,
        retrieved_at=m.retrieved_at,
        data=[
            HistoryPoint(date=idx.date().isoformat(), value=round(float(v), 4))
            for idx, v in s.items()
        ],
        disclaimer=DISCLAIMER,
    )