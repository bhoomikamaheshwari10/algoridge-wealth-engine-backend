"""Loads candidate series through Module 2, aligns them, and prepares the price table.

Module 3 never fetches data itself: it reuses Module 2's load_series() and
align_series(), so the cleaning rules, sources and notes are identical.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

from app.modules.module2_market_analysis.calculations.normalization import align_series
from app.modules.module2_market_analysis.calculations.returns import get_periods_per_year
from app.modules.module2_market_analysis.exceptions import (
    InsufficientDataError,
    InvalidRequestError,
    MarketDataError,
)
from app.modules.module2_market_analysis.schemas import AssetType, SeriesKind
from app.modules.module2_market_analysis.services.history_service import (
    LoadedSeries,
    load_series,
)
from app.modules.module2_market_analysis.utils.date_utils import get_start_date
from app.modules.module3_portfolio_optimization.asset_classes import (
    INVESTABLE_TYPES,
    Classification,
    allows_fractional_units,
    classify,
    max_weight_for,
    not_investable_reason,
)

MIN_OBSERVATIONS = {"daily": 250, "weekly": 52, "monthly": 24}  # about one year of returns
TOLERANCE_DAYS = {"daily": 7, "weekly": 14, "monthly": 35}
LISTED_TYPES = {AssetType.STOCK, AssetType.ETF, AssetType.REIT, AssetType.INVIT}


@dataclass
class Candidate:
    id: str
    asset_type: AssetType
    symbol: str
    loaded: LoadedSeries
    classification: Classification
    max_weight: float
    fractional_units: bool


@dataclass
class CandidateSet:
    candidates: List[Candidate]
    prices: pd.DataFrame           # common-window prices/NAVs, one column per candidate id
    frequency: str
    periods_per_year: int
    requested_period: str
    limited_by: Optional[str]
    warnings: List[str] = field(default_factory=list)


def _validate_refs(refs) -> None:
    seen = set()
    for ref in refs:
        symbol = ref.symbol.strip()
        key = (ref.asset_type, symbol.upper())
        if key in seen:
            raise InvalidRequestError(f"'{symbol}' ({ref.asset_type.value}) was selected more than once.")
        seen.add(key)
        if ref.asset_type not in INVESTABLE_TYPES:
            raise InvalidRequestError(
                f"{symbol} ({ref.asset_type.value}) cannot be used in a portfolio. "
                f"{not_investable_reason(ref.asset_type)}"
            )


def load_candidate_set(refs, period: str = "5y", frequency: str = "weekly") -> CandidateSet:
    freq = (frequency or "").strip().lower()
    if freq not in MIN_OBSERVATIONS:
        raise InvalidRequestError(
            f"Unsupported frequency '{frequency}'. Allowed: daily, weekly, monthly."
        )
    _validate_refs(refs)

    candidates: List[Candidate] = []
    for ref in refs:
        symbol = ref.symbol.strip()
        try:
            loaded = load_series(ref.asset_type, symbol, period, freq)
        except MarketDataError as exc:
            exc.message = f"{symbol} ({ref.asset_type.value}): {exc.message}"
            raise
        if loaded.metadata.series_kind not in (SeriesKind.MARKET_PRICE, SeriesKind.NAV):
            raise InvalidRequestError(
                f"{symbol} ({ref.asset_type.value}) is not a price or NAV series, so it "
                "cannot be used in a portfolio."
            )
        candidates.append(
            Candidate(
                id=f"{ref.asset_type.value}:{symbol}",
                asset_type=ref.asset_type,
                symbol=symbol,
                loaded=loaded,
                classification=classify(ref.asset_type, loaded.metadata.name, loaded.metadata.notes),
                max_weight=max_weight_for(ref.asset_type),
                fractional_units=allows_fractional_units(ref.asset_type),
            )
        )

    # Align on common dates (the same rule as Module 2's /compare)
    prices = align_series({c.id: c.loaded.series for c in candidates}, freq)

    # The last weekly/monthly point is labelled with the period end, which can be a
    # FUTURE date. Use the real last data date instead.
    last_real = min(c.loaded.latest_date for c in candidates)
    if prices.index[-1] > last_real:
        labels = prices.index.tolist()
        labels[-1] = last_real
        prices.index = pd.DatetimeIndex(labels)

    observations = len(prices) - 1
    if observations < MIN_OBSERVATIONS[freq]:
        starts = "; ".join(f"{c.id}: {c.loaded.series.index[0].date()}" for c in candidates)
        raise InsufficientDataError(
            f"Only {observations} overlapping {freq} return observations are available, "
            f"and at least {MIN_OBSERVATIONS[freq]} are needed. Their histories start on: "
            f"{starts}. Remove the newest listing, or choose a longer period."
        )

    warnings: List[str] = []
    tolerance = TOLERANCE_DAYS[freq]
    starts = {c.id: c.loaded.series.index[0] for c in candidates}
    latest_id = max(starts, key=starts.get)
    limited_by = latest_id if (starts[latest_id] - min(starts.values())).days > tolerance else None
    window_start = prices.index[0]
    if limited_by:
        warnings.append(
            f"The common window starts on {window_start.date()} because {limited_by} only has "
            f"history from {starts[limited_by].date()}. Older history of the others is not used."
        )
    else:
        requested_start = get_start_date(period)
        if requested_start and (window_start - pd.Timestamp(requested_start)).days > tolerance:
            warnings.append(
                f"Only data from {window_start.date()} is available, less than the requested {period}."
            )

    currencies = {c.loaded.metadata.currency or "unknown" for c in candidates}
    if len(currencies) > 1:
        warnings.append(
            f"These candidates use different currencies ({', '.join(sorted(currencies))}). "
            "Returns are NOT adjusted for exchange-rate changes."
        )
    kinds = {c.loaded.metadata.series_kind for c in candidates}
    if SeriesKind.NAV in kinds and any(c.asset_type in LISTED_TYPES for c in candidates):
        warnings.append(
            "Stock and ETF prices exclude dividends, while Growth-option fund NAVs include "
            "reinvested income. Fund returns can look slightly better than a like-for-like comparison."
        )

    return CandidateSet(
        candidates=candidates,
        prices=prices,
        frequency=freq,
        periods_per_year=get_periods_per_year(freq),
        requested_period=period.strip().lower(),
        limited_by=limited_by,
        warnings=warnings,
    )