"""The 'contract' every data provider must follow.

Because every provider returns the same HistoricalSeries shape, the services
and calculation engine never need to know where the data came from.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import List, Optional, Tuple

import pandas as pd

from app.modules.module2_market_analysis.schemas import (
    AssetType, DataFrequency, SeriesKind,
)


@dataclass
class InstrumentInfo:
    """One search result."""
    identifier: str            # e.g. "TCS.NS" or AMFI scheme code "120503"
    name: str
    asset_type: AssetType
    exchange: Optional[str] = None
    market: Optional[str] = None      # e.g. "India"
    currency: Optional[str] = None
    source: Optional[str] = None


@dataclass
class SeriesMetadata:
    identifier: str
    name: str
    asset_type: AssetType
    series_kind: SeriesKind
    frequency: DataFrequency
    currency: Optional[str]
    unit: str                  # e.g. "INR per share", "INR per unit (NAV)", "% per annum"
    source: str
    retrieved_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    notes: List[str] = field(default_factory=list)


@dataclass
class HistoricalSeries:
    metadata: SeriesMetadata
    data: pd.Series            # DatetimeIndex (sorted, unique) -> float values


class BaseProvider(ABC):
    """Subclass this for each data source."""

    asset_types: Tuple[AssetType, ...] = ()
    source_name: str = ""

    @abstractmethod
    def search(self, query: str, limit: int = 10) -> List[InstrumentInfo]:
        """Find instruments by name / symbol / code."""

    @abstractmethod
    def get_history(
        self,
        identifier: str,
        start: Optional[date] = None,
        end: Optional[date] = None,
    ) -> HistoricalSeries:
        """Return a cleaned historical series. Raise a MarketDataError subclass
        on failure. NEVER return invented data."""