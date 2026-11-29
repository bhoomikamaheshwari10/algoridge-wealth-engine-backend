"""Rate-series providers: PPF and EPF (fixed deposits and others can be added later).

These are ADMINISTERED / PUBLISHED INTEREST RATES, not market prices. They are
read from a curated, source-cited catalogue (data/rate_series_catalogue.json).
Nothing is estimated: only periods listed in the catalogue produce data.

Each series is expanded into a monthly step line: one value per month, equal to
the rate in force on the first day of that month, labelled with the month-end date
(or today's date for the current, incomplete month).
"""
import json
import logging
import re
from datetime import date
from pathlib import Path
from typing import List, Optional

import pandas as pd

from app.modules.module2_market_analysis.exceptions import (
    DataUnavailableError,
    InstrumentNotFoundError,
)
from app.modules.module2_market_analysis.providers.base import (
    BaseProvider,
    HistoricalSeries,
    InstrumentInfo,
    SeriesMetadata,
)
from app.modules.module2_market_analysis.schemas import (
    AssetType,
    DataFrequency,
    SeriesKind,
)

logger = logging.getLogger(__name__)

CATALOGUE_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "rate_series_catalogue.json"
)


def _load_entries(asset_type: AssetType) -> List[dict]:
    try:
        data = json.loads(CATALOGUE_PATH.read_text(encoding="utf-8"))
        return [e for e in data.get("series", []) if e.get("asset_type") == asset_type.value]
    except (OSError, ValueError) as exc:
        logger.error("Rate catalogue could not be read: %r", exc)
        raise DataUnavailableError("The interest-rate data is not available right now.")


def _expand_monthly(periods: List[dict], today: pd.Timestamp) -> pd.Series:
    spans = sorted(
        ((pd.Timestamp(p["from"]), pd.Timestamp(p["to"]), float(p["rate"])) for p in periods),
        key=lambda span: span[0],
    )
    if not spans:
        raise DataUnavailableError("No rate periods are available for this series.")
    last_known = min(max(span[1] for span in spans), today)
    labels, values = [], []
    for month in pd.period_range(spans[0][0].to_period("M"), last_known.to_period("M"), freq="M"):
        first_day = month.start_time.normalize()
        rate = next((r for start, end, r in spans if start <= first_day <= end), None)
        if rate is None:
            continue  # a gap in the catalogue: nothing is invented
        label = month.end_time.normalize()
        if label > today:
            label = today
        labels.append(label)
        values.append(rate)
    if not values:
        raise DataUnavailableError("No rate data is available for this series.")
    return pd.Series(values, index=pd.DatetimeIndex(labels), dtype="float64")


class RateCatalogueProvider(BaseProvider):
    asset_type = AssetType.PPF
    label = ""
    search_words = ""

    def _find(self, identifier: str) -> dict:
        wanted = identifier.strip().lower()
        for entry in _load_entries(self.asset_type):
            if entry["id"].lower() == wanted:
                return entry
        raise InstrumentNotFoundError(
            f"'{identifier}' is not a known {self.label} rate series. "
            f"Use GET /search?asset_type={self.asset_type.value} to see the available series."
        )

    def search(self, query: str, limit: int = 10) -> List[InstrumentInfo]:
        tokens = re.findall(r"[a-z0-9]+", query.lower())
        if not tokens:
            return []
        results: List[InstrumentInfo] = []
        for entry in _load_entries(self.asset_type):
            text = f"{entry['name']} {entry['id']} {self.search_words}".lower()
            if all(token in text for token in tokens):
                results.append(
                    InstrumentInfo(
                        identifier=entry["id"],
                        name=entry["name"],
                        asset_type=self.asset_type,
                        exchange=None,
                        market="India",
                        currency="INR",
                        source=entry["source"],
                    )
                )
        return results[:limit]

    def get_history(
        self,
        identifier: str,
        start: Optional[date] = None,
        end: Optional[date] = None,
    ) -> HistoricalSeries:
        entry = self._find(identifier)
        series = _expand_monthly(entry["periods"], pd.Timestamp(date.today()))

        notes = [
            "This is a declared interest RATE (percent per year), not a market price. "
            "Return, volatility and drawdown measures do not apply to it.",
            "Source basis of the periods: "
            + ", ".join(sorted({p["basis"] for p in entry["periods"]}))
            + f". Last checked against the sources on {entry.get('verified_on', 'an unknown date')}.",
        ] + list(entry.get("notes", []))

        meta = SeriesMetadata(
            identifier=entry["id"],
            name=entry["name"],
            asset_type=self.asset_type,
            series_kind=SeriesKind.INTEREST_RATE,
            frequency=DataFrequency.MONTHLY,
            currency="INR",
            unit="% per annum",
            source=entry["source"],
            notes=notes,
        )
        return HistoricalSeries(metadata=meta, data=series)


class PpfProvider(RateCatalogueProvider):
    asset_types = (AssetType.PPF,)
    asset_type = AssetType.PPF
    label = "PPF"
    search_words = "ppf public provident fund"


class EpfProvider(RateCatalogueProvider):
    asset_types = (AssetType.EPF,)
    asset_type = AssetType.EPF
    label = "EPF"
    search_words = "epf employees provident fund"