"""Commodity providers: gold, silver and other commodities.

DATA SOURCE: World Bank Commodity Price Data ("The Pink Sheet"), monthly prices.
- Monthly averages in nominal US dollars (not inflation-adjusted, not month-end prices).
- Published roughly monthly with about a month's delay.
- The download link contains a document id that changes with each release, so we
  find the current link on the World Bank commodity page. If that ever breaks, put
  the direct link in .env as WORLD_BANK_PINKSHEET_URL.
- The World Bank's terms of use (attribution) must be checked before commercial use.

One download serves three asset types (gold, silver, commodity). The parsed data is
cached in memory for 24 hours, and a stale copy is used if a refresh fails.
"""
import io
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional

import httpx
import pandas as pd
from dotenv import load_dotenv

from app.modules.module2_market_analysis.exceptions import (
    InstrumentNotFoundError,
    MarketDataError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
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

load_dotenv()
logger = logging.getLogger(__name__)

PAGE_URL = "https://www.worldbank.org/en/research/commodity-markets"
LINK_PATTERN = (
    r'(?:https?://thedocs\.worldbank\.org)?/en/doc/[^"\'\s<>]*CMO-Historical-Data-Monthly\.xlsx'
)
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AlgoRidge-student-project"}
SHEET_NAME = "Monthly Prices"
CACHE_TTL_SECONDS = 24 * 60 * 60


@dataclass
class PinkSheetSeries:
    slug: str
    name: str
    unit: str
    series: pd.Series  # month-end dates -> USD prices


@dataclass
class PinkSheet:
    updated: Optional[str]
    items: Dict[str, PinkSheetSeries]


_cache: Dict[str, object] = {"time": 0.0, "data": None}
_lock = threading.Lock()


# ---------- downloading ----------

def _http_get(url: str, timeout: float) -> httpx.Response:
    try:
        resp = httpx.get(url, headers=HEADERS, timeout=timeout, follow_redirects=True)
    except httpx.TimeoutException:
        raise ProviderTimeoutError(
            "The World Bank data server took too long to respond. Please try again."
        )
    except httpx.HTTPError as exc:
        logger.warning("World Bank connection error: %r", exc)
        raise ProviderError("Could not reach the World Bank data server. Please try again later.")
    if resp.status_code == 429:
        raise ProviderRateLimitError(
            "The World Bank data server is rate-limiting requests. Please try again later."
        )
    if resp.status_code != 200:
        logger.warning("World Bank server returned HTTP %s for %s", resp.status_code, url)
        raise ProviderError("The World Bank data server returned an error. Please try again later.")
    return resp


def _resolve_download_url() -> str:
    override = os.getenv("WORLD_BANK_PINKSHEET_URL", "").strip()
    if override:
        return override
    html = _http_get(PAGE_URL, 30).text
    for link in re.findall(LINK_PATTERN, html):
        return "https://thedocs.worldbank.org" + link if link.startswith("/") else link
    logger.error("No Pink Sheet link found on %s. Page layout may have changed.", PAGE_URL)
    raise ProviderError(
        "The commodity data file could not be located right now. Please try again later."
    )


# ---------- parsing ----------

def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:30].rstrip("_")


def _parse(content: bytes) -> PinkSheet:
    try:
        raw = pd.read_excel(io.BytesIO(content), sheet_name=SHEET_NAME, header=None)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read the Pink Sheet workbook: %r", exc)
        raise ProviderError("The commodity data file could not be read. Its format may have changed.")

    # Date column looks like 1960M01. Find where the data starts.
    codes = raw.iloc[:, 0].map(lambda v: "" if pd.isna(v) else str(v).strip())
    is_data = codes.str.fullmatch(r"\d{4}M\d{2}")
    if not is_data.any() or int(is_data.to_numpy().argmax()) < 2:
        logger.warning("Pink Sheet layout not recognised (no date rows found)")
        raise ProviderError("The commodity data file has an unexpected layout.")
    first = int(is_data.to_numpy().argmax())
    name_row, unit_row = first - 2, first - 1  # names, then units, then data

    updated = next(
        (
            str(v).strip()
            for v in raw.iloc[:first, 0]
            if not pd.isna(v) and str(v).strip().lower().startswith("updated")
        ),
        None,
    )

    data = raw.loc[is_data.to_numpy()]
    dates = pd.DatetimeIndex(
        pd.to_datetime(codes[is_data].str.replace("M", "-", regex=False) + "-01")
    ) + pd.offsets.MonthEnd(0)

    items: Dict[str, PinkSheetSeries] = {}
    for col in range(1, raw.shape[1]):
        name, unit = raw.iat[name_row, col], raw.iat[unit_row, col]
        if pd.isna(name) or pd.isna(unit):
            continue
        name, unit = str(name).strip(), str(unit).strip()
        if not unit.startswith("($"):  # skip index columns such as (2010=100)
            continue
        values = pd.to_numeric(data.iloc[:, col], errors="coerce").astype(float)
        values.index = dates
        if values.dropna().empty:
            continue
        slug, n = _slugify(name), 2
        while slug in items:
            slug = f"{_slugify(name)[:27]}_{n}"
            n += 1
        items[slug] = PinkSheetSeries(slug=slug, name=name, unit=unit, series=values)

    if "gold" not in items or "silver" not in items:
        logger.warning("Pink Sheet parsed but gold/silver missing: %s", list(items)[:10])
        raise ProviderError("The commodity data file does not contain the expected gold and silver prices.")
    return PinkSheet(updated=updated, items=items)


def _load() -> PinkSheet:
    with _lock:
        now = time.time()
        cached = _cache["data"]
        if cached is not None and now - float(_cache["time"]) < CACHE_TTL_SECONDS:
            return cached  # type: ignore[return-value]
        try:
            url = _resolve_download_url()
            sheet = _parse(_http_get(url, 90).content)
        except MarketDataError:
            if cached is not None:
                logger.warning("Refresh failed; serving the older cached commodity data")
                return cached  # type: ignore[return-value]
            raise
        _cache["time"], _cache["data"] = now, sheet
        return sheet


# ---------- providers ----------

def _unit_label(unit: str) -> str:
    return unit.strip("()").replace("$", "USD") + " (monthly average)"


class PinkSheetProvider(BaseProvider):
    source_name = "World Bank Commodity Price Data (The Pink Sheet)"
    label = "commodity"
    not_found_hint = ""

    def accepts(self, slug: str) -> bool:  # overridden below
        raise NotImplementedError

    def extra_notes(self, slug: str) -> List[str]:
        return []

    def _info(self, entry: PinkSheetSeries) -> InstrumentInfo:
        return InstrumentInfo(
            identifier=entry.slug,
            name=entry.name,
            asset_type=self.asset_types[0],
            exchange=None,
            market="Global",
            currency="USD",
            source=self.source_name,
        )

    def warm_cache(self) -> None:
        """Load World Bank commodity data during application startup."""
        try:
            _load()
            logger.info("World Bank commodity cache warmed successfully.")
        except MarketDataError:
            logger.warning(
                "Could not warm World Bank commodity cache; "
                "it will retry when a search is requested."
            )
    def search_with_total(
        self,
        query: str,
        limit: int = 10,
    ) -> tuple[List[InstrumentInfo], int]:
        sheet = _load()
        tokens = re.findall(r"[a-z0-9]+", query.casefold())

        if not tokens:
            return [], 0

        results = []

        for slug, entry in sheet.items.items():
            if not self.accepts(slug):
                continue

            text = f"{entry.name.casefold()} {slug}"

            if all(token in text for token in tokens):
                results.append(self._info(entry))

        total = len(results)
        return results[:limit], total

    def search(self, query: str, limit: int = 10) -> List[InstrumentInfo]:
        results, _ = self.search_with_total(query, limit)
        return results


    def get_history(
        self,
        identifier: str,
        start: Optional[date] = None,
        end: Optional[date] = None,
    ) -> HistoricalSeries:
        slug = identifier.strip().lower()
        sheet = _load()
        entry = sheet.items.get(slug)
        if entry is None or not self.accepts(slug):
            raise InstrumentNotFoundError(
                f"'{identifier}' is not a {self.label} series in the World Bank data. "
                f"{self.not_found_hint}".strip()
            )

        notes = [
            "World Bank Pink Sheet prices are monthly averages in nominal US dollars "
            "(not adjusted for inflation), not month-end prices. Each value is labelled "
            "with the last day of its month.",
            f"{sheet.updated or 'Update date not stated'}. This source normally lags by "
            "about a month.",
            "Prices are in US dollars, not INR. For an Indian investor the rupee price "
            "also depends on the USD/INR exchange rate.",
            "Monthly averages smooth out price swings, so volatility and drawdown "
            "calculated from them tend to be LOWER than from month-end or daily prices.",
            "Source: World Bank, Commodity Price Data (The Pink Sheet). Check the World "
            "Bank's terms of use (attribution is normally required) before commercial use.",
        ] + self.extra_notes(slug)

        meta = SeriesMetadata(
            identifier=slug,
            name=entry.name,
            asset_type=self.asset_types[0],
            series_kind=SeriesKind.COMMODITY_PRICE,
            frequency=DataFrequency.MONTHLY,
            currency="USD",
            unit=_unit_label(entry.unit),
            source=self.source_name,
            notes=notes,
        )
        return HistoricalSeries(metadata=meta, data=entry.series.copy())


class GoldProvider(PinkSheetProvider):
    asset_types = (AssetType.GOLD,)
    label = "gold"
    not_found_hint = "For gold the identifier is 'gold'."

    def accepts(self, slug: str) -> bool:
        return slug == "gold"

    def extra_notes(self, slug: str) -> List[str]:
        return [
            "Before the early 1970s the gold price was officially fixed, so very old "
            "history is not a free-market price.",
            "This is the international gold price. Indian retail gold prices also include "
            "import duty and taxes, so they differ. For an INR gold ETF see GOLDBEES.NS "
            "(asset type etf).",
        ]


class SilverProvider(PinkSheetProvider):
    asset_types = (AssetType.SILVER,)
    label = "silver"
    not_found_hint = "For silver the identifier is 'silver'."

    def accepts(self, slug: str) -> bool:
        return slug == "silver"


class CommodityProvider(PinkSheetProvider):
    asset_types = (AssetType.COMMODITY,)
    label = "commodity"
    not_found_hint = (
        "Use GET /search?asset_type=commodity&query=oil to find identifiers such as "
        "crude_oil_brent. Gold and silver use asset types 'gold' and 'silver'."
    )

    def accepts(self, slug: str) -> bool:
        return slug not in ("gold", "silver")