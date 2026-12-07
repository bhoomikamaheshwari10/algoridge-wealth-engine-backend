"""Mutual fund provider (Indian mutual funds, NAV data).

DATA SOURCE - please read:
- The original source of Indian mutual fund NAVs is AMFI India.
- AMFI's own history download is limited to 90 days per request, which is
  impractical for multi-year history of a single scheme in a live API.
- This provider therefore uses MFapi.in: a free, community-run API that
  republishes AMFI's NAVs per scheme code. It is NOT operated by AMFI, has no
  service guarantee, and its terms must be checked before commercial use.
- To switch to a fully official pipeline later, only this file needs to change.
"""
import logging
import threading
import time
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pandas as pd

from app.modules.module2_market_analysis.exceptions import (
    InstrumentNotFoundError,
    InvalidRequestError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    MarketDataError,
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

BASE_URL = "https://api.mfapi.in/mf"
TIMEOUT = httpx.Timeout(20.0, connect=10.0)

# Past NAVs never change, so caching for a few hours is safe and polite
# to a free community API.
CACHE_TTL_SECONDS = 6 * 60 * 60
_cache: Dict[str, Tuple[float, dict]] = {}
# Full scheme catalogue: refreshed every 24 hours.
MASTER_LIST_TTL_SECONDS = 24 * 60 * 60

_scheme_master_cache: Optional[List[dict]] = None
_scheme_master_cached_at = 0.0
_scheme_master_lock = threading.Lock()


def _load_scheme_master() -> List[dict]:
    """Load the MFapi scheme catalogue, using a 24-hour in-memory cache."""
    global _scheme_master_cache, _scheme_master_cached_at

    with _scheme_master_lock:
        now = time.time()

        if (
            _scheme_master_cache is not None
            and now - _scheme_master_cached_at < MASTER_LIST_TTL_SECONDS
        ):
            return list(_scheme_master_cache)

        try:
            data = _get_json(BASE_URL)
        except MarketDataError:
            # Keep serving stale data if the provider is temporarily unavailable.
            if _scheme_master_cache is not None:
                logger.warning("Using stale mutual fund scheme catalogue.")
                return list(_scheme_master_cache)
            raise

        if not isinstance(data, list):
            if _scheme_master_cache is not None:
                logger.warning("Invalid MFapi catalogue response; using stale cache.")
                return list(_scheme_master_cache)

            raise ProviderError(
                "The mutual fund provider returned an invalid scheme catalogue."
            )

        valid_entries = [
            item
            for item in data
            if isinstance(item, dict)
            and item.get("schemeCode") is not None
            and item.get("schemeName")
        ]

        _scheme_master_cache = valid_entries
        _scheme_master_cached_at = now

        return list(valid_entries)


def _get_json(url: str, params: Optional[dict] = None) -> Optional[Any]:
    """GET a URL and return parsed JSON, or None when the server says 404.

    All other problems are converted into safe, clear API errors.
    """
    try:
        resp = httpx.get(url, params=params, timeout=TIMEOUT, follow_redirects=True)
    except httpx.TimeoutException:
        raise ProviderTimeoutError(
            "The mutual fund data provider took too long to respond. Please try again."
        )
    except httpx.HTTPError as exc:
        logger.warning("Mutual fund provider connection error: %r", exc)
        raise ProviderError(
            "Could not reach the mutual fund data provider. Please try again later."
        )

    if resp.status_code == 404:
        return None
    if resp.status_code == 429:
        raise ProviderRateLimitError(
            "The mutual fund data provider is rate-limiting requests. Please wait a minute and try again."
        )
    if resp.status_code != 200:
        logger.warning("Mutual fund provider returned HTTP %s", resp.status_code)
        raise ProviderError(
            "The mutual fund data provider returned an error. Please try again later."
        )
    try:
        return resp.json()
    except ValueError:
        logger.warning("Mutual fund provider returned non-JSON content")
        raise ProviderError("The mutual fund data provider returned an unreadable response.")


def _fetch_scheme(code: str) -> Optional[dict]:
    """Full NAV payload for one scheme code, or None if the code does not exist."""
    now = time.time()
    cached = _cache.get(code)
    if cached and now - cached[0] < CACHE_TTL_SECONDS:
        return cached[1]

    payload = _get_json(f"{BASE_URL}/{code}")
    if not isinstance(payload, dict) or not payload.get("data"):
        return None
    _cache[code] = (now, payload)
    return payload


def _option_note(name: str) -> str:
    lower = name.lower()
    if any(word in lower for word in ("idcw", "dividend", "payout")):
        return (
            "This looks like an IDCW/dividend option. Its NAV drops whenever money is "
            "paid out, so NAV-based returns UNDERSTATE what an investor received. "
            "For return comparisons, prefer the Growth option of the same plan."
        )
    if "growth" in lower:
        return (
            "Growth option: gains are reinvested inside the NAV, so NAV return is a "
            "fair measure of the fund's performance (after fund expenses)."
        )
    return (
        "Check whether this is a Growth or IDCW option. Only Growth NAVs reflect "
        "reinvested gains."
    )


class MutualFundProvider(BaseProvider):
    asset_types = (AssetType.MUTUAL_FUND,)
    source_name = "AMFI India NAV data via MFapi.in (community-maintained, not operated by AMFI)"

    def _as_info(self, code: Any, name: str) -> InstrumentInfo:
        return InstrumentInfo(
            identifier=str(code),
            name=name,
            asset_type=AssetType.MUTUAL_FUND,
            exchange=None,
            market="India",
            currency="INR",
            source=self.source_name,
        )
    def warm_cache(self) -> None:
        """Load the mutual fund scheme catalogue during application startup."""
        try:
            _load_scheme_master()
            logger.info("Mutual fund scheme catalogue warmed successfully.")
        except MarketDataError:
            logger.warning(
                "Could not warm mutual fund scheme catalogue; "
                "it will retry when a search is requested."
            )
    
    def search_with_total(
        self,
        query: str,
        limit: int = 10,
    ) -> Tuple[List[InstrumentInfo], int]:
        q = query.strip()

        # Searching by scheme code still uses the individual scheme endpoint.
        if q.isdigit():
            payload = _fetch_scheme(q)

            if payload is None:
                return [], 0

            meta = payload.get("meta") or {}
            result = self._as_info(q, meta.get("scheme_name") or q)
            return [result][:limit], 1

        # Name searches use the complete cached master catalogue.
        data = _load_scheme_master()
        normalized_query = q.casefold()

        results = []

        for item in data:
            name = item["schemeName"]

            if normalized_query in name.casefold():
                results.append(
                    self._as_info(item["schemeCode"], name)
                )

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
        # NOTE: this source returns the full history; the history service
        # trims it to the requested period.
        code = identifier.strip()
        if not code.isdigit():
            raise InvalidRequestError(
                "Mutual fund scheme codes are numeric (for example 120503). "
                "Use GET /search?asset_type=mutual_fund to find the code."
            )

        payload = _fetch_scheme(code)
        if payload is None:
            raise InstrumentNotFoundError(
                f"No NAV data found for scheme code '{code}'. The code may be invalid "
                "or the scheme may have no published NAV history. "
                "Use GET /search?asset_type=mutual_fund to find a valid code."
            )

        rows = payload["data"]
        dates = pd.to_datetime([r.get("date") for r in rows], format="%d-%m-%Y", errors="coerce")
        navs = pd.to_numeric([r.get("nav") for r in rows], errors="coerce")
        series = pd.Series(navs, index=dates)
        series = series[~series.index.isna()]  # rows with unreadable dates

        meta = payload.get("meta") or {}
        name = meta.get("scheme_name") or code

        notes = [
            "NAV (Net Asset Value) is the fund's declared value per unit, normally "
            "published for business days. Gaps on weekends and holidays are normal, "
            "not data errors. A few weekend dates (such as month-ends) can also carry a NAV.",
            _option_note(name),
            "Direct and Regular plans of the same fund have different NAVs and returns. "
            "Compare like with like.",
            "NAV data is a community-maintained copy of AMFI's published NAVs and may lag "
            "AMFI by a day.",
        ]
        if meta.get("fund_house"):
            notes.append(f"Fund house: {meta['fund_house']}.")
        if meta.get("scheme_category"):
            notes.append(f"Category: {meta['scheme_category']}.")

        series_meta = SeriesMetadata(
            identifier=code,
            name=name,
            asset_type=AssetType.MUTUAL_FUND,
            series_kind=SeriesKind.NAV,
            frequency=DataFrequency.DAILY,
            currency="INR",
            unit="INR per unit (NAV)",
            source=self.source_name,
            notes=notes,
        )
        return HistoricalSeries(metadata=series_meta, data=series)