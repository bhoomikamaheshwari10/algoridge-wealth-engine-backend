"""Crypto provider (CoinGecko API).

DATA SOURCE - please read:
- CoinGecko publishes aggregated market prices. It is not an exchange.
- FREE TIER LIMITS: only the last 365 days of history, and low rate limits
  (about 10-30 calls per minute without a key, about 30 with a free Demo key).
- CoinGecko's keyless and Demo tiers are for NON-COMMERCIAL use. A commercial
  deployment needs a paid plan.
- The optional Demo key is read from the COINGECKO_DEMO_API_KEY environment
  variable (.env). It is never logged or returned in any response.
"""
import logging
import os
import re
import time
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import httpx
import pandas as pd
from dotenv import load_dotenv

from app.modules.module2_market_analysis.exceptions import (
    InstrumentNotFoundError,
    InvalidRequestError,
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

BASE_URL = "https://api.coingecko.com/api/v3"
TIMEOUT = httpx.Timeout(20.0, connect=10.0)
MAX_HISTORY_DAYS = 365  # free-tier limit
HISTORY_CACHE_SECONDS = 60 * 60
SEARCH_CACHE_SECONDS = 10 * 60
NAME_CACHE_SECONDS = 24 * 60 * 60
COIN_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,60}$")

# Small in-memory caches keep us inside the free rate limits.
_history_cache: Dict[Tuple[str, str], Tuple[float, pd.Series]] = {}
_search_cache: Dict[str, Tuple[float, list]] = {}
_name_cache: Dict[str, Tuple[float, str]] = {}


def _vs_currency() -> str:
    value = os.getenv("CRYPTO_VS_CURRENCY", "inr").strip().lower()
    return value if re.fullmatch(r"[a-z]{3,5}", value) else "inr"


def _headers() -> dict:
    headers = {"Accept": "application/json", "User-Agent": "AlgoRidge-student-project"}
    key = os.getenv("COINGECKO_DEMO_API_KEY", "").strip()
    if key:
        headers["x-cg-demo-api-key"] = key
    return headers


def _get_json(path: str, params: Optional[dict] = None):
    """GET from CoinGecko. Returns parsed JSON, or None on 404.

    Every other problem becomes a safe, clear API error. Details are logged on
    the server only.
    """
    try:
        resp = httpx.get(
            f"{BASE_URL}{path}",
            params=params,
            headers=_headers(),
            timeout=TIMEOUT,
            follow_redirects=True,
        )
    except httpx.TimeoutException:
        raise ProviderTimeoutError(
            "The crypto data provider took too long to respond. Please try again."
        )
    except httpx.HTTPError as exc:
        logger.warning("CoinGecko connection error: %r", exc)
        raise ProviderError("Could not reach the crypto data provider. Please try again later.")

    if resp.status_code == 404:
        return None
    if resp.status_code == 429:
        raise ProviderRateLimitError(
            "The crypto data provider's free tier allows only a limited number of "
            "requests per minute, and that limit was reached. Please wait a minute and try again."
        )
    if resp.status_code != 200:
        logger.warning("CoinGecko returned HTTP %s for %s", resp.status_code, path)
        raise ProviderError("The crypto data provider returned an error. Please try again later.")
    try:
        return resp.json()
    except ValueError:
        logger.warning("CoinGecko returned non-JSON content for %s", path)
        raise ProviderError("The crypto data provider returned an unreadable response.")


def _coin_label(coin: str) -> str:
    """Friendly name such as 'Bitcoin (BTC)'. Falls back to the id if lookup fails."""
    now = time.time()
    cached = _name_cache.get(coin)
    if cached and now - cached[0] < NAME_CACHE_SECONDS:
        return cached[1]
    fallback = coin.replace("-", " ").title()
    try:
        data = _get_json("/search", {"query": coin})
    except MarketDataError:
        return fallback  # a name lookup problem should never break the history
    coins = data.get("coins", []) if isinstance(data, dict) else []
    for item in coins:
        if item.get("id") == coin and item.get("name"):
            symbol = item.get("symbol")
            label = f"{item['name']} ({symbol})" if symbol else item["name"]
            _name_cache[coin] = (now, label)
            return label
    return fallback


def _fetch_prices(coin: str, vs: str) -> pd.Series:
    now = time.time()
    cached = _history_cache.get((coin, vs))
    if cached and now - cached[0] < HISTORY_CACHE_SECONDS:
        return cached[1].copy()

    payload = _get_json(
        f"/coins/{coin}/market_chart",
        {"vs_currency": vs, "days": MAX_HISTORY_DAYS, "interval": "daily"},
    )
    prices = payload.get("prices") if isinstance(payload, dict) else None
    if not prices:
        raise InstrumentNotFoundError(
            f"No price history found for '{coin}'. The id may be wrong, or the coin may "
            "not be available in the selected currency. Use "
            "GET /search?asset_type=crypto to find the right id (for example 'bitcoin')."
        )
    try:
        index = pd.to_datetime([p[0] for p in prices], unit="ms").normalize()  # UTC dates
        series = pd.Series([p[1] for p in prices], index=index, dtype="float64")
    except (TypeError, ValueError, IndexError):
        logger.warning("Unexpected CoinGecko price format for %s", coin)
        raise ProviderError("The crypto data provider returned an unreadable response.")

    _history_cache[(coin, vs)] = (now, series)
    return series.copy()


class CryptoProvider(BaseProvider):
    asset_types = (AssetType.CRYPTO,)
    source_name = "CoinGecko API (aggregated market prices, free tier)"

    def search(self, query: str, limit: int = 10) -> List[InstrumentInfo]:
        q = query.strip().lower()
        now = time.time()
        cached = _search_cache.get(q)
        if cached and now - cached[0] < SEARCH_CACHE_SECONDS:
            coins = cached[1]
        else:
            data = _get_json("/search", {"query": q})
            coins = data.get("coins", []) if isinstance(data, dict) else []
            _search_cache[q] = (now, coins)

        vs = _vs_currency().upper()
        results: List[InstrumentInfo] = []
        for item in coins:
            coin_id, name = item.get("id"), item.get("name")
            if not coin_id or not name:
                continue
            symbol = item.get("symbol")
            results.append(
                InstrumentInfo(
                    identifier=coin_id,
                    name=f"{name} ({symbol})" if symbol else name,
                    asset_type=AssetType.CRYPTO,
                    exchange=None,
                    market="Global",
                    currency=vs,
                    source=self.source_name,
                )
            )
            if len(results) >= limit:
                break
        return results

    def get_history(
        self,
        identifier: str,
        start: Optional[date] = None,
        end: Optional[date] = None,
    ) -> HistoricalSeries:
        coin = identifier.strip().lower()
        if not COIN_ID_PATTERN.match(coin):
            raise InvalidRequestError(
                "Crypto identifiers are CoinGecko coin ids such as 'bitcoin' or "
                "'ethereum'. Use GET /search?asset_type=crypto to find the id."
            )

        vs = _vs_currency()
        series = _fetch_prices(coin, vs)  # the free tier always returns the last 365 days
        label = _coin_label(coin)

        notes = [
            f"Prices are CoinGecko's aggregated market prices quoted in {vs.upper()}. "
            "CoinGecko is a data aggregator, not an exchange.",
            "Crypto trades 24/7. Each value is one daily price (UTC dates). The most "
            "recent value is a live price at the time of the request, not a daily close.",
            "Returns shown are price returns only (no staking rewards, airdrops or fees).",
            "CoinGecko's free tiers are for non-commercial use, with low request limits. "
            "A commercial product needs a paid plan.",
        ]
        limit_start = date.today() - timedelta(days=MAX_HISTORY_DAYS)
        if start is None or (limit_start - start).days > 7:
            notes.insert(
                0,
                "The free data plan provides only the last 365 days of history, so a "
                "longer period cannot be shown. Metrics cover the last year only.",
            )

        meta = SeriesMetadata(
            identifier=coin,
            name=label,
            asset_type=AssetType.CRYPTO,
            series_kind=SeriesKind.MARKET_PRICE,
            frequency=DataFrequency.DAILY,
            currency=vs.upper(),
            unit=f"{vs.upper()} per coin (daily price, UTC)",
            source=self.source_name,
            notes=notes,
        )
        return HistoricalSeries(metadata=meta, data=series)