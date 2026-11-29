"""Yahoo Finance providers (via the `yfinance` library).

YahooProvider holds all the shared logic. StockProvider (this file) and
EtfProvider / ForexProvider / IndexProvider (other files) only change a few
settings, so a new Yahoo-based asset type needs about 20 lines.

IMPORTANT: yfinance is an unofficial wrapper around Yahoo Finance. It is not an
exchange feed, data can be delayed or revised, and Yahoo's terms of use must be
checked before using it in a deployed commercial product.
"""
import logging
import re
import time
from datetime import date
from typing import Dict, List, Optional, Tuple

import yfinance as yf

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

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 15
SEARCH_CACHE_SECONDS = 300

# Several providers search Yahoo with the same text. Caching the answer for a few
# minutes avoids repeated calls (and Yahoo rate limits).
_search_cache: Dict[Tuple[str, int], Tuple[float, list]] = {}


def translate_provider_error(exc: Exception) -> MarketDataError:
    """Turn any library error into a safe, clear API error.

    The original error is logged on the server only, never shown to the client.
    """
    logger.warning("Yahoo Finance call failed: %r", exc)
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if "timeout" in name or "timed out" in msg or "timeout" in msg:
        return ProviderTimeoutError(
            "The market data provider took too long to respond. Please try again."
        )
    if "ratelimit" in name or "too many requests" in msg or "429" in msg:
        return ProviderRateLimitError(
            "The market data provider is rate-limiting requests. Please wait a minute and try again."
        )
    return ProviderError(
        "The market data provider returned an error. Please try again later."
    )


def describe_market(symbol: str, exchange: Optional[str]) -> Optional[str]:
    upper = symbol.upper()
    if upper.endswith(".NS"):
        return "India (NSE)"
    if upper.endswith(".BO"):
        return "India (BSE)"
    return exchange


def _yahoo_search(query: str, max_results: int) -> list:
    key = (query.strip().lower(), max_results)
    now = time.time()
    cached = _search_cache.get(key)
    if cached and now - cached[0] < SEARCH_CACHE_SECONDS:
        return cached[1]
    try:
        quotes = yf.Search(query, max_results=max_results).quotes or []
    except Exception as exc:  # noqa: BLE001
        raise translate_provider_error(exc)
    _search_cache[key] = (now, quotes)
    return quotes


class YahooProvider(BaseProvider):
    """Shared Yahoo Finance logic. Subclasses override the settings below."""

    source_name = "Yahoo Finance (via yfinance, unofficial)"

    # Yahoo 'quoteType' values accepted outright in search
    quote_types: Tuple[str, ...] = ()
    # quoteTypes accepted only when the name matches name_pattern
    keyword_quote_types: Tuple[str, ...] = ()
    name_pattern: Optional["re.Pattern"] = None
    # names matching this are never returned by this provider's search
    exclude_pattern: Optional["re.Pattern"] = None

    not_found_hint = ""
    show_exchange = True

    # ---- hooks subclasses can override ----
    def describe_unit(self, identifier: str, currency: Optional[str]) -> str:
        return f"{currency or 'currency'} per share (closing price)"

    def specific_notes(self) -> List[str]:
        return []

    def build_notes(self, identifier: str, exchange: Optional[str]) -> List[str]:
        notes = self.specific_notes()
        notes.append("Data comes from an unofficial source and may be delayed or revised.")
        if self.show_exchange:
            notes.append(f"Exchange: {describe_market(identifier, exchange) or 'unknown'}.")
        return notes

    # ---- search ----
    def _accepts(self, quote: dict, name: str) -> bool:
        if self.exclude_pattern and self.exclude_pattern.search(name):
            return False
        qtype = quote.get("quoteType")
        if qtype in self.quote_types:
            return True
        if qtype in self.keyword_quote_types and self.name_pattern is not None:
            return bool(self.name_pattern.search(name))
        return False

    def search(self, query: str, limit: int = 10) -> List[InstrumentInfo]:
        # Ask Yahoo for extra results, because we filter by type afterwards
        quotes = _yahoo_search(query, min(max(limit * 3, 15), 30))
        results: List[InstrumentInfo] = []
        for q in quotes:
            symbol = q.get("symbol")
            if not symbol:
                continue
            name = q.get("longname") or q.get("shortname") or symbol
            if not self._accepts(q, name):
                continue
            exchange = q.get("exchDisp") or q.get("exchange")
            results.append(
                InstrumentInfo(
                    identifier=symbol,
                    name=name,
                    asset_type=self.asset_types[0],
                    exchange=exchange,
                    market=describe_market(symbol, exchange),
                    currency=None,  # confirmed when history is fetched
                    source=self.source_name,
                )
            )
        return results[:limit]

    # ---- history ----
    def get_history(
        self,
        identifier: str,
        start: Optional[date] = None,
        end: Optional[date] = None,
    ) -> HistoricalSeries:
        kwargs = {
            "interval": "1d",
            "auto_adjust": False,  # raw 'Close' (split-adjusted, dividends NOT added)
            "actions": False,
            "timeout": REQUEST_TIMEOUT_SECONDS,
        }
        if start is not None:
            kwargs["start"] = start.isoformat()
            if end is not None:
                kwargs["end"] = end.isoformat()
        else:
            kwargs["period"] = "max"

        try:
            ticker = yf.Ticker(identifier)
            df = ticker.history(**kwargs)
        except MarketDataError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise translate_provider_error(exc)

        if df is None or df.empty:
            raise InstrumentNotFoundError(
                f"No price data found for '{identifier}'. The symbol may be invalid, "
                "delisted, or have no trading history in the selected period. "
                f"{self.not_found_hint}".strip()
            )
        if "Close" not in df.columns:
            raise ProviderError("The provider response did not contain closing prices.")

        currency, exchange, name = None, None, None
        try:
            meta = ticker.history_metadata or {}
            currency = meta.get("currency")
            exchange = meta.get("exchangeName")
            name = meta.get("longName") or meta.get("shortName")
        except Exception:  # noqa: BLE001
            pass

        series_meta = SeriesMetadata(
            identifier=identifier.upper(),
            name=name or identifier.upper(),
            asset_type=self.asset_types[0],
            series_kind=SeriesKind.MARKET_PRICE,
            frequency=DataFrequency.DAILY,
            currency=currency,
            unit=self.describe_unit(identifier, currency),
            source=self.source_name,
            notes=self.build_notes(identifier, exchange),
        )
        return HistoricalSeries(metadata=series_meta, data=df["Close"])


class StockProvider(YahooProvider):
    asset_types = (AssetType.STOCK,)
    quote_types = ("EQUITY",)
    # Yahoo labels some Indian ETFs (for example Nifty BeES) as EQUITY.
    # Keep those out of stock search; the ETF provider handles them.
    exclude_pattern = re.compile(r"\b(ETF|BEES)\b", re.IGNORECASE)
    not_found_hint = "For NSE use the .NS suffix (e.g. TCS.NS), for BSE use .BO."

    def specific_notes(self) -> List[str]:
        return [
            "Closing prices are adjusted for stock splits but dividends are NOT included, "
            "so returns are price returns, not total returns."
        ]