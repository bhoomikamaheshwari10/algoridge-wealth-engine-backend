"""REIT and InvIT providers.

Prices come from Yahoo Finance (unofficial). Search uses a catalogue of Indian
listed trusts that scripts/build_reit_invit_catalogue.py builds and verifies
against real Yahoo price history. History accepts any Yahoo symbol, so non-Indian
REITs also work, with a note when the symbol is not in the Indian list.
"""
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import List, Optional

from app.modules.module2_market_analysis.exceptions import DataUnavailableError
from app.modules.module2_market_analysis.providers.base import InstrumentInfo
from app.modules.module2_market_analysis.providers.stock_provider import YahooProvider
from app.modules.module2_market_analysis.schemas import AssetType

logger = logging.getLogger(__name__)


CATALOGUE_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "india_reit_invit_catalogue.json"
)

CATALOGUE_CACHE_TTL_SECONDS = 24 * 60 * 60

_catalogue_cache: Optional[List[dict]] = None
_catalogue_cached_at = 0.0
_catalogue_lock = threading.Lock()


def _load_catalogue() -> List[dict]:
    """Load and cache the complete REIT/InvIT catalogue."""
    global _catalogue_cache, _catalogue_cached_at

    with _catalogue_lock:
        now = time.time()

        if (
            _catalogue_cache is not None
            and now - _catalogue_cached_at < CATALOGUE_CACHE_TTL_SECONDS
        ):
            return list(_catalogue_cache)

        try:
            data = json.loads(CATALOGUE_PATH.read_text(encoding="utf-8"))

            if not isinstance(data, dict) or not isinstance(
                data.get("entries"), list
            ):
                raise ValueError("Invalid catalogue structure")

            entries = [
                entry
                for entry in data["entries"]
                if isinstance(entry, dict)
                and entry.get("name")
                and entry.get("symbol")
                and entry.get("type")
            ]

            _catalogue_cache = entries
            _catalogue_cached_at = now

            return list(entries)

        except (OSError, ValueError) as exc:
            logger.error("REIT/InvIT catalogue could not be read: %r", exc)

            if _catalogue_cache is not None:
                logger.warning("Using stale REIT/InvIT catalogue.")
                return list(_catalogue_cache)

            raise DataUnavailableError(
                "The REIT/InvIT list is not available right now."
            )


def _load_entries(trust_type: str) -> List[dict]:
    """Return entries for one trust type from the cached catalogue."""
    return [
        entry
        for entry in _load_catalogue()
        if entry.get("type") == trust_type
    ]


    def _load_entries(trust_type: str) -> List[dict]:
        """Return entries for one trust type from the cached catalogue."""
        return [
            entry
            for entry in _load_catalogue()
            if entry.get("type") == trust_type
        ]




class ListedTrustProvider(YahooProvider):
    trust_type = ""
    search_words = ""
    unknown_symbol_note = ""

    def describe_unit(self, identifier: str, currency: Optional[str]) -> str:
        return f"{currency or 'currency'} per unit (closing market price)"

    def warm_cache(self) -> None:
        """Load the REIT/InvIT catalogue during application startup."""
        try:
            _load_catalogue()
            logger.info("REIT/InvIT catalogue warmed successfully.")
        except DataUnavailableError:
            logger.warning(
                "Could not warm REIT/InvIT catalogue; "
                "it will retry when a search is requested."
            )
        
    def search_with_total(
        self,
        query: str,
        limit: int = 10,
    ) -> tuple[List[InstrumentInfo], int]:
        tokens = re.findall(r"[a-z0-9]+", query.casefold())

        if not tokens:
            return [], 0

        results: List[InstrumentInfo] = []

        for entry in _load_entries(self.trust_type):
            text = (
                f"{entry['name']} {entry['symbol']} {self.search_words}"
            ).casefold()

            if all(token in text for token in tokens):
                results.append(
                    InstrumentInfo(
                        identifier=entry["symbol"],
                        name=entry["name"],
                        asset_type=self.asset_types[0],
                        exchange=entry.get("exchange"),
                        market=f"India ({entry.get('exchange', 'NSE')})",
                        currency=entry.get("currency", "INR"),
                        source=self.source_name,
                    )
                )

        total = len(results)
        return results[:limit], total

    def search(self, query: str, limit: int = 10) -> List[InstrumentInfo]:
        results, _ = self.search_with_total(query, limit)
        return results

    def build_notes(self, identifier: str, exchange: Optional[str]) -> List[str]:
        notes = super().build_notes(identifier, exchange)
        try:
            known = {e["symbol"].upper() for e in _load_entries(self.trust_type)}
        except DataUnavailableError:
            known = set()
        if identifier.strip().upper() not in known:
            notes.insert(0, self.unknown_symbol_note)
        return notes

    def build_notes(self, identifier: str, exchange: Optional[str]) -> List[str]:
        notes = super().build_notes(identifier, exchange)
        try:
            known = {e["symbol"].upper() for e in _load_entries(self.trust_type)}
        except DataUnavailableError:
            known = set()
        if identifier.strip().upper() not in known:
            notes.insert(0, self.unknown_symbol_note)
        return notes


class ReitProvider(ListedTrustProvider):
    asset_types = (AssetType.REIT,)
    trust_type = "reit"
    search_words = "reit real estate investment trust"
    not_found_hint = "Use GET /search?asset_type=reit to find the symbol (for example EMBASSY.NS)."
    unknown_symbol_note = (
        "This symbol is not in AlgoRidge's verified list of Indian REITs. It is analysed "
        "as the listed unit you specified."
    )

    def specific_notes(self) -> List[str]:
        return [
            "REIT units trade like shares. The price shown is the traded unit price.",
            "Under SEBI rules a REIT passes most of its cash flow to unitholders as regular "
            "distributions. Those payouts are NOT in the price, so price return understates "
            "what an investor actually received, and the unit price usually dips when a "
            "distribution is paid.",
            "Indian REITs have short listing histories (the first listed in 2019), so long "
            "periods are shortened to the available data.",
        ]


class InvitProvider(ListedTrustProvider):
    asset_types = (AssetType.INVIT,)
    trust_type = "invit"
    search_words = "invit infrastructure investment trust"
    not_found_hint = "Use GET /search?asset_type=invit to find the symbol (for example INDIGRID.NS)."
    unknown_symbol_note = (
        "This symbol is not in AlgoRidge's verified list of Indian InvITs. It is analysed "
        "as the listed unit you specified."
    )

    def specific_notes(self) -> List[str]:
        return [
            "InvIT units trade like shares. The price shown is the traded unit price.",
            "An InvIT passes most of its cash flow to unitholders as distributions, which can "
            "mix interest, dividends and repayment of capital. These payouts are NOT in the "
            "price, so price return understates what an investor actually received.",
            "Publicly listed InvITs are few and recent, so long periods are shortened to the "
            "available data.",
        ]