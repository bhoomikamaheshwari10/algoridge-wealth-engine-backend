"""REIT and InvIT providers.

Prices come from Yahoo Finance (unofficial). Search uses a catalogue of Indian
listed trusts that scripts/build_reit_invit_catalogue.py builds and verifies
against real Yahoo price history. History accepts any Yahoo symbol, so non-Indian
REITs also work, with a note when the symbol is not in the Indian list.
"""
import json
import logging
import re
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


def _load_entries(trust_type: str) -> List[dict]:
    try:
        data = json.loads(CATALOGUE_PATH.read_text(encoding="utf-8"))
        return [e for e in data.get("entries", []) if e.get("type") == trust_type]
    except (OSError, ValueError) as exc:
        logger.error("REIT/InvIT catalogue could not be read: %r", exc)
        raise DataUnavailableError("The REIT/InvIT list is not available right now.")


class ListedTrustProvider(YahooProvider):
    trust_type = ""
    search_words = ""
    unknown_symbol_note = ""

    def describe_unit(self, identifier: str, currency: Optional[str]) -> str:
        return f"{currency or 'currency'} per unit (closing market price)"

    def search(self, query: str, limit: int = 10) -> List[InstrumentInfo]:
        tokens = re.findall(r"[a-z0-9]+", query.lower())
        if not tokens:
            return []
        results: List[InstrumentInfo] = []
        for entry in _load_entries(self.trust_type):
            text = f"{entry['name']} {entry['symbol']} {self.search_words}".lower()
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
        return results[:limit]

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