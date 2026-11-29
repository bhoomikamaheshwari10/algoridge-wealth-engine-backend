"""Currency pair provider (Yahoo Finance).

Yahoo uses two symbol styles: the full pair USDINR=X and a shorthand INR=X
(which means USD/INR, with USD implied as the base currency).
"""
import re
from typing import List, Optional

from app.modules.module2_market_analysis.providers.stock_provider import YahooProvider
from app.modules.module2_market_analysis.schemas import AssetType

PAIR_PATTERN = re.compile(r"^([A-Z]{3})([A-Z]{3})=X$")     # USDINR=X
USD_SHORT_PATTERN = re.compile(r"^([A-Z]{3})=X$")          # INR=X  (USD base implied)


class ForexProvider(YahooProvider):
    asset_types = (AssetType.FOREX,)
    quote_types = ("CURRENCY",)
    show_exchange = False
    not_found_hint = (
        "Currency pairs look like USDINR=X or EURINR=X. Yahoo also uses the shorthand "
        "INR=X for USD/INR."
    )

    def describe_unit(self, identifier: str, currency: Optional[str]) -> str:
        symbol = identifier.strip().upper()
        match = PAIR_PATTERN.match(symbol)
        if match:
            base, quote = match.groups()
            return f"{quote} per 1 {base}"
        short = USD_SHORT_PATTERN.match(symbol)
        if short:
            return f"{short.group(1)} per 1 USD"
        return "exchange rate (quote currency per 1 unit of base currency)"

    def specific_notes(self) -> List[str]:
        return [
            "An exchange rate is the price of one currency in another. It is not an "
            "investment by itself. A rising rate means the base currency strengthened "
            "against the quote currency.",
            "Yahoo's daily close is taken at its own cut-off time and may differ from "
            "central-bank reference rates.",
        ]