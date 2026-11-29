"""ETF provider (Yahoo Finance)."""
import re
from typing import List, Optional

from app.modules.module2_market_analysis.providers.stock_provider import YahooProvider
from app.modules.module2_market_analysis.schemas import AssetType


class EtfProvider(YahooProvider):
    asset_types = (AssetType.ETF,)
    quote_types = ("ETF",)
    # Yahoo sometimes labels Indian ETFs as EQUITY, so also accept by name.
    keyword_quote_types = ("EQUITY",)
    name_pattern = re.compile(r"\b(ETF|BEES|EXCHANGE TRADED FUND)\b", re.IGNORECASE)
    not_found_hint = (
        "Indian ETFs use the .NS suffix (for example NIFTYBEES.NS). "
        "US ETFs use plain tickers such as SPY."
    )

    def describe_unit(self, identifier: str, currency: Optional[str]) -> str:
        return f"{currency or 'currency'} per unit (closing market price)"

    def specific_notes(self) -> List[str]:
        return [
            "This is the ETF's traded market price, which can differ slightly from its "
            "NAV (premium or discount).",
            "Closing prices are split-adjusted. Whether dividends are reflected depends on "
            "the ETF: many Indian index ETFs keep dividends inside the fund, which lifts "
            "their price, while ETFs that pay distributions out do not include those "
            "payouts here. So an ETF can differ from the price index it tracks.",
            "An ETF's return includes fund expenses and tracking error, so it differs "
            "slightly from the index or asset it follows.",
        ]