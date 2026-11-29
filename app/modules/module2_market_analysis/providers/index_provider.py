"""Market index provider (Yahoo Finance). Examples: ^NSEI (Nifty 50), ^BSESN (Sensex)."""
from typing import List, Optional

from app.modules.module2_market_analysis.providers.stock_provider import YahooProvider
from app.modules.module2_market_analysis.schemas import AssetType


class IndexProvider(YahooProvider):
    asset_types = (AssetType.INDEX,)
    quote_types = ("INDEX",)
    show_exchange = False
    not_found_hint = (
        "Index symbols usually start with ^ (for example ^NSEI for Nifty 50, "
        "^BSESN for Sensex, ^GSPC for the S&P 500)."
    )

    def describe_unit(self, identifier: str, currency: Optional[str]) -> str:
        return "index points (price index)"

    def specific_notes(self) -> List[str]:
        return [
            "An index is a calculated number, not something you can buy directly. "
            "Funds and ETFs that track it have expenses and tracking error.",
            "This is a price index: dividends are NOT included, so returns are price "
            "returns, not total returns.",
        ]