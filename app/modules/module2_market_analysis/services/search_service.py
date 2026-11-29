from typing import List, Optional

from app.modules.module2_market_analysis.exceptions import (
    InvalidRequestError,
    MarketDataError,
    UnsupportedAssetTypeError,
)
from app.modules.module2_market_analysis.providers.base import InstrumentInfo
from app.modules.module2_market_analysis.schemas import AssetType
from app.modules.module2_market_analysis.services.registry import (
    require_provider,
    unique_providers,
)


def search_investments(
    query: str, asset_type: Optional[AssetType], limit: int = 10
) -> List[InstrumentInfo]:
    query = (query or "").strip()
    if not query:
        raise InvalidRequestError("Search query must not be empty.")

    if asset_type is not None:
        return require_provider(asset_type).search(query, limit)

    # No asset_type given: search every available provider
    providers = unique_providers()
    if not providers:
        raise UnsupportedAssetTypeError("No data providers are available yet.")

    per_provider: List[List[InstrumentInfo]] = []
    for provider in providers:
        try:
            per_provider.append(provider.search(query, limit))
        except MarketDataError:
            continue  # one provider failing should not break the whole search

    # Take results in turns (1st of each provider, then 2nd of each, ...) so one
    # category cannot fill the whole list.
    merged: List[InstrumentInfo] = []
    longest = max((len(r) for r in per_provider), default=0)
    for i in range(longest):
        for results in per_provider:
            if i < len(results):
                merged.append(results[i])
    return merged[:limit]