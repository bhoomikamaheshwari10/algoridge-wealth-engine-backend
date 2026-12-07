"""Maps each asset type to the provider that serves it.

To add a new data source later: build the provider, then add one
register_provider(...) line at the bottom of this file.
"""
from typing import Dict, List, Optional

from app.modules.module2_market_analysis.catalog import CATEGORIES
from app.modules.module2_market_analysis.exceptions import UnsupportedAssetTypeError
from app.modules.module2_market_analysis.providers.base import BaseProvider
from app.modules.module2_market_analysis.providers.mutual_fund_provider import MutualFundProvider
from app.modules.module2_market_analysis.providers.commodity_provider import (
    CommodityProvider,
    GoldProvider,
    SilverProvider,
)
from app.modules.module2_market_analysis.providers.crypto_provider import CryptoProvider
from app.modules.module2_market_analysis.providers.etf_provider import EtfProvider
from app.modules.module2_market_analysis.providers.fixed_income_provider import EpfProvider, PpfProvider
from app.modules.module2_market_analysis.providers.forex_provider import ForexProvider
from app.modules.module2_market_analysis.providers.index_provider import IndexProvider
from app.modules.module2_market_analysis.providers.stock_provider import StockProvider
from app.modules.module2_market_analysis.providers.trust_provider import InvitProvider, ReitProvider
from app.modules.module2_market_analysis.schemas import AssetType

_PROVIDERS: Dict[AssetType, BaseProvider] = {}


def register_provider(provider: BaseProvider) -> None:
    for asset_type in provider.asset_types:
        _PROVIDERS[asset_type] = provider


def get_provider(asset_type: AssetType) -> Optional[BaseProvider]:
    return _PROVIDERS.get(asset_type)


def is_available(asset_type: AssetType) -> bool:
    return asset_type in _PROVIDERS


def unique_providers() -> List[BaseProvider]:
    seen, result = set(), []
    for provider in _PROVIDERS.values():
        if id(provider) not in seen:
            seen.add(id(provider))
            result.append(provider)
    return result

def warm_provider_caches() -> None:
    """Warm all provider master-list caches during application startup."""
    warmed_methods = set()

    for provider in unique_providers():
        warm_cache = getattr(provider, "warm_cache", None)

        if not callable(warm_cache):
            continue

        method = getattr(warm_cache, "__func__", warm_cache)

        if method in warmed_methods:
            continue

        warm_cache()
        warmed_methods.add(method)

def require_provider(asset_type: AssetType) -> BaseProvider:
    """Return the provider, or raise a clear error if there isn't one yet."""
    provider = get_provider(asset_type)
    if provider is not None:
        return provider

    category = next((c for c in CATEGORIES if c.id == asset_type), None)
    if category is not None and not category.historical_data_supported:
        raise UnsupportedAssetTypeError(
            f"'{asset_type.value}' is not supported: {category.notes} "
            "No data is shown rather than estimated data."
        )
    raise UnsupportedAssetTypeError(
        f"Asset type '{asset_type.value}' is defined but its data provider is "
        "not implemented yet. Call GET /categories to see which types are available."
    )


# ---- Register providers here ----
register_provider(StockProvider())
register_provider(MutualFundProvider())
register_provider(EtfProvider())
register_provider(IndexProvider())
register_provider(ForexProvider())
register_provider(GoldProvider())
register_provider(SilverProvider())
register_provider(CommodityProvider())
register_provider(CryptoProvider())
register_provider(ReitProvider())
register_provider(InvitProvider())
register_provider(PpfProvider())
register_provider(EpfProvider())