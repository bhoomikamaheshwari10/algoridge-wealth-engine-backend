
import asyncio
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from app.modules.module2_market_analysis.exceptions import (
    InvalidRequestError,
    ProviderTimeoutError,
    UnsupportedAssetTypeError,
)
from app.modules.module2_market_analysis.providers.base import InstrumentInfo
from app.modules.module2_market_analysis.schemas import AssetType
from app.modules.module2_market_analysis.services.registry import (
    require_provider,
    unique_providers,
)

PROVIDER_TIMEOUT_SECONDS = 2.5
SEARCH_CACHE_TTL_SECONDS = 600
SEARCH_CACHE_FETCH_LIMIT = 50
@dataclass
class ProviderSearchResult:
    results: List[InstrumentInfo]
    total: int
    total_is_exact: bool

SearchCacheKey = Tuple[str, Optional[AssetType]]
SearchCacheValue = Tuple[float, ProviderSearchResult]

_search_cache: Dict[SearchCacheKey, SearchCacheValue] = {}
_cache_lock = threading.Lock()


def _get_cached_results(
    key: SearchCacheKey,
) -> Optional[ProviderSearchResult]:
    now = time.monotonic()

    with _cache_lock:
        cached = _search_cache.get(key)

        if cached is None:
            return None

        expires_at, search_result = cached

        if now >= expires_at:
            del _search_cache[key]
            return None

        return ProviderSearchResult(
            results=list(search_result.results),
            total=search_result.total,
            total_is_exact=search_result.total_is_exact,
        )


def _store_cached_results(
    key: SearchCacheKey,
    search_result: ProviderSearchResult,
) -> None:
    expires_at = time.monotonic() + SEARCH_CACHE_TTL_SECONDS

    cached_result = ProviderSearchResult(
        results=list(search_result.results),
        total=search_result.total,
        total_is_exact=search_result.total_is_exact,
    )

    with _cache_lock:
        _search_cache[key] = (expires_at, cached_result)

def _match_rank(item: InstrumentInfo, query: str) -> int:
    search_query = query.casefold()
    name = item.name.casefold()
    identifier = item.identifier.casefold()

    if name == search_query or identifier == search_query:
        return 0

    if name.startswith(search_query) or identifier.startswith(search_query):
        return 1

    if search_query in name or search_query in identifier:
        return 2

    return 3


async def _search_provider(provider, query: str, limit: int):
    """Run one synchronous provider search with a timeout."""
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(provider.search, query, limit),
            timeout=PROVIDER_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        raise ProviderTimeoutError(
            "The data provider took too long to respond."
        ) from exc

async def _search_provider_with_total(
    provider,
    query: str,
    limit: int,
) -> ProviderSearchResult:
    """Search a provider and report whether its total is exact."""

    search_with_total = getattr(provider, "search_with_total", None)

    if callable(search_with_total):
        try:
            results, total = await asyncio.wait_for(
                asyncio.to_thread(search_with_total, query, limit),
                timeout=PROVIDER_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError as exc:
            raise ProviderTimeoutError(
                "The data provider took too long to respond."
            ) from exc

        return ProviderSearchResult(
            results=results,
            total=total,
            total_is_exact=True,
        )

    results = await _search_provider(provider, query, limit)

    return ProviderSearchResult(
        results=results,
        total=len(results),
        total_is_exact=False,
    )

async def search_investments(
    query: str,
    asset_type: Optional[AssetType],
    limit: int = 10,
) -> ProviderSearchResult:

    query = (query or "").strip()

    if len(query) < 2:
        raise InvalidRequestError(
            "Search query must contain at least 2 characters."
        )

    cache_key: SearchCacheKey = (query.casefold(), asset_type)

    cached_result = _get_cached_results(cache_key)
    if cached_result is not None:
        return cached_result

    fetch_limit = max(SEARCH_CACHE_FETCH_LIMIT, limit)

    # Search only the selected provider.
    if asset_type is not None:
        provider = require_provider(asset_type)

        provider_result = await _search_provider_with_total(
            provider,
            query,
            fetch_limit,
        )

        ranked_results = sorted(
            provider_result.results,
            key=lambda item: _match_rank(item, query),
        )

        search_result = ProviderSearchResult(
            results=ranked_results,
            total=provider_result.total,
            total_is_exact=provider_result.total_is_exact,
        )

        _store_cached_results(cache_key, search_result)
        return search_result

    providers = unique_providers()

    if not providers:
        raise UnsupportedAssetTypeError(
            "No data providers are available yet."
        )

    tasks = [
        _search_provider_with_total(provider, query, fetch_limit)
        for provider in providers
    ]

    provider_results = await asyncio.gather(
        *tasks,
        return_exceptions=True,
    )

    successful_results = [
        result
        for result in provider_results
        if isinstance(result, ProviderSearchResult)
    ]

    merged: List[InstrumentInfo] = []

    longest = max(
        (len(result.results) for result in successful_results),
        default=0,
    )

    # Round-robin merge to avoid favouring one provider.
    for index in range(longest):
        for provider_result in successful_results:
            if index < len(provider_result.results):
                merged.append(provider_result.results[index])

    ranked_results = sorted(
        merged,
        key=lambda item: _match_rank(item, query),
    )

    # A failed provider means the combined total cannot be exact.
    all_providers_succeeded = (
        len(successful_results) == len(providers)
    )

    total = sum(
        result.total for result in successful_results
    )

    total_is_exact = (
        all_providers_succeeded
        and all(result.total_is_exact for result in successful_results)
    )

    search_result = ProviderSearchResult(
        results=ranked_results,
        total=total,
        total_is_exact=total_is_exact,
    )

    # Don't cache when every provider failed.
    if successful_results:
        _store_cached_results(cache_key, search_result)

    return search_result