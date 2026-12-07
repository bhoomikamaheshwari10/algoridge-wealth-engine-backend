
import asyncio
from types import SimpleNamespace

import pytest

from app.modules.module2_market_analysis.exceptions import ProviderTimeoutError
from app.modules.module2_market_analysis.schemas import AssetType
from app.modules.module2_market_analysis.services import search_service


@pytest.fixture(autouse=True)
def clear_search_cache():
    search_service._search_cache.clear()
    yield
    search_service._search_cache.clear()


def make_result(identifier, name):
    return SimpleNamespace(
        identifier=identifier,
        name=name,
    )


def test_repeated_query_uses_cache(monkeypatch):
    calls = {"count": 0}
    provider = SimpleNamespace()
    result = make_result("TCS.NS", "Tata Consultancy Services")

    monkeypatch.setattr(
        search_service,
        "require_provider",
        lambda asset_type: provider,
    )

    async def fake_search(provider, query, limit):
        calls["count"] += 1
        return [result]

    monkeypatch.setattr(search_service, "_search_provider", fake_search)

    first = asyncio.run(
        search_service.search_investments("TCS", AssetType.STOCK)
    )
    second = asyncio.run(
        search_service.search_investments(" tcs ", AssetType.STOCK)
    )

    assert calls["count"] == 1
    assert first == second


def test_different_asset_types_use_separate_cache_entries(monkeypatch):
    calls = {"count": 0}

    monkeypatch.setattr(
        search_service,
        "require_provider",
        lambda asset_type: asset_type,
    )

    async def fake_search(provider, query, limit):
        calls["count"] += 1
        return [make_result(str(provider), f"{provider} result")]

    monkeypatch.setattr(search_service, "_search_provider", fake_search)

    asyncio.run(
        search_service.search_investments("gold", AssetType.GOLD)
    )
    asyncio.run(
        search_service.search_investments("gold", AssetType.STOCK)
    )

    assert calls["count"] == 2


def test_expired_cache_entry_triggers_new_search(monkeypatch):
    calls = {"count": 0}
    clock = {"value": 100.0}
    provider = SimpleNamespace()

    monkeypatch.setattr(
        search_service,
        "require_provider",
        lambda asset_type: provider,
    )
    monkeypatch.setattr(
        search_service.time,
        "monotonic",
        lambda: clock["value"],
    )

    async def fake_search(provider, query, limit):
        calls["count"] += 1
        return [make_result("GOLD", "Gold")]

    monkeypatch.setattr(search_service, "_search_provider", fake_search)

    asyncio.run(
        search_service.search_investments("gold", AssetType.GOLD)
    )

    clock["value"] += search_service.SEARCH_CACHE_TTL_SECONDS + 1

    asyncio.run(
        search_service.search_investments("gold", AssetType.GOLD)
    )

    assert calls["count"] == 2


def test_failed_search_is_not_cached(monkeypatch):
    calls = {"count": 0}
    provider = SimpleNamespace()

    monkeypatch.setattr(
        search_service,
        "require_provider",
        lambda asset_type: provider,
    )

    async def failing_search(provider, query, limit):
        calls["count"] += 1
        raise ProviderTimeoutError("Provider timed out")

    monkeypatch.setattr(search_service, "_search_provider", failing_search)

    for _ in range(2):
        with pytest.raises(ProviderTimeoutError):
            asyncio.run(
                search_service.search_investments("TCS", AssetType.STOCK)
            )

    assert calls["count"] == 2

def test_search_returns_exact_provider_total(monkeypatch):
    provider = SimpleNamespace()
    calls = {"count": 0}

    results = [
        make_result("GOLD1", "Gold"),
        make_result("GOLD2", "Gold ETF"),
    ]

    monkeypatch.setattr(
        search_service,
        "require_provider",
        lambda asset_type: provider,
    )

    def fake_search_with_total(query, limit):
        calls["count"] += 1
        return results, 25

    monkeypatch.setattr(
        provider,
        "search_with_total",
        fake_search_with_total,
        raising=False,
    )

    result = asyncio.run(
        search_service.search_investments("gold", AssetType.GOLD)
    )

    assert len(result.results) == 2
    assert result.total == 25
    assert result.total_is_exact is True
    assert calls["count"] == 1

def test_cached_search_preserves_total_metadata(monkeypatch):
    provider = SimpleNamespace()
    calls = {"count": 0}

    monkeypatch.setattr(
        search_service,
        "require_provider",
        lambda asset_type: provider,
    )

    def fake_search_with_total(query, limit):
        calls["count"] += 1
        return [make_result("GOLD", "Gold")], 12

    monkeypatch.setattr(
        provider,
        "search_with_total",
        fake_search_with_total,
        raising=False,
    )

    first = asyncio.run(
        search_service.search_investments("gold", AssetType.GOLD)
    )

    second = asyncio.run(
        search_service.search_investments("gold", AssetType.GOLD)
    )

    assert calls["count"] == 1
    assert first.total == second.total == 12
    assert first.total_is_exact is True
    assert second.total_is_exact is True
    assert first.results == second.results