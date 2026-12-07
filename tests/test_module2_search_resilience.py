
import asyncio
import time
from types import SimpleNamespace

import pytest

from app.modules.module2_market_analysis.exceptions import ProviderTimeoutError
from app.modules.module2_market_analysis.schemas import AssetType
from app.modules.module2_market_analysis.services import search_service


def make_result(identifier, name):
    return SimpleNamespace(
        identifier=identifier,
        name=name,
    )


@pytest.fixture(autouse=True)
def clear_search_cache():
    with search_service._cache_lock:
        search_service._search_cache.clear()
    yield
    with search_service._cache_lock:
        search_service._search_cache.clear()


def test_provider_timeout_raises_provider_timeout_error(monkeypatch):
    monkeypatch.setattr(
        search_service,
        "PROVIDER_TIMEOUT_SECONDS",
        0.01,
    )

    def slow_search(query, limit):
        time.sleep(0.1)
        return []

    provider = SimpleNamespace(search=slow_search)

    with pytest.raises(ProviderTimeoutError):
        asyncio.run(
            search_service._search_provider(
                provider,
                "TCS",
                10,
            )
        )


def test_failed_provider_does_not_block_successful_provider(monkeypatch):
    successful_provider = SimpleNamespace(name="successful")
    failed_provider = SimpleNamespace(name="failed")

    monkeypatch.setattr(
        search_service,
        "unique_providers",
        lambda: [successful_provider, failed_provider],
    )

    async def fake_provider_search(provider, query, limit):
        if provider.name == "failed":
            raise ProviderTimeoutError("Provider timed out.")

        return search_service.ProviderSearchResult(
            results=[
                make_result("TCS", "Tata Consultancy Services"),
            ],
            total=1,
            total_is_exact=True,
        )

    monkeypatch.setattr(
        search_service,
        "_search_provider_with_total",
        fake_provider_search,
    )

    result = asyncio.run(
        search_service.search_investments(
            "TCS",
            None,
            10,
        )
    )

    assert len(result.results) == 1
    assert result.results[0].identifier == "TCS"
    assert result.total == 1
    assert result.total_is_exact is False


def test_all_failed_providers_are_not_cached(monkeypatch):
    providers = [
        SimpleNamespace(name="provider1"),
        SimpleNamespace(name="provider2"),
    ]

    calls = {"count": 0}

    monkeypatch.setattr(
        search_service,
        "unique_providers",
        lambda: providers,
    )

    async def failing_search(provider, query, limit):
        calls["count"] += 1
        raise ProviderTimeoutError("Provider timed out.")

    monkeypatch.setattr(
        search_service,
        "_search_provider_with_total",
        failing_search,
    )

    first_result = asyncio.run(
        search_service.search_investments("TCS", None, 10)
    )

    second_result = asyncio.run(
        search_service.search_investments("TCS", None, 10)
    )

    assert first_result.results == []
    assert second_result.results == []
    assert calls["count"] == 4
