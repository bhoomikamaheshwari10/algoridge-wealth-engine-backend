
import asyncio
from types import SimpleNamespace

from app.modules.module2_market_analysis.schemas import AssetType
from app.modules.module2_market_analysis.services.search_service import (
    ProviderSearchResult,
)
from app.modules.module2_market_analysis import routes


def make_result(identifier, name):
    return SimpleNamespace(
        identifier=identifier,
        name=name,
        asset_type=AssetType.STOCK,
        exchange="NSE",
        market="India",
        currency="INR",
        source="test",
    )


def test_first_page_pagination(monkeypatch):
    results = [
        make_result("TCS", "Tata Consultancy Services"),
        make_result("TCS2", "TCS Holdings"),
        make_result("TCS3", "TCS Technologies"),
    ]

    async def fake_search(query, asset_type, limit):
        return ProviderSearchResult(
            results=results,
            total=5,
            total_is_exact=True,
        )

    monkeypatch.setattr(routes, "search_investments", fake_search)

    response = asyncio.run(
        routes.search(
            query="TCS",
            asset_type=AssetType.STOCK,
            limit=2,
            offset=0,
        )
    )

    assert response.count == 2
    assert response.total == 5
    assert response.limit == 2
    assert response.offset == 0
    assert response.has_more is True
    assert response.total_is_exact is True
    assert len(response.results) == 2


def test_second_page_pagination(monkeypatch):
    results = [
        make_result("TCS", "Tata Consultancy Services"),
        make_result("TCS2", "TCS Holdings"),
        make_result("TCS3", "TCS Technologies"),
        make_result("TCS4", "TCS Global"),
        make_result("TCS5", "TCS Services"),
    ]

    async def fake_search(query, asset_type, limit):
        return ProviderSearchResult(
            results=results,
            total=5,
            total_is_exact=True,
        )

    monkeypatch.setattr(routes, "search_investments", fake_search)

    response = asyncio.run(
        routes.search(
            query="TCS",
            asset_type=AssetType.STOCK,
            limit=2,
            offset=2,
        )
    )

    assert response.count == 2
    assert response.results[0].identifier == "TCS3"
    assert response.results[1].identifier == "TCS4"
    assert response.has_more is True
    assert response.total == 5


def test_last_page_has_more_false(monkeypatch):
    results = [
        make_result("TCS", "Tata Consultancy Services"),
        make_result("TCS2", "TCS Holdings"),
        make_result("TCS3", "TCS Technologies"),
    ]

    async def fake_search(query, asset_type, limit):
        return ProviderSearchResult(
            results=results,
            total=3,
            total_is_exact=True,
        )

    monkeypatch.setattr(routes, "search_investments", fake_search)

    response = asyncio.run(
        routes.search(
            query="TCS",
            asset_type=AssetType.STOCK,
            limit=2,
            offset=2,
        )
    )

    assert response.count == 1
    assert response.has_more is False
    assert response.total_is_exact is True


def test_approximate_total_uses_fetched_results(monkeypatch):
    results = [
        make_result("TCS", "Tata Consultancy Services"),
        make_result("TCS2", "TCS Holdings"),
        make_result("TCS3", "TCS Technologies"),
    ]

    async def fake_search(query, asset_type, limit):
        return ProviderSearchResult(
            results=results,
            total=3,
            total_is_exact=False,
        )

    monkeypatch.setattr(routes, "search_investments", fake_search)

    response = asyncio.run(
        routes.search(
            query="TCS",
            asset_type=None,
            limit=2,
            offset=0,
        )
    )

    assert response.count == 2
    assert response.has_more is True
    assert response.total_is_exact is False
