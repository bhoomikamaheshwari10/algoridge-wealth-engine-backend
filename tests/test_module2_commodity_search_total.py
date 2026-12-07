
from app.modules.module2_market_analysis.providers import commodity_provider


def test_commodity_search_with_total(monkeypatch):
    provider = commodity_provider.CommodityProvider()

    entries = {
        "crude_oil_brent": commodity_provider.PinkSheetSeries(
            slug="crude_oil_brent",
            name="Crude Oil Brent",
            unit="($/bbl)",
            series=None,
        ),
        "crude_oil_wti": commodity_provider.PinkSheetSeries(
            slug="crude_oil_wti",
            name="Crude Oil WTI",
            unit="($/bbl)",
            series=None,
        ),
    }

    sheet = commodity_provider.PinkSheet(updated=None, items=entries)

    monkeypatch.setattr(
        commodity_provider,
        "_load",
        lambda: sheet,
    )

    results, total = provider.search_with_total("crude oil", limit=1)

    assert len(results) == 1
    assert total == 2


def test_gold_search_only_returns_gold(monkeypatch):
    provider = commodity_provider.GoldProvider()

    entries = {
        "gold": commodity_provider.PinkSheetSeries(
            slug="gold",
            name="Gold",
            unit="($/troy oz)",
            series=None,
        ),
        "silver": commodity_provider.PinkSheetSeries(
            slug="silver",
            name="Silver",
            unit="($/troy oz)",
            series=None,
        ),
    }

    sheet = commodity_provider.PinkSheet(updated=None, items=entries)

    monkeypatch.setattr(
        commodity_provider,
        "_load",
        lambda: sheet,
    )

    results, total = provider.search_with_total("gold", limit=10)

    assert len(results) == 1
    assert total == 1
    assert results[0].identifier == "gold"
