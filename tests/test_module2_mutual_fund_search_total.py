
from app.modules.module2_market_analysis.providers import mutual_fund_provider


def test_search_with_total_counts_all_matches(monkeypatch):
    provider = mutual_fund_provider.MutualFundProvider()

    monkeypatch.setattr(
        mutual_fund_provider,
        "_load_scheme_master",
        lambda: [
            {"schemeCode": 101, "schemeName": "Alpha Growth Fund"},
            {"schemeCode": 102, "schemeName": "Alpha Balanced Fund"},
            {"schemeCode": 103, "schemeName": "Beta Growth Fund"},
        ],
    )

    results, total = provider.search_with_total("alpha", limit=1)

    assert len(results) == 1
    assert total == 2
    assert results[0].identifier == "101"


def test_search_remains_backward_compatible(monkeypatch):
    provider = mutual_fund_provider.MutualFundProvider()

    monkeypatch.setattr(
        mutual_fund_provider,
        "_load_scheme_master",
        lambda: [
            {"schemeCode": 101, "schemeName": "Alpha Growth Fund"},
            {"schemeCode": 102, "schemeName": "Alpha Balanced Fund"},
        ],
    )

    results = provider.search("alpha", limit=1)

    assert isinstance(results, list)
    assert len(results) == 1
