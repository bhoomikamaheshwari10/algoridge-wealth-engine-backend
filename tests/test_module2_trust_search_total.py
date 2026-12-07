
from app.modules.module2_market_analysis.providers import trust_provider
from app.modules.module2_market_analysis.schemas import AssetType


def test_reit_search_with_total(monkeypatch):
    provider = trust_provider.ReitProvider()

    monkeypatch.setattr(
        trust_provider,
        "_load_entries",
        lambda trust_type: [
            {
                "name": "Embassy Office Parks REIT",
                "symbol": "EMBASSY.NS",
                "type": "reit",
                "exchange": "NSE",
            },
            {
                "name": "Mindspace Business Parks REIT",
                "symbol": "MINDSPACE.NS",
                "type": "reit",
                "exchange": "NSE",
            },
        ],
    )

    results, total = provider.search_with_total("reit", limit=1)

    assert len(results) == 1
    assert total == 2
    assert results[0].asset_type == AssetType.REIT


def test_invit_search_with_total(monkeypatch):
    provider = trust_provider.InvitProvider()

    monkeypatch.setattr(
        trust_provider,
        "_load_entries",
        lambda trust_type: [
            {
                "name": "IndiGrid Infrastructure Trust",
                "symbol": "INDIGRID.NS",
                "type": "invit",
                "exchange": "NSE",
            },
            {
                "name": "PowerGrid Infrastructure Investment Trust",
                "symbol": "PGINVIT.NS",
                "type": "invit",
                "exchange": "NSE",
            },
        ],
    )

    results, total = provider.search_with_total("infrastructure", limit=1)

    assert len(results) == 1
    assert total == 2
    assert results[0].asset_type == AssetType.INVIT
