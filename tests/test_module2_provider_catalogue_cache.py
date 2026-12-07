
import pytest

from app.modules.module2_market_analysis.providers import mutual_fund_provider as mf


@pytest.fixture(autouse=True)
def reset_mf_cache():
    mf._scheme_master_cache = None
    mf._scheme_master_cached_at = 0.0
    yield
    mf._scheme_master_cache = None
    mf._scheme_master_cached_at = 0.0


def test_mutual_fund_catalogue_is_cached(monkeypatch):
    calls = []

    catalogue = [
        {"schemeCode": 1001, "schemeName": "Alpha Growth Fund"},
        {"schemeCode": 1002, "schemeName": "Beta Growth Fund"},
    ]

    def fake_get_json(url, params=None):
        calls.append(url)
        return catalogue

    monkeypatch.setattr(mf, "_get_json", fake_get_json)

    first = mf._load_scheme_master()
    second = mf._load_scheme_master()

    assert first == catalogue
    assert second == catalogue
    assert len(calls) == 1


def test_mutual_fund_catalogue_refreshes_after_ttl(monkeypatch):
    now = [1000.0]
    calls = []

    catalogues = [
        [{"schemeCode": 1001, "schemeName": "Old Fund"}],
        [{"schemeCode": 1002, "schemeName": "New Fund"}],
    ]

    def fake_time():
        return now[0]

    def fake_get_json(url, params=None):
        calls.append(url)
        return catalogues[len(calls) - 1]

    monkeypatch.setattr(mf.time, "time", fake_time)
    monkeypatch.setattr(mf, "_get_json", fake_get_json)

    first = mf._load_scheme_master()

    now[0] += mf.MASTER_LIST_TTL_SECONDS + 1

    second = mf._load_scheme_master()

    assert first[0]["schemeName"] == "Old Fund"
    assert second[0]["schemeName"] == "New Fund"
    assert len(calls) == 2


def test_mutual_fund_uses_stale_catalogue_when_refresh_fails(monkeypatch):
    now = [1000.0]
    calls = []

    catalogue = [
        {"schemeCode": 1001, "schemeName": "Cached Fund"},
    ]

    def fake_time():
        return now[0]

    def fake_get_json(url, params=None):
        calls.append(url)
        if len(calls) == 1:
            return catalogue
        raise mf.ProviderError("Provider unavailable")

    monkeypatch.setattr(mf.time, "time", fake_time)
    monkeypatch.setattr(mf, "_get_json", fake_get_json)

    first = mf._load_scheme_master()

    now[0] += mf.MASTER_LIST_TTL_SECONDS + 1

    second = mf._load_scheme_master()

    assert first == catalogue
    assert second == catalogue
    assert len(calls) == 2


from app.modules.module2_market_analysis.providers import trust_provider as trust


@pytest.fixture(autouse=True)
def reset_trust_cache():
    trust._catalogue_cache = None
    trust._catalogue_cached_at = 0.0
    yield
    trust._catalogue_cache = None
    trust._catalogue_cached_at = 0.0


def test_trust_catalogue_is_cached(monkeypatch):
    calls = []

    catalogue = {
        "entries": [
            {
                "type": "reit",
                "name": "Alpha REIT",
                "symbol": "ALPHA.NS",
            },
            {
                "type": "invit",
                "name": "Beta InvIT",
                "symbol": "BETA.NS",
            },
        ]
    }

    class FakePath:
        def read_text(self, encoding):
            calls.append(1)
            import json
            return json.dumps(catalogue)

    monkeypatch.setattr(trust, "CATALOGUE_PATH", FakePath())

    first = trust._load_catalogue()
    second = trust._load_catalogue()

    assert first == catalogue["entries"]
    assert second == catalogue["entries"]
    assert len(calls) == 1


def test_trust_catalogue_refreshes_after_ttl(monkeypatch):
    now = [1000.0]
    calls = []

    catalogues = [
        {"entries": [{"type": "reit", "name": "Old REIT", "symbol": "OLD.NS"}]},
        {"entries": [{"type": "reit", "name": "New REIT", "symbol": "NEW.NS"}]},
    ]

    class FakePath:
        def read_text(self, encoding):
            import json
            result = catalogues[len(calls)]
            calls.append(1)
            return json.dumps(result)

    monkeypatch.setattr(trust.time, "time", lambda: now[0])
    monkeypatch.setattr(trust, "CATALOGUE_PATH", FakePath())

    first = trust._load_catalogue()

    now[0] += trust.CATALOGUE_CACHE_TTL_SECONDS + 1

    second = trust._load_catalogue()

    assert first[0]["name"] == "Old REIT"
    assert second[0]["name"] == "New REIT"
    assert len(calls) == 2


def test_trust_catalogue_uses_stale_cache_when_file_unavailable(monkeypatch):
    class FakePath:
        def read_text(self, encoding):
            raise OSError("File unavailable")

    trust._catalogue_cache = [
        {"type": "reit", "name": "Cached REIT", "symbol": "CACHED.NS"}
    ]
    trust._catalogue_cached_at = 1.0

    monkeypatch.setattr(trust, "CATALOGUE_PATH", FakePath())
    monkeypatch.setattr(
        trust.time,
        "time",
        lambda: 1.0 + trust.CATALOGUE_CACHE_TTL_SECONDS + 1,
    )

    result = trust._load_catalogue()

    assert result == trust._catalogue_cache
    assert result[0]["name"] == "Cached REIT"
