from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import app
from app.modules.module2_market_analysis.error_handlers import register_error_handlers

client = TestClient(app)
BASE = "/api/v1/market-analysis"


def test_bad_identifier_uses_standard_error_format():
    r = client.get(f"{BASE}/history", params={
        "asset_type": "stock", "identifier": "bad id!", "period": "1y", "frequency": "daily"})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail["error_code"] == "invalid_request"
    assert detail["fields"][0]["field"] == "identifier"
    assert "identifier" in detail["message"]


def test_missing_asset_type():
    r = client.get(f"{BASE}/history", params={"identifier": "TCS.NS"})
    detail = r.json()["detail"]
    assert r.status_code == 422
    assert detail["fields"][0]["field"] == "asset_type"
    assert "required" in detail["fields"][0]["message"]


def test_unknown_asset_type():
    r = client.get(f"{BASE}/history", params={"asset_type": "banana", "identifier": "TCS.NS"})
    detail = r.json()["detail"]
    assert r.status_code == 422
    assert detail["fields"][0]["field"] == "asset_type"
    assert "must be one of" in detail["fields"][0]["message"]


def test_compare_needs_two_investments():
    r = client.post(f"{BASE}/compare", json={
        "investments": [{"asset_type": "stock", "symbol": "TCS.NS"}]})
    detail = r.json()["detail"]
    assert r.status_code == 422
    assert detail["fields"][0]["field"] == "investments"
    assert "at least 2" in detail["fields"][0]["message"]


def test_other_modules_keep_default_format():
    mini = FastAPI()
    register_error_handlers(mini)

    @mini.get("/other")
    def other(n: int):
        return {"n": n}

    r = TestClient(mini).get("/other", params={"n": "abc"})
    assert r.status_code == 422
    assert isinstance(r.json()["detail"], list)  # FastAPI's standard list, not our format