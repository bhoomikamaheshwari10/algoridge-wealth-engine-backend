
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from app.modules.module2_market_analysis.exceptions import (
    DataUnavailableError,
    InsufficientDataError,
)
from app.modules.module2_market_analysis.schemas import SeriesKind
from app.modules.module6_adaptive_stress_lab.scenarios.definitions import (
    ScenarioDefinition,
    ScenarioKind,
)
from app.modules.module6_adaptive_stress_lab.services import (
    historical_data_service,
)


def make_scenario(kind=ScenarioKind.HISTORICAL):
    is_historical = kind == ScenarioKind.HISTORICAL

    return ScenarioDefinition(
        scenario_id="test_crisis",
        name="Test Crisis",
        kind=kind,
        description="Test historical scenario",
        start_date=date(2020, 1, 1) if is_historical else None,
        end_date=date(2020, 1, 10) if is_historical else None,
        asset_class_shocks={} if is_historical else {"equity": -0.20},
    )

def make_loaded_series(values, dates):
    series = pd.Series(
        values,
        index=pd.to_datetime(dates),
        dtype=float,
    )

    return SimpleNamespace(
        series=series,
        metadata=SimpleNamespace(
            series_kind=SeriesKind.MARKET_PRICE,
            source="test_provider",
        ),
        notes=[],
    )


def test_load_historical_data_aligns_holdings(monkeypatch):
    data = {
        "TCS.NS": make_loaded_series(
            [100, 110, 105, 120],
            ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"],
        ),
        "INFY.NS": make_loaded_series(
            [200, 210, 220, 230],
            ["2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"],
        ),
    }

    def fake_load_series(asset_type, identifier, period, frequency):
        return data[identifier]

    monkeypatch.setattr(
        historical_data_service,
        "load_series",
        fake_load_series,
    )

    holdings = [
        {
            "id": "stock:TCS.NS",
            "name": "TCS",
            "asset_class": "equity",
            "weight_pct": 50.0,
        },
        {
            "id": "stock:INFY.NS",
            "name": "Infosys",
            "asset_class": "equity",
            "weight_pct": 50.0,
        },
    ]

    result = historical_data_service.load_historical_scenario_data(
        holdings,
        make_scenario(),
    )

    assert result.scenario_id == "test_crisis"
    assert len(result.included_assets) == 2
    assert result.unavailable_assets == []

    # Only dates shared by both holdings should remain.
    assert len(result.prices) == 3
    assert result.prices.index[0] == pd.Timestamp("2020-01-02")
    assert result.prices.index[-1] == pd.Timestamp("2020-01-04")

    assert len(result.returns) == 2
    assert "stock:TCS.NS" in result.returns.columns
    assert "stock:INFY.NS" in result.returns.columns


def test_insufficient_holding_history_is_reported(monkeypatch):
    def fake_load_series(asset_type, identifier, period, frequency):
        if identifier == "TCS.NS":
            return make_loaded_series(
                [100, 110],
                ["2020-01-01", "2020-01-02"],
            )

        return make_loaded_series(
            [200, 210, 220, 230],
            ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"],
        )

    monkeypatch.setattr(
        historical_data_service,
        "load_series",
        fake_load_series,
    )

    holdings = [
        {
            "id": "stock:TCS.NS",
            "name": "TCS",
            "asset_class": "equity",
            "weight_pct": 50.0,
        },
        {
            "id": "stock:INFY.NS",
            "name": "Infosys",
            "asset_class": "equity",
            "weight_pct": 50.0,
        },
    ]

    result = historical_data_service.load_historical_scenario_data(
        holdings,
        make_scenario(),
    )

    assert len(result.included_assets) == 1
    assert result.included_assets[0]["id"] == "stock:INFY.NS"

    assert len(result.unavailable_assets) == 1
    assert result.unavailable_assets[0]["id"] == "stock:TCS.NS"


def test_unavailable_provider_data_is_reported(monkeypatch):
    def fake_load_series(asset_type, identifier, period, frequency):
        raise DataUnavailableError("Provider has no history.")

    monkeypatch.setattr(
        historical_data_service,
        "load_series",
        fake_load_series,
    )

    holdings = [
        {
            "id": "stock:TCS.NS",
            "name": "TCS",
            "asset_class": "equity",
            "weight_pct": 100.0,
        },
    ]

    with pytest.raises(InsufficientDataError):
        historical_data_service.load_historical_scenario_data(
            holdings,
            make_scenario(),
        )


def test_hypothetical_scenario_is_rejected():
    scenario = make_scenario(ScenarioKind.HYPOTHETICAL)

    with pytest.raises(ValueError, match="only supports historical"):
        historical_data_service.load_historical_scenario_data(
            [{"id": "stock:TCS.NS", "weight_pct": 100.0}],
            scenario,
        )


def test_no_common_dates_raises_insufficient_data(monkeypatch):
    data = {
        "TCS.NS": make_loaded_series(
            [100, 110, 120],
            ["2020-01-01", "2020-01-02", "2020-01-03"],
        ),
        "INFY.NS": make_loaded_series(
            [200, 210, 220],
            ["2020-01-07", "2020-01-08", "2020-01-09"],
        ),
    }

    def fake_load_series(asset_type, identifier, period, frequency):
        return data[identifier]

    monkeypatch.setattr(
        historical_data_service,
        "load_series",
        fake_load_series,
    )

    holdings = [
        {"id": "stock:TCS.NS", "name": "TCS", "weight_pct": 50.0},
        {"id": "stock:INFY.NS", "name": "Infosys", "weight_pct": 50.0},
    ]

    with pytest.raises(InsufficientDataError, match="common historical"):
        historical_data_service.load_historical_scenario_data(
            holdings,
            make_scenario(),
        )
