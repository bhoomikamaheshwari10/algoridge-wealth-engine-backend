
from datetime import date

import pytest

from app.modules.module6_adaptive_stress_lab.scenarios.definitions import (
    ScenarioDefinition,
    ScenarioKind,
    get_scenario,
    list_scenarios,
)


def test_historical_scenarios_are_registered():
    scenarios = list_scenarios()

    historical = [
        item for item in scenarios
        if item.kind == ScenarioKind.HISTORICAL
    ]

    assert len(historical) == 3


def test_hypothetical_scenario_has_equity_shock():
    scenario = get_scenario("equity_decline_20")

    assert scenario.kind == ScenarioKind.HYPOTHETICAL
    assert scenario.asset_class_shocks["equity"] == -0.20


def test_historical_scenario_requires_dates():
    with pytest.raises(ValueError):
        ScenarioDefinition(
            scenario_id="invalid",
            name="Invalid scenario",
            kind=ScenarioKind.HISTORICAL,
            description="Missing dates",
        )


def test_historical_scenario_rejects_invalid_date_range():
    with pytest.raises(ValueError):
        ScenarioDefinition(
            scenario_id="invalid",
            name="Invalid scenario",
            kind=ScenarioKind.HISTORICAL,
            description="Invalid dates",
            start_date=date(2022, 12, 31),
            end_date=date(2022, 1, 1),
        )


def test_hypothetical_scenario_rejects_invalid_shock():
    with pytest.raises(ValueError):
        ScenarioDefinition(
            scenario_id="invalid",
            name="Invalid shock",
            kind=ScenarioKind.HYPOTHETICAL,
            description="Shock outside allowed range",
            asset_class_shocks={"equity": -1.5},
        )


def test_unknown_scenario_raises_error():
    with pytest.raises(KeyError):
        get_scenario("unknown_scenario")


def test_all_predefined_scenarios_have_unique_ids():
    scenarios = list_scenarios()
    ids = [scenario.scenario_id for scenario in scenarios]

    assert len(ids) == len(set(ids))
