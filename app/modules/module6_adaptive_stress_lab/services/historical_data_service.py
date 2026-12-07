
"""Load historical market data for Module 6 stress scenarios."""

from dataclasses import dataclass, field

import pandas as pd

from app.modules.module2_market_analysis.exceptions import (
    DataUnavailableError,
    InsufficientDataError,
)
from app.modules.module2_market_analysis.schemas import (
    AssetType,
    SeriesKind,
)
from app.modules.module2_market_analysis.services.history_service import (
    load_series,
)
from app.modules.module6_adaptive_stress_lab.scenarios.definitions import (
    ScenarioDefinition,
    ScenarioKind,
)


SUPPORTED_SERIES_KINDS = {
    SeriesKind.MARKET_PRICE,
    SeriesKind.NAV,
    SeriesKind.COMMODITY_PRICE,
}


@dataclass
class HistoricalScenarioData:
    """Historical prices and returns aligned across available holdings."""

    scenario_id: str
    prices: pd.DataFrame
    returns: pd.DataFrame
    included_assets: list[dict] = field(default_factory=list)
    unavailable_assets: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def load_historical_scenario_data(
    baseline_weights: list[dict],
    scenario: ScenarioDefinition,
    frequency: str = "daily",
) -> HistoricalScenarioData:
    """Load and align historical data for a saved portfolio and scenario.

    Holdings without sufficient or supported historical data are reported
    separately. They are never silently replaced or assigned invented values.
    """

    if scenario.kind != ScenarioKind.HISTORICAL:
        raise ValueError("This loader only supports historical scenarios.")

    if scenario.start_date is None or scenario.end_date is None:
        raise ValueError("Historical scenarios must define a date range.")

    if not baseline_weights:
        raise ValueError("Portfolio holdings are required.")

    start = pd.Timestamp(scenario.start_date)
    end = pd.Timestamp(scenario.end_date)

    if start >= end:
        raise ValueError("Scenario start date must be before its end date.")

    loaded_series = {}
    included_assets = []
    unavailable_assets = []
    notes = []

    for holding in baseline_weights:
        asset_id = str(holding.get("id", "")).strip()
        name = str(holding.get("name", asset_id)).strip()

        if ":" not in asset_id:
            unavailable_assets.append({
                "id": asset_id,
                "name": name,
                "reason": "Invalid asset identifier format.",
            })
            continue

        asset_type_value, identifier = asset_id.split(":", 1)

        try:
            asset_type = AssetType(asset_type_value.lower())
        except ValueError:
            unavailable_assets.append({
                "id": asset_id,
                "name": name,
                "reason": "Unsupported asset type.",
            })
            continue

        if not identifier.strip():
            unavailable_assets.append({
                "id": asset_id,
                "name": name,
                "reason": "Investment identifier is missing.",
            })
            continue

        try:
            loaded = load_series(
                asset_type=asset_type,
                identifier=identifier.strip(),
                period="max",
                frequency=frequency,
            )
        except (DataUnavailableError, InsufficientDataError) as exc:
            unavailable_assets.append({
                "id": asset_id,
                "name": name,
                "reason": str(exc),
            })
            continue

        if loaded.metadata.series_kind not in SUPPORTED_SERIES_KINDS:
            unavailable_assets.append({
                "id": asset_id,
                "name": name,
                "reason": (
                    "Unsupported historical series kind: "
                    f"{loaded.metadata.series_kind.value}."
                ),
            })
            continue

        historical = loaded.series.loc[
            (loaded.series.index >= start)
            & (loaded.series.index <= end)
        ].copy()

        if len(historical) < 3:
            unavailable_assets.append({
                "id": asset_id,
                "name": name,
                "reason": (
                    "Fewer than 3 historical observations are available "
                    "inside the scenario period."
                ),
            })
            continue

        loaded_series[asset_id] = historical
        included_assets.append({
            "id": asset_id,
            "name": name,
            "asset_class": holding.get("asset_class", "unknown"),
            "weight_pct": float(holding["weight_pct"]),
            "series_kind": loaded.metadata.series_kind.value,
            "source": loaded.metadata.source,
        })

        notes.extend(loaded.notes)

    if not loaded_series:
        raise InsufficientDataError(
            "No portfolio holdings have sufficient supported data "
            "for this historical scenario."
        )

    # Use only dates available for every included holding.
    prices = pd.concat(
        loaded_series,
        axis=1,
        join="inner",
    ).dropna()

    if len(prices) < 3:
        raise InsufficientDataError(
            "Fewer than 3 common historical observations are available "
            "across the included holdings."
        )

    # Calculate returns without filling missing observations.
    returns = prices.pct_change(fill_method=None).dropna()

    if returns.empty:
        raise InsufficientDataError(
            "Unable to calculate historical returns for this scenario."
        )

    return HistoricalScenarioData(
        scenario_id=scenario.scenario_id,
        prices=prices,
        returns=returns,
        included_assets=included_assets,
        unavailable_assets=unavailable_assets,
        notes=list(dict.fromkeys(notes)),
    )
