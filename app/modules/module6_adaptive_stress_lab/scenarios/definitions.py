
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from math import isfinite


class ScenarioKind(str, Enum):
    HISTORICAL = "historical"
    HYPOTHETICAL = "hypothetical"


@dataclass(frozen=True)
class ScenarioDefinition:
    scenario_id: str
    name: str
    kind: ScenarioKind
    description: str

    start_date: date | None = None
    end_date: date | None = None

    # Decimal shocks: -0.20 means a hypothetical 20% decline.
    # Keys are normalized asset-class names.
    asset_class_shocks: dict[str, float] = field(default_factory=dict)

    assumptions: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.scenario_id.strip():
            raise ValueError("Scenario ID cannot be empty.")

        if not self.name.strip():
            raise ValueError("Scenario name cannot be empty.")

        if not self.description.strip():
            raise ValueError("Scenario description cannot be empty.")

        if self.kind == ScenarioKind.HISTORICAL:
            if self.start_date is None or self.end_date is None:
                raise ValueError(
                    "Historical scenarios require start and end dates."
                )

            if self.start_date >= self.end_date:
                raise ValueError(
                    "Historical scenario start date must precede end date."
                )

            if self.asset_class_shocks:
                raise ValueError(
                    "Historical scenarios use observed data, not fixed shocks."
                )

        elif self.kind == ScenarioKind.HYPOTHETICAL:
            if self.start_date is not None or self.end_date is not None:
                raise ValueError(
                    "Hypothetical scenarios cannot define historical dates."
                )

            if not self.asset_class_shocks:
                raise ValueError(
                    "Hypothetical scenarios require asset-class shocks."
                )

            for asset_class, shock in self.asset_class_shocks.items():
                if not asset_class.strip():
                    raise ValueError("Asset class cannot be empty.")

                if not isfinite(shock) or not -1.0 <= shock <= 1.0:
                    raise ValueError(
                        "Asset-class shocks must be between -1.0 and 1.0."
                    )


HISTORICAL_SCENARIOS = {
    "global_financial_crisis": ScenarioDefinition(
        scenario_id="global_financial_crisis",
        name="Global Financial Crisis",
        kind=ScenarioKind.HISTORICAL,
        description=(
            "Historical market stress window associated with the "
            "2008 global financial crisis."
        ),
        start_date=date(2008, 1, 1),
        end_date=date(2009, 3, 31),
        assumptions=(
            "Uses available historical asset-price data.",
            "Results depend on each asset's available data history.",
        ),
    ),

    "covid_market_shock": ScenarioDefinition(
        scenario_id="covid_market_shock",
        name="COVID-19 Market Shock",
        kind=ScenarioKind.HISTORICAL,
        description=(
            "Historical market stress window surrounding the "
            "early 2020 COVID-19 market disruption."
        ),
        start_date=date(2020, 2, 1),
        end_date=date(2020, 4, 30),
        assumptions=(
            "Uses observed historical price movements.",
            "Different markets may have different trading calendars.",
        ),
    ),

    "inflation_rate_shock_2022": ScenarioDefinition(
        scenario_id="inflation_rate_shock_2022",
        name="2022 Inflation and Rate-Hike Period",
        kind=ScenarioKind.HISTORICAL,
        description=(
            "Historical window covering the 2022 inflation and "
            "interest-rate tightening environment."
        ),
        start_date=date(2022, 1, 1),
        end_date=date(2022, 12, 31),
        assumptions=(
            "Uses observed historical price movements.",
            "This is a broad stress window, not a single-day market shock.",
        ),
    ),
}


HYPOTHETICAL_SCENARIOS = {
    "equity_decline_20": ScenarioDefinition(
        scenario_id="equity_decline_20",
        name="20% Equity Market Decline",
        kind=ScenarioKind.HYPOTHETICAL,
        description=(
            "Simulates an assumed 20% decline in equity holdings "
            "while other specified asset classes remain unchanged."
        ),
        asset_class_shocks={
            "equity": -0.20,
            "debt": 0.0,
            "gold": 0.0,
        },
        assumptions=(
            "Equity holdings receive a hypothetical -20% shock.",
            "Debt and gold receive zero shock in this scenario.",
            "These assumptions are illustrative, not forecasts.",
        ),
    ),
}


def get_scenario(scenario_id: str) -> ScenarioDefinition:
    """Retrieve a predefined scenario by its unique ID."""

    scenario = (
        HISTORICAL_SCENARIOS.get(scenario_id)
        or HYPOTHETICAL_SCENARIOS.get(scenario_id)
    )

    if scenario is None:
        raise KeyError(f"Unknown stress scenario: {scenario_id}")

    return scenario


def list_scenarios() -> list[ScenarioDefinition]:
    """Return all registered predefined scenarios."""

    return [
        *HISTORICAL_SCENARIOS.values(),
        *HYPOTHETICAL_SCENARIOS.values(),
    ]
