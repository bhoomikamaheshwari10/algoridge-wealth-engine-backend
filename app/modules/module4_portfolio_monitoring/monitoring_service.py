
"""Calculate and store historical performance and risk metrics for a saved portfolio."""

import pandas as pd

from app.database.models import PortfolioSnapshot
from app.modules.module2_market_analysis.calculations.returns import (
    get_periods_per_year,
    periodic_returns,
    total_return,
)
from app.modules.module2_market_analysis.calculations.risk_metrics import (
    annualized_volatility,
)
from app.modules.module2_market_analysis.exceptions import (
    InsufficientDataError,
    InvalidRequestError,
)
from app.modules.module2_market_analysis.schemas import AssetType, SeriesKind
from app.modules.module2_market_analysis.services.history_service import load_series


PRICE_SERIES_KINDS = {
    SeriesKind.MARKET_PRICE,
    SeriesKind.NAV,
    SeriesKind.COMMODITY_PRICE,
}


def monitor_saved_portfolio(db, portfolio):
    """Calculate current portfolio metrics and persist a monitoring snapshot."""

    baseline = portfolio.baseline_weights or []

    if not baseline:
        raise InvalidRequestError("The saved portfolio has no holdings.")

    identifiers = [holding["id"] for holding in baseline]

    if len(identifiers) != len(set(identifiers)):
        raise InvalidRequestError("The saved portfolio contains duplicate holdings.")

    weights = [float(holding["weight_pct"]) / 100 for holding in baseline]

    if abs(sum(weights) - 1.0) > 0.0005:
        raise InvalidRequestError("Saved portfolio weights must total 100%.")

    # Fetch historical data for every holding.
    price_series = {}
    holding_details = {}
    warnings = []

    for holding in baseline:
        asset_id = holding["id"]

        if ":" not in asset_id:
            raise InvalidRequestError(
                f"Invalid holding identifier '{asset_id}'. "
                "Expected format: asset_type:identifier."
            )

        asset_type_text, identifier = asset_id.split(":", 1)

        try:
            asset_type = AssetType(asset_type_text)
        except ValueError:
            raise InvalidRequestError(
                f"Unsupported asset type '{asset_type_text}' in '{asset_id}'."
            )

        loaded = load_series(
            asset_type=asset_type,
            identifier=identifier,
            period=portfolio.period,
            frequency=portfolio.frequency,
        )

        if loaded.metadata.series_kind not in PRICE_SERIES_KINDS:
            raise InvalidRequestError(
                f"'{holding['name']}' provides {loaded.metadata.series_kind.value} "
                "data, which cannot be used in price-return portfolio calculations."
            )

        series = loaded.series.astype(float).dropna()

        if len(series) < 2:
            raise InsufficientDataError(
             f"Insufficient historical prices for '{holding['name']}'."
              )

        if not (series > 0).all():
           raise InvalidRequestError(
        f"Invalid zero or negative historical prices for '{holding['name']}': "
        "all prices must be positive."
    )

        price_series[asset_id] = series
        holding_details[asset_id] = {
            "name": holding["name"],
            "asset_class": holding["asset_class"],
            "baseline_weight_pct": float(holding["weight_pct"]),
        }

        warnings.extend(loaded.notes)

    # Use dates available for all holdings to calculate portfolio returns.
    prices = pd.concat(
        price_series,
        axis=1,
        join="inner",
    ).dropna()

    if len(prices) < 3:
        raise InsufficientDataError(
            "There are not enough common historical observations across all "
            "holdings to calculate portfolio volatility. Try a longer period."
        )

    # Normalize every holding to its value at the beginning of the common period.
    normalized_prices = prices.divide(prices.iloc[0])

    weight_series = pd.Series(
        {
            asset_id: weight
            for asset_id, weight in zip(identifiers, weights)
        }
    )

    portfolio_index = normalized_prices.dot(weight_series)

    portfolio_return = total_return(portfolio_index) * 100

    # Calculate volatility using the selected data frequency.
    returns = periodic_returns(portfolio_index)
    periods_per_year = get_periods_per_year(portfolio.frequency)

    try:
        volatility_pct = (
            annualized_volatility(returns, periods_per_year) * 100
        )
    except InsufficientDataError:
        volatility_pct = None
        warnings.append("Not enough return observations to calculate volatility.")

    # Calculate the current value and weight of each holding.
    relative_values = normalized_prices.iloc[-1] * weight_series
    total_relative_value = float(relative_values.sum())

    if total_relative_value <= 0:
        raise InvalidRequestError("Unable to calculate current portfolio weights.")

    current_weights = []
    holdings_performance = []

    for asset_id in identifiers:
        holding = holding_details[asset_id]
        current_relative_value = float(relative_values[asset_id])

        current_weight_pct = (
            current_relative_value / total_relative_value
        ) * 100

        holding_return_pct = (
            float(normalized_prices[asset_id].iloc[-1]) - 1
        ) * 100

        current_weights.append({
            "id": asset_id,
            "name": holding["name"],
            "asset_class": holding["asset_class"],
            "baseline_weight_pct": round(
                holding["baseline_weight_pct"], 4
            ),
            "current_weight_pct": round(current_weight_pct, 4),
        })

        holdings_performance.append({
            "id": asset_id,
            "name": holding["name"],
            "return_pct": round(holding_return_pct, 4),
        })

    largest_holding_pct = max(
        item["current_weight_pct"] for item in current_weights
    )

    concentration_hhi = sum(
        (item["current_weight_pct"] / 100) ** 2
        for item in current_weights
    )

    # Convert the portfolio return into a currency value when an initial
    # investment amount was provided.
    current_value = None

    if portfolio.initial_investment_amount is not None:
        current_value = round(
            portfolio.initial_investment_amount
            * (1 + portfolio_return / 100),
            2,
        )

    data_as_of = prices.index[-1].to_pydatetime()

    snapshot = PortfolioSnapshot(
        portfolio_id=portfolio.id,
        user_id=portfolio.user_id,
        current_value=current_value,
        total_return_pct=round(portfolio_return, 4),
        annualized_volatility_pct=(
            round(volatility_pct, 4)
            if volatility_pct is not None
            else None
        ),
        concentration_hhi=round(concentration_hhi, 6),
        largest_holding_pct=round(largest_holding_pct, 4),
        current_weights=current_weights,
        holdings_performance=holdings_performance,
        data_as_of=data_as_of,
    )

    db.add(snapshot)
    db.commit()
    db.refresh(snapshot)

    return {
        "portfolio_id": portfolio.id,
        "portfolio_name": portfolio.name,
        "current_value": current_value,
        "total_return_pct": round(portfolio_return, 4),
        "annualized_volatility_pct": (
            round(volatility_pct, 4)
            if volatility_pct is not None
            else None
        ),
        "concentration_hhi": round(concentration_hhi, 6),
        "largest_holding_pct": round(largest_holding_pct, 4),
        "current_weights": current_weights,
        "holdings_performance": holdings_performance,
        "data_as_of": data_as_of,
        "warnings": list(dict.fromkeys(warnings)),
    }
