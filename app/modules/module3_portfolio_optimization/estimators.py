"""Expected-return and risk estimators (pure functions, no data loading).

Everything here takes DataFrames/Series and returns DataFrames/Series, so it can be
tested with small made-up numbers. Expected returns are ESTIMATES from history,
never forecasts.
"""
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from pypfopt import expected_returns, risk_models

DEFAULT_HISTORICAL_WEIGHT = 0.5  # share of the 'historical' estimate in the blend


def historical_returns(prices: pd.DataFrame, periods_per_year: int) -> pd.Series:
    """Compound annual growth rate implied by each price history (a decimal: 0.10 = 10%)."""
    return expected_returns.mean_historical_return(
        prices, compounding=True, frequency=periods_per_year
    )


def periodic_returns_frame(prices: pd.DataFrame) -> pd.DataFrame:
    """Period-by-period simple returns, one column per asset."""
    return prices.pct_change().dropna(how="any")


def annualize(period_returns: pd.Series, periods_per_year: int) -> float:
    """Compound a series of periodic returns into an annual figure."""
    clean = period_returns.dropna()
    return float((1 + clean).prod() ** (periods_per_year / len(clean)) - 1)


def align_with_market(
    asset_returns: pd.DataFrame, market_returns: pd.Series
) -> Tuple[pd.DataFrame, pd.Series]:
    """Keep only the dates where both the assets and the market have a return."""
    joined = asset_returns.join(market_returns.rename("__market__"), how="inner").dropna()
    return joined.drop(columns="__market__"), joined["__market__"]


def compute_betas(asset_returns: pd.DataFrame, market_returns: pd.Series) -> pd.Series:
    """beta = covariance(asset, market) / variance(market), on already-aligned returns."""
    variance = market_returns.var(ddof=1)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("The market series does not vary, so betas cannot be calculated.")
    return asset_returns.apply(lambda column: column.cov(market_returns) / variance)


def capm_expected(betas: pd.Series, risk_free: float, market_return: float) -> pd.Series:
    """CAPM: expected return = risk-free + beta x (market return - risk-free)."""
    return risk_free + betas * (market_return - risk_free)


def blend(historical: pd.Series, model: pd.Series, weight_historical: float) -> pd.Series:
    """Weighted mix of the historical estimate and the model estimate."""
    if not 0.0 <= weight_historical <= 1.0:
        raise ValueError("weight_historical must be between 0 and 1.")
    return weight_historical * historical + (1 - weight_historical) * model.reindex(historical.index)


def shrinkage_covariance(prices: pd.DataFrame, periods_per_year: int) -> Tuple[pd.DataFrame, float]:
    """Ledoit-Wolf shrunk annual covariance, and the shrinkage intensity (0 to 1).

    Target = constant correlation: only the CORRELATIONS are pulled toward their average,
    and every asset keeps its own volatility. (The default 'constant variance' target would
    drag a very calm asset such as a liquid fund toward the average volatility and make it
    look ten times riskier than it is.)
    """
    estimator = risk_models.CovarianceShrinkage(prices, frequency=periods_per_year)
    covariance = estimator.ledoit_wolf(shrinkage_target="constant_correlation")
    return covariance, float(estimator.delta)


def sample_covariance(prices: pd.DataFrame, periods_per_year: int) -> pd.DataFrame:
    """Plain sample annual covariance (shown for comparison)."""
    return risk_models.sample_cov(prices, frequency=periods_per_year)


def to_correlation(covariance: pd.DataFrame) -> pd.DataFrame:
    volatility = np.sqrt(np.diag(covariance.values))
    matrix = covariance.values / np.outer(volatility, volatility)
    return pd.DataFrame(matrix, index=covariance.index, columns=covariance.columns)


@dataclass
class EstimateTables:
    """Everything the optimizer will need, computed from prices."""
    historical: pd.Series
    betas: pd.Series
    capm: pd.Series
    blended: pd.Series
    market_return: float
    shrunk_cov: pd.DataFrame
    sample_cov: pd.DataFrame
    shrinkage_intensity: float
    observations_used: int


def build_tables(
    prices: pd.DataFrame,
    market_returns: pd.Series,
    periods_per_year: int,
    risk_free: float,
    historical_weight: float = DEFAULT_HISTORICAL_WEIGHT,
    min_observations: int = 30,
) -> EstimateTables:
    """Historical, CAPM and blended expected returns plus the shrunk covariance.

    prices: common-window prices/NAVs, one column per asset.
    market_returns: periodic returns of the market proxy (any dates; matched by date).
    risk_free: annual risk-free rate as a decimal (0.071 = 7.1%).
    """
    asset_returns = periodic_returns_frame(prices)
    assets_aligned, market_aligned = align_with_market(asset_returns, market_returns)
    if len(assets_aligned) < min_observations:
        raise ValueError(
            f"Only {len(assets_aligned)} dates have both the assets and the market; "
            f"at least {min_observations} are needed."
        )
    market_return = annualize(market_aligned, periods_per_year)
    betas = compute_betas(assets_aligned[prices.columns], market_aligned)
    historical = historical_returns(prices, periods_per_year)
    capm = capm_expected(betas, risk_free, market_return)
    blended = blend(historical, capm, historical_weight)
    shrunk, delta = shrinkage_covariance(prices, periods_per_year)
    return EstimateTables(
        historical=historical, betas=betas, capm=capm, blended=blended,
        market_return=market_return, shrunk_cov=shrunk,
        sample_cov=sample_covariance(prices, periods_per_year),
        shrinkage_intensity=delta, observations_used=len(assets_aligned),
    )