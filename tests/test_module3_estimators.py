import numpy as np
import pandas as pd
import pytest

from app.modules.module3_portfolio_optimization.estimators import (
    align_with_market, annualize, blend, build_tables, capm_expected, compute_betas,
    historical_returns, periodic_returns_frame, sample_covariance,
    shrinkage_covariance, to_correlation,
)


def prices_from_returns(returns: pd.DataFrame) -> pd.DataFrame:
    first = pd.DataFrame([[100.0] * returns.shape[1]], columns=returns.columns,
                         index=[returns.index[0] - pd.Timedelta(days=7)])
    return pd.concat([first, (1 + returns).cumprod() * 100])


def weekly_noise(n=200, cols=("A", "B", "C"), seed=1):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2022-01-07", periods=n, freq="W-FRI")
    return pd.DataFrame(rng.normal(0.002, 0.02, size=(n, len(cols))), index=index, columns=list(cols))


def test_historical_return_of_constant_growth():
    growth = 0.001
    index = pd.date_range("2022-01-07", periods=105, freq="W-FRI")
    prices = pd.DataFrame({"X": 100 * (1 + growth) ** np.arange(105)}, index=index)
    assert historical_returns(prices, 52)["X"] == pytest.approx((1 + growth) ** 52 - 1, abs=1e-9)


def test_annualize_matches_historical_return():
    returns = weekly_noise(cols=("A",))["A"]
    prices = prices_from_returns(returns.to_frame())
    assert annualize(returns, 52) == pytest.approx(historical_returns(prices, 52)["A"], abs=1e-9)


def test_betas_of_scaled_copies_of_the_market():
    market = weekly_noise(cols=("M",))["M"]
    assets = pd.DataFrame({"double": 2 * market, "half": 0.5 * market, "inverse": -market})
    betas = compute_betas(assets, market)
    assert betas["double"] == pytest.approx(2.0)
    assert betas["half"] == pytest.approx(0.5)
    assert betas["inverse"] == pytest.approx(-1.0)


def test_beta_of_unrelated_noise_is_near_zero():
    noise = weekly_noise(n=2000, cols=("M", "U"), seed=7)
    assert abs(compute_betas(noise[["U"]], noise["M"])["U"]) < 0.1


def test_constant_market_is_rejected():
    flat = pd.Series(0.0, index=pd.date_range("2022-01-07", periods=30, freq="W-FRI"))
    with pytest.raises(ValueError):
        compute_betas(pd.DataFrame({"A": flat}), flat)


def test_capm_numbers():
    betas = pd.Series({"high": 2.0, "none": 0.0, "half": 0.5})
    expected = capm_expected(betas, risk_free=0.07, market_return=0.10)
    assert expected["high"] == pytest.approx(0.13)
    assert expected["none"] == pytest.approx(0.07)
    assert expected["half"] == pytest.approx(0.085)


def test_blend_numbers_and_limits():
    historical = pd.Series({"gold": 0.20, "debt": 0.06})
    model = pd.Series({"gold": 0.07, "debt": 0.07})
    mixed = blend(historical, model, 0.5)
    assert mixed["gold"] == pytest.approx(0.135)
    assert blend(historical, model, 1.0)["gold"] == pytest.approx(0.20)
    assert blend(historical, model, 0.0)["gold"] == pytest.approx(0.07)
    with pytest.raises(ValueError):
        blend(historical, model, 1.5)


def test_align_with_market_keeps_common_dates_only():
    returns = weekly_noise(n=10)
    market = returns["A"].iloc[2:].copy()
    assets, mkt = align_with_market(returns[["B", "C"]], market)
    assert len(assets) == 8 and assets.index.equals(mkt.index)


def test_shrinkage_covariance_is_valid():
    prices = prices_from_returns(weekly_noise(n=260))
    cov, delta = shrinkage_covariance(prices, 52)
    assert 0.0 <= delta <= 1.0
    assert np.allclose(cov.values, cov.values.T)
    assert np.linalg.eigvalsh(cov.values).min() > -1e-12
    expected_variance = 52 * 0.02 ** 2   # weekly sd 2% annualised
    assert np.diag(cov.values) == pytest.approx([expected_variance] * 3, rel=0.35)


def test_correlation_has_unit_diagonal():
    prices = prices_from_returns(weekly_noise(n=260))
    cov, _ = shrinkage_covariance(prices, 52)
    corr = to_correlation(cov)
    assert np.allclose(np.diag(corr.values), 1.0)
    assert (corr.values <= 1 + 1e-9).all() and (corr.values >= -1 - 1e-9).all()


def test_sample_covariance_matches_numpy():
    returns = weekly_noise(n=260)
    prices = prices_from_returns(returns)
    sample = sample_covariance(prices, 52)
    assert sample.values == pytest.approx(52 * np.cov(returns.values.T, ddof=1), rel=1e-9)


def test_build_tables_end_to_end():
    rng = np.random.default_rng(3)
    index = pd.date_range("2022-01-07", periods=260, freq="W-FRI")
    market = pd.Series(rng.normal(0.002, 0.02, 260), index=index)
    noise = rng.normal(0, 0.003, size=(260, 3))
    returns = pd.DataFrame({
        "equity": 1.5 * market + noise[:, 0],
        "gold": 0.0 * market + rng.normal(0.003, 0.015, 260),
        "debt": 0.0013 + noise[:, 2] * 0.05,
    }, index=index)
    prices = prices_from_returns(returns)
    market_returns = pd.concat([pd.Series([0.0], index=[prices.index[0]]), market]).iloc[1:]
    tables = build_tables(prices, market_returns, 52, risk_free=0.07, historical_weight=0.5)

    assert tables.betas["equity"] == pytest.approx(1.5, abs=0.1)
    assert abs(tables.betas["gold"]) < 0.2
    expected_equity = 0.07 + tables.betas["equity"] * (tables.market_return - 0.07)
    assert tables.capm["equity"] == pytest.approx(expected_equity)
    mid = 0.5 * tables.historical + 0.5 * tables.capm
    assert tables.blended.values == pytest.approx(mid.values)
    assert tables.shrunk_cov.shape == (3, 3) and 0 <= tables.shrinkage_intensity <= 1
    assert tables.observations_used >= 255


def test_build_tables_rejects_too_little_overlap():
    index = pd.date_range("2022-01-07", periods=40, freq="W-FRI")
    returns = weekly_noise(n=40)
    prices = prices_from_returns(returns)
    short_market = pd.Series(0.01, index=index[:5]) + np.arange(5) * 0.001
    with pytest.raises(ValueError):
        build_tables(prices, short_market, 52, risk_free=0.07)


def test_shrinkage_keeps_each_assets_own_volatility():
    rng = np.random.default_rng(11)
    index = pd.date_range("2022-01-07", periods=260, freq="W-FRI")
    returns = pd.DataFrame({
        "equity": rng.normal(0.002, 0.02, 260),
        "gold": rng.normal(0.003, 0.021, 260),
        "liquid": rng.normal(0.0012, 0.0003, 260),
    }, index=index)
    prices = prices_from_returns(returns)
    shrunk, _ = shrinkage_covariance(prices, 52)
    sample = sample_covariance(prices, 52)
    ratio = np.sqrt(np.diag(shrunk.values)) / np.sqrt(np.diag(sample.values))
    assert ratio == pytest.approx([1.0, 1.0, 1.0], abs=0.1)   # a calm fund must stay calm