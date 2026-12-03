"""Checks that PyPortfolioOpt, cvxpy and SciPy work together on this machine."""
import numpy as np
import pandas as pd

import cvxpy
import scipy
import pypfopt
from pypfopt import EfficientCVaR, EfficientFrontier, expected_returns, risk_models

print("versions: pypfopt", pypfopt.__version__, "| cvxpy", cvxpy.__version__,
      "| scipy", scipy.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
print("solvers:", cvxpy.installed_solvers())

rng = np.random.default_rng(0)
days = pd.bdate_range("2023-01-02", periods=500)
returns = pd.DataFrame(
    rng.normal([0.0004, 0.0003, 0.0001, 0.0005], [0.012, 0.010, 0.002, 0.015], size=(500, 4)),
    index=days, columns=["EQ1", "EQ2", "DEBT", "GROWTH"],
)
prices = (1 + returns).cumprod() * 100

mu = expected_returns.mean_historical_return(prices)
cov = risk_models.CovarianceShrinkage(prices).ledoit_wolf()

ef = EfficientFrontier(mu, cov, weight_bounds=(0, 0.6))
ef.min_volatility()
print("min-volatility weights:", dict(ef.clean_weights()))
print("performance (return, volatility, Sharpe):", ef.portfolio_performance(risk_free_rate=0.07))

ec = EfficientCVaR(mu, returns, weight_bounds=(0, 0.6), beta=0.95)
ec.min_cvar()
print("min-CVaR weights:", dict(ec.clean_weights()))
print("performance (return, CVaR):", ec.portfolio_performance())
print("OK: all libraries work together")