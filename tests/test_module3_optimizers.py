import numpy as np
import pandas as pd
import pytest

from app.modules.module3_portfolio_optimization.optimizers import (
    ConstraintSpec, OptimizationError, binding_constraints, historical_cvar, portfolio_stats,
    scenario_returns, solve_cvar_target_return, solve_max_return, solve_min_cvar,
    solve_min_variance, solve_target_return, verify_constraints,
)

IDS = ["EQ", "GOLD", "DEBT"]


def cov_of(vols):
    return pd.DataFrame(np.diag(np.square(vols)), index=IDS, columns=IDS)


def spec_of(max_equity=0.5, max_w=(0.6, 0.6, 0.6), class_caps=None):
    s = ConstraintSpec(ids=IDS, max_weights=np.array(max_w), equity_mask=np.array([1.0, 0.0, 0.0]),
                       max_equity=max_equity)
    if class_caps:
        s.class_masks = {"gold": np.array([0.0, 1.0, 0.0])}
        s.class_caps = class_caps
    return s


MU = pd.Series([0.12, 0.08, 0.06], index=IDS)


def test_two_asset_min_variance_matches_the_formula():
    cov = pd.DataFrame(np.diag([0.10 ** 2, 0.20 ** 2]), index=["A", "B"], columns=["A", "B"])
    spec = ConstraintSpec(ids=["A", "B"], max_weights=np.array([1.0, 1.0]),
                          equity_mask=np.array([0.0, 0.0]), max_equity=1.0)
    w = solve_min_variance(pd.Series([0.1, 0.1], index=["A", "B"]), cov, spec)
    assert w == pytest.approx([0.8, 0.2], abs=1e-4)          # w_A = var_B / (var_A + var_B)


def test_equity_cap_binds_and_is_reported():
    w = solve_min_variance(MU, cov_of([0.20, 0.15, 0.02]), spec_of(max_equity=0.10))
    assert w == pytest.approx([0.10, 0.30, 0.60], abs=1e-3)
    assert "equity_cap" in binding_constraints(w, spec_of(max_equity=0.10))


def test_equity_cap_not_binding_when_loose():
    w = solve_min_variance(MU, cov_of([0.20, 0.15, 0.02]), spec_of(max_equity=0.50))
    assert float(w[0]) <= 0.5 + 1e-6
    assert "equity_cap" not in binding_constraints(w, spec_of(max_equity=0.50))


def test_group_cap_on_gold_is_respected():
    w = solve_min_variance(MU, cov_of([0.20, 0.15, 0.02]),
                           spec_of(max_equity=0.5, class_caps={"gold": 0.10}))
    assert float(w[1]) <= 0.10 + 1e-6 and w.sum() == pytest.approx(1.0, abs=1e-6)


def test_infeasible_selection_raises_a_clear_error():
    with pytest.raises(OptimizationError):
        solve_min_variance(MU, cov_of([0.20, 0.15, 0.02]),
                           spec_of(max_equity=0.20, class_caps={"gold": 0.10}))


def test_max_return_linear_program():
    w = solve_max_return(MU, spec_of(max_equity=0.5))
    assert w == pytest.approx([0.5, 0.5, 0.0], abs=1e-6)
    assert float(MU.values @ w) == pytest.approx(0.10)


def test_max_return_respects_group_cap():
    w = solve_max_return(MU, spec_of(max_equity=0.5, class_caps={"gold": 0.2}))
    assert w == pytest.approx([0.5, 0.2, 0.3], abs=1e-6)


def test_target_return_sits_between_the_extremes():
    cov = cov_of([0.20, 0.15, 0.02])
    spec = spec_of(max_equity=0.5)
    low, high = solve_min_variance(MU, cov, spec), solve_max_return(MU, spec)
    target = 0.5 * (float(MU.values @ low) + float(MU.values @ high))
    mid = solve_target_return(MU, cov, spec, target)
    assert float(MU.values @ mid) >= target - 1e-6

    def vol(w):
        return float(np.sqrt(w @ cov.values @ w))

    assert vol(low) - 1e-9 <= vol(mid) <= vol(high) + 1e-9


def make_scenarios(seed=0, n=260):
    rng = np.random.default_rng(seed)
    eq = rng.normal(0.002, 0.02, n)
    gold = rng.normal(0.002, 0.012, n)
    gold[rng.choice(n, 8, replace=False)] -= 0.08          # fat left tail
    debt = rng.normal(0.001, 0.0005, n)
    return pd.DataFrame({"EQ": eq, "GOLD": gold, "DEBT": debt})


def test_min_cvar_beats_min_variance_on_tail_risk():
    sc = make_scenarios()
    cov = sc.cov() * 52
    spec = spec_of(max_equity=0.5)
    w_var, w_cvar = solve_min_variance(MU, cov, spec), solve_min_cvar(MU, sc, spec)
    assert historical_cvar(sc.values @ w_cvar) <= historical_cvar(sc.values @ w_var) + 1e-9
    verify_constraints(w_cvar, spec)


def test_cvar_target_return_meets_the_target():
    sc = make_scenarios()
    spec = spec_of(max_equity=0.5)
    w = solve_cvar_target_return(MU, sc, spec, target=0.08)
    assert float(MU.values @ w) >= 0.08 - 1e-6 and float(w[0]) <= 0.5 + 1e-6


def test_historical_cvar_by_hand():
    r = np.array([-0.10, -0.06] + [0.01 + 0.001 * i for i in range(18)])
    assert historical_cvar(r, beta=0.90) == pytest.approx(0.08)      # tail = 2 scenarios
    assert historical_cvar(r, beta=0.95) == pytest.approx(0.10)      # tail = 1 scenario
    r30 = np.array([-0.10, -0.06, -0.02] + [0.02] * 27)
    assert historical_cvar(r30, beta=0.95) == pytest.approx((0.10 + 0.5 * 0.06) / 1.5)   # tail = 1.5


def test_scenarios_are_recentred_on_the_estimates():
    sc = make_scenarios()
    centred = scenario_returns(sc, MU, 52)
    expected = (1 + MU) ** (1 / 52) - 1
    assert centred.mean().values == pytest.approx(expected.values, abs=1e-12)
    assert (centred - centred.mean()).values == pytest.approx((sc - sc.mean()).values)


def test_portfolio_stats_and_effective_holdings():
    cov = cov_of([0.20, 0.15, 0.02])
    sc = make_scenarios()
    spec = spec_of()
    w = np.array([0.5, 0.25, 0.25])
    s = portfolio_stats(w, MU, cov, sc, spec, risk_free=0.07)
    assert s.expected_return == pytest.approx(0.5 * 0.12 + 0.25 * 0.08 + 0.25 * 0.06)
    assert s.volatility == pytest.approx(float(np.sqrt(w @ cov.values @ w)))
    assert s.effective_holdings == pytest.approx(1 / (0.25 + 0.0625 + 0.0625))
    assert s.equity_share == pytest.approx(0.5) and s.largest_weight == pytest.approx(0.5)


def test_verify_constraints_rejects_a_bad_answer():
    with pytest.raises(OptimizationError):
        verify_constraints(np.array([0.9, 0.1, 0.0]), spec_of(max_equity=0.5))