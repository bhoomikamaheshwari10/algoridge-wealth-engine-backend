
import numpy as np
import pytest

from app.modules.module3_portfolio_optimization.portfolio_builder import (
    _solve_with_minimum_holding,
)
from app.modules.module3_portfolio_optimization.optimizers import (
    ConstraintSpec,
    OptimizationError,
)


def make_spec():
    return ConstraintSpec(
        ids=["A", "B", "C"],
        max_weights=np.array([1.0, 1.0, 1.0]),
        equity_mask=np.array([0.0, 0.0, 0.0]),
        max_equity=1.0,
    )


def test_small_holding_is_excluded_and_portfolio_is_resolved():
    spec = make_spec()
    names = {"A": "Asset A", "B": "Asset B", "C": "Asset C"}
    calls = []

    def fake_solver(current_spec):
        calls.append(current_spec.max_weights.copy())

        if len(calls) == 1:
            return np.array([0.02, 0.48, 0.50])

        return np.array([0.0, 0.49, 0.51])

    weights, final_spec, excluded = _solve_with_minimum_holding(
        fake_solver, spec, names
    )

    assert len(calls) == 2
    assert weights == pytest.approx([0.0, 0.49, 0.51])
    assert final_spec.max_weights[0] == 0.0

    assert len(excluded) == 1
    assert excluded[0]["id"] == "A"
    assert excluded[0]["name"] == "Asset A"
    assert excluded[0]["initial_weight_pct"] == 2.0


def test_valid_holdings_are_not_excluded():
    spec = make_spec()
    names = {"A": "Asset A", "B": "Asset B", "C": "Asset C"}

    def fake_solver(current_spec):
        return np.array([0.20, 0.30, 0.50])

    weights, final_spec, excluded = _solve_with_minimum_holding(
        fake_solver, spec, names
    )

    assert weights == pytest.approx([0.20, 0.30, 0.50])
    assert excluded == []
    assert final_spec.max_weights.tolist() == [1.0, 1.0, 1.0]


def test_multiple_small_holdings_are_excluded_together():
    spec = make_spec()
    names = {"A": "Asset A", "B": "Asset B", "C": "Asset C"}
    calls = []

    def fake_solver(current_spec):
        calls.append(current_spec.max_weights.copy())

        if len(calls) == 1:
            return np.array([0.02, 0.03, 0.95])

        return np.array([0.0, 0.0, 1.0])

    weights, final_spec, excluded = _solve_with_minimum_holding(
        fake_solver, spec, names
    )

    assert len(calls) == 2
    assert weights == pytest.approx([0.0, 0.0, 1.0])
    assert final_spec.max_weights.tolist() == [0.0, 0.0, 1.0]
    assert {item["id"] for item in excluded} == {"A", "B"}


def test_solver_that_never_stabilizes_raises_error():
    spec = make_spec()
    names = {"A": "Asset A", "B": "Asset B", "C": "Asset C"}

    def fake_solver(current_spec):
        # Deliberately unrealistic solver output to exercise the safety guard.
        return np.array([0.02, 0.48, 0.50])

    with pytest.raises(OptimizationError, match="did not stabilize"):
        _solve_with_minimum_holding(fake_solver, spec, names)

from types import SimpleNamespace

import pandas as pd

from app.modules.module3_portfolio_optimization import portfolio_builder as builder


def test_build_portfolios_returns_three_valid_portfolios(monkeypatch):
    ids = ["EQ", "GOLD", "DEBT"]

    prices = pd.DataFrame(
        {
            "EQ": [100, 102, 101, 104, 106],
            "GOLD": [100, 101, 103, 102, 105],
            "DEBT": [100, 100.2, 100.4, 100.6, 100.8],
        },
        index=pd.date_range("2025-01-01", periods=5, freq="W"),
    )

    candidates = [
        SimpleNamespace(
            id="EQ",
            loaded=SimpleNamespace(metadata=SimpleNamespace(name="Equity Fund")),
            classification=SimpleNamespace(
                asset_class="equity",
                counts_toward_equity_cap=True,
            ),
            max_weight=0.50,
        ),
        SimpleNamespace(
            id="GOLD",
            loaded=SimpleNamespace(metadata=SimpleNamespace(name="Gold Fund")),
            classification=SimpleNamespace(
                asset_class="gold",
                counts_toward_equity_cap=False,
            ),
            max_weight=0.25,
        ),
        SimpleNamespace(
            id="DEBT",
            loaded=SimpleNamespace(metadata=SimpleNamespace(name="Debt Fund")),
            classification=SimpleNamespace(
                asset_class="debt",
                counts_toward_equity_cap=False,
            ),
            max_weight=1.0,
        ),
    ]

    data = SimpleNamespace(
        prices=prices,
        periods_per_year=52,
        candidates=candidates,
        frequency="weekly",
        requested_period="5y",
        limited_by=None,
        warnings=[],
    )

    mu = pd.Series([0.12, 0.08, 0.06], index=ids)
    cov = pd.DataFrame(
        [
            [0.04, 0.0, 0.0],
            [0.0, 0.02, 0.0],
            [0.0, 0.0, 0.001],
        ],
        index=ids,
        columns=ids,
    )

    inputs = SimpleNamespace(
        data=data,
        tables=SimpleNamespace(blended=mu, shrunk_cov=cov),
        risk_free=0.04,
    )

    limits = SimpleNamespace(
        user_id="test-user",
        risk_category="medium",
        risk_category_label="Medium",
        max_equity_pct=50,
    )

    request = SimpleNamespace()

    spec = builder.ConstraintSpec(
        ids=ids,
        max_weights=np.array([0.50, 0.25, 1.0]),
        equity_mask=np.array([1.0, 0.0, 0.0]),
        max_equity=0.50,
        class_masks={
            "gold": np.array([0.0, 1.0, 0.0]),
            "commodity": np.array([0.0, 0.0, 0.0]),
        },
        class_caps={"gold": 0.25, "commodity": 0.25},
    )

    monkeypatch.setattr(
        builder, "load_estimation_inputs",
        lambda request, weight: inputs,
    )
    monkeypatch.setattr(
        builder, "check_feasibility",
        lambda *args: {"feasible": True},
    )
    monkeypatch.setattr(builder, "build_spec", lambda *args: spec)
    monkeypatch.setattr(
        builder, "periodic_returns_frame",
        lambda frame: frame.pct_change().dropna(),
    )
    monkeypatch.setattr(
        builder, "scenario_returns",
        lambda *args: pd.DataFrame(
            np.zeros((10, 3)), columns=ids
        ),
    )

    monkeypatch.setattr(
        builder, "solve_min_variance",
        lambda *args: np.array([0.40, 0.20, 0.40]),
    )
    monkeypatch.setattr(
        builder, "solve_max_return",
        lambda *args: np.array([0.50, 0.25, 0.25]),
    )
    monkeypatch.setattr(
        builder, "solve_target_return",
        lambda mu, cov, spec, target: (
            np.array([0.45, 0.25, 0.30])
            if target < 0.0895
            else np.array([0.50, 0.25, 0.25])
        ),
    )

    monkeypatch.setattr(
        builder, "portfolio_stats",
        lambda weights, *args: SimpleNamespace(
            expected_return=float(mu.values @ weights),
            volatility=0.05,
            sharpe=0.50,
            cvar=0.02,
            equity_share=float(weights[0]),
            effective_holdings=1.0 / float(np.sum(weights ** 2)),
            largest_weight=float(np.max(weights)),
        ),
    )
    monkeypatch.setattr(
        builder, "binding_constraints",
        lambda *args: [],
    )

    result = builder.build_portfolios(limits, request, 0.5)

    assert result["recommended_portfolio_key"] == "balanced"
    assert len(result["portfolios"]) == 3

    assert [p["key"] for p in result["portfolios"]] == [
        "lower_risk",
        "balanced",
        "growth",
    ]

    for portfolio in result["portfolios"]:
        weights = portfolio["weights"]

        assert sum(item["weight_pct"] for item in weights) == pytest.approx(100.0)
        assert portfolio["equity_pct"] <= 50.0
        assert portfolio["gold_commodity_pct"] <= 25.0
        assert all(item["weight_pct"] >= 5.0 for item in weights)
        assert portfolio["holdings_count"] == 3
