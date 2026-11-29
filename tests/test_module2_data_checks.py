import numpy as np
import pandas as pd

from app.modules.module2_market_analysis.utils.data_checks import find_suspect_points


def make(values):
    return pd.Series(values, index=pd.date_range("2024-01-01", periods=len(values)), dtype=float)


def test_flags_isolated_reversed_spike():
    values = [100 + 0.1 * i for i in range(40)]
    values[20] *= 1.05  # one-day spike that comes back
    found = find_suspect_points(make(values))
    assert len(found) == 1
    assert found[0][0] == make(values).index[20]


def test_ignores_lasting_step_change():
    values = list(100 + 0.05 * np.sin(np.arange(60)))
    for i in range(30, 60):
        values[i] += 10  # a real level change that stays
    assert find_suspect_points(make(values)) == []


def test_ignores_short_or_flat_series():
    assert find_suspect_points(make([100 + i for i in range(10)])) == []
    assert find_suspect_points(make([100.0] * 30)) == []