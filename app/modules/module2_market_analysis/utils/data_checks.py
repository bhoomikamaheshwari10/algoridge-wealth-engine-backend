"""Simple data-quality checks for free data sources."""
from typing import List, Tuple

import numpy as np
import pandas as pd

SuspectPoint = Tuple[pd.Timestamp, float, float]  # (date, value, deviation from neighbours)


def find_suspect_points(
    series: pd.Series, sigma_multiple: float = 5.0, min_deviation: float = 0.01
) -> List[SuspectPoint]:
    """Find isolated one-day jumps that reverse the next day.

    A point is flagged when (1) it sits far from the average of its two neighbours
    (more than sigma_multiple times the series' typical daily move, and at least
    min_deviation), and (2) its neighbours are close to each other, meaning the
    price came back. A lasting level change is NOT flagged.
    """
    values = series.to_numpy(dtype=float)
    if len(values) < 20:
        return []

    returns = values[1:] / values[:-1] - 1
    median = np.median(returns)
    sigma = 1.4826 * np.median(np.abs(returns - median))  # robust spread of daily moves
    if not np.isfinite(sigma) or sigma <= 0:
        return []
    threshold = max(sigma * sigma_multiple, min_deviation)

    before, middle, after = values[:-2], values[1:-1], values[2:]
    deviation = np.abs(middle / ((before + after) / 2) - 1)
    reverted = np.abs(after / before - 1) < deviation / 2
    flagged = np.where((deviation > threshold) & reverted)[0]
    return [(series.index[i + 1], float(values[i + 1]), float(deviation[i])) for i in flagged]


def describe_suspects(points: List[SuspectPoint], max_listed: int = 3) -> str:
    listed = ", ".join(
        f"{d.date()} ({v:g}, {dev * 100:.1f}% away from its neighbouring days)"
        for d, v, dev in points[:max_listed]
    )
    more = f" and {len(points) - max_listed} more" if len(points) > max_listed else ""
    return (
        f"{len(points)} isolated one-day move(s) that reversed the next day were detected, "
        f"for example {listed}{more}. These can be genuine news-driven moves or errors in "
        "the free data source. Check them against another source before relying on them."
    )