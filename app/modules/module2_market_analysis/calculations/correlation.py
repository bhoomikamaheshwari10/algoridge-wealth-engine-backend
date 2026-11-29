"""Correlation of periodic returns."""
from typing import Tuple

import pandas as pd

from app.modules.module2_market_analysis.exceptions import (
    InsufficientDataError,
    InvalidRequestError,
)


def correlation_matrix(
    returns_df: pd.DataFrame, min_overlap: int = 12
) -> Tuple[pd.DataFrame, int]:
    """Pearson correlation between columns of RETURNS (never raw prices).

    Only dates where all columns have a return are used. Raises
    InsufficientDataError when the overlap is too small to be meaningful.
    Returns (matrix, number_of_overlapping_observations).

    Correlation measures historical co-movement. It does not prove cause and
    does not guarantee future diversification.
    """
    if returns_df.shape[1] < 2:
        raise InvalidRequestError("At least 2 investments are needed for correlation.")
    overlap = returns_df.dropna(how="any")
    n = len(overlap)
    if n < min_overlap:
        raise InsufficientDataError(
            f"Only {n} overlapping return observations; at least {min_overlap} are required."
        )
    return overlap.corr(), n