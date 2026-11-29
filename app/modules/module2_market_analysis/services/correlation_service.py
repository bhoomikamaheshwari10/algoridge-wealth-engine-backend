"""Correlation analysis (Feature 6).

A thin wrapper over compare_investments(): the dates are fetched, cleaned and
aligned in exactly one place, so /compare and /correlation can never disagree.
"""
from itertools import combinations
from typing import List

from app.modules.module2_market_analysis.exceptions import (
    InsufficientDataError,
    InvalidRequestError,
)
from app.modules.module2_market_analysis.schemas import (
    CompareInvestmentRef,
    CorrelationAnalysisResponse,
    CorrelationPair,
)
from app.modules.module2_market_analysis.services.comparison_service import (
    compare_investments,
    is_rate_ref,
)
from app.modules.module2_market_analysis.services.history_service import DISCLAIMER

MIN_OBSERVATIONS = 12  # same threshold used inside the comparison


def describe_strength(value: float) -> str:
    size = abs(value)
    if size >= 0.8:
        return "very strong"
    if size >= 0.6:
        return "strong"
    if size >= 0.4:
        return "moderate"
    if size >= 0.2:
        return "weak"
    return "very weak"


def correlate_investments(
    refs: List[CompareInvestmentRef], period: str = "5y", frequency: str = "monthly"
) -> CorrelationAnalysisResponse:
    if any(is_rate_ref(r) for r in refs):
        raise InvalidRequestError(
            "Correlation applies to price-based investments only. Remove rate-based "
            "series such as PPF or EPF."
        )
    comp = compare_investments(refs, period, frequency)
    corr = comp.charts.correlation_matrix
    window = comp.window

    if corr is None:
        raise InsufficientDataError(
            f"Correlation needs at least {MIN_OBSERVATIONS} overlapping return observations, "
            f"but the selected investments only have {max(window.aligned_points - 1, 0)} "
            f"({window.start_date} to {window.end_date} at {comp.comparison_frequency} "
            "frequency). Try a longer period, a finer frequency, or investments with "
            "longer history."
        )

    pairs: List[CorrelationPair] = []
    skipped: List[str] = []
    for i, j in combinations(range(len(corr.ids)), 2):
        value = corr.matrix[i][j]
        if value is None:
            skipped.append(f"{corr.labels[i]} / {corr.labels[j]}")
            continue
        pairs.append(
            CorrelationPair(
                id_a=corr.ids[i],
                label_a=corr.labels[i],
                id_b=corr.ids[j],
                label_b=corr.labels[j],
                correlation=value,
                direction="positive" if value >= 0 else "negative",
                strength=describe_strength(value),
            )
        )
    pairs.sort(key=lambda p: abs(p.correlation), reverse=True)

    warnings = list(comp.warnings)
    if skipped:
        warnings.append(
            "Correlation could not be calculated for: " + "; ".join(skipped) +
            " (one of the series did not change over the period)."
        )

    freq = comp.comparison_frequency
    methodology = [
        f"Dates: each investment is converted to {freq} frequency and only dates where "
        f"every investment has a value are kept ({window.aligned_points} dates, "
        f"{window.start_date} to {window.end_date}), giving {corr.observations} {freq} "
        "return observations. Nothing is filled in or estimated.",
        f"Correlation = Pearson correlation of {freq} percentage returns (not prices). "
        "It runs from -1 (move in opposite directions) through 0 (no linear "
        "relationship) to +1 (move together).",
        "Strength labels use the absolute value: below 0.2 very weak, 0.2 to 0.4 weak, "
        "0.4 to 0.6 moderate, 0.6 to 0.8 strong, 0.8 or more very strong.",
        "Correlation measures historical co-movement only. It does not show causation, "
        "and relationships change over time, so it does not guarantee future "
        "diversification.",
        "The result depends on the period and frequency chosen. Daily, weekly and "
        "monthly correlations of the same investments can differ.",
    ]

    return CorrelationAnalysisResponse(
        period=comp.period,
        comparison_frequency=freq,
        window=window,
        correlation=corr,
        pairs=pairs,
        warnings=warnings,
        methodology=methodology,
        retrieved_at=comp.retrieved_at,
        disclaimer=DISCLAIMER,
    )