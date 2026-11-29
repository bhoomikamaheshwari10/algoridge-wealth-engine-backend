"""Compare several investments (Features 5, 6 and 7), including interest-rate series.

Flow: validate -> choose common frequency -> load each series -> align on common
dates -> metrics + chart data + correlation -> warnings.

Market investments (prices / NAVs) get return and risk metrics. Rate series
(PPF, EPF) get rate-level statistics, and administered schemes also get an
illustrative accrual line. Rates are never fed into return, volatility or
correlation formulas.
"""
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from app.modules.module2_market_analysis.calculations.correlation import correlation_matrix
from app.modules.module2_market_analysis.calculations.drawdown import max_drawdown
from app.modules.module2_market_analysis.calculations.normalization import (
    RESAMPLE_RULES,
    align_series,
    normalize_to_base,
)
from app.modules.module2_market_analysis.calculations.returns import (
    DAYS_PER_YEAR,
    cagr,
    get_periods_per_year,
    periodic_returns,
    total_return,
)
from app.modules.module2_market_analysis.calculations.risk_metrics import annualized_volatility
from app.modules.module2_market_analysis.catalog import CATEGORIES
from app.modules.module2_market_analysis.exceptions import (
    InsufficientDataError,
    InvalidRequestError,
    MarketDataError,
    UnsupportedAssetTypeError,
)
from app.modules.module2_market_analysis.schemas import (
    AssetType,
    BarCharts,
    BarPoint,
    CategoryInfo,
    CompareCharts,
    CompareInvestmentRef,
    CompareInvestmentResult,
    CompareResponse,
    ComparisonBasis,
    ComparisonMetrics,
    ComparisonWindow,
    CorrelationResult,
    DataFrequency,
    NormalizedSeries,
    PerformanceChart,
    RateInvestmentResult,
    RateLevelChart,
    RateVsMarketRow,
    SeriesKind,
)
from app.modules.module2_market_analysis.services.analysis_service import (
    COVERAGE_TOLERANCE_DAYS,
    MIN_YEARS_FOR_CAGR,
)
from app.modules.module2_market_analysis.services.history_service import (
    DISCLAIMER,
    FREQ_ORDER,
    load_series,
)
from app.modules.module2_market_analysis.utils.date_utils import get_start_date

# Asset types whose price excludes dividends / distributions
DISTRIBUTING_TYPES = {
    AssetType.STOCK, AssetType.ETF, AssetType.REIT, AssetType.INVIT, AssetType.INDEX,
}
# Administered savings schemes where "100 growing at the declared rate" is meaningful
ACCRUAL_TYPES = {AssetType.PPF, AssetType.EPF}


def _pct(value: float) -> float:
    return round(float(value) * 100, 2)


def _category(asset_type: AssetType) -> Optional[CategoryInfo]:
    return next((c for c in CATEGORIES if c.id == asset_type), None)


def is_rate_ref(ref: CompareInvestmentRef) -> bool:
    cat = _category(ref.asset_type)
    return cat is not None and cat.comparison_basis == ComparisonBasis.RATE_LEVEL


def _validate_selection(refs: List[CompareInvestmentRef]) -> None:
    seen = set()
    for ref in refs:
        key = (ref.asset_type, ref.symbol.strip().upper())
        if key in seen:
            raise InvalidRequestError(
                f"'{ref.symbol.strip()}' ({ref.asset_type.value}) was selected more than once."
            )
        seen.add(key)

        cat = _category(ref.asset_type)
        if cat is None or not cat.comparison_supported or not cat.historical_data_supported:
            reason = cat.notes if cat and cat.notes else "no data source is available."
            raise UnsupportedAssetTypeError(
                f"'{ref.asset_type.value}' cannot be compared: {reason}"
            )


def _metrics(prices: pd.Series, periods_per_year: int) -> ComparisonMetrics:
    tr = total_return(prices)
    cg = cagr(prices, min_years=MIN_YEARS_FOR_CAGR)
    rets = periodic_returns(prices)
    try:
        vol: Optional[float] = annualized_volatility(rets, periods_per_year)
    except InsufficientDataError:
        vol = None
    dd = max_drawdown(prices)
    return ComparisonMetrics(
        total_return_pct=_pct(tr),
        cagr_pct=_pct(cg) if cg is not None else None,
        annualized_volatility_pct=_pct(vol) if vol is not None else None,
        max_drawdown_pct=_pct(dd["max_drawdown"]),
        max_drawdown_peak_date=dd["peak_date"],
        max_drawdown_trough_date=dd["trough_date"],
        max_drawdown_recovery_date=dd["recovery_date"],
    )


def _accrual(rates: pd.Series) -> pd.Series:
    """Illustration: 100 growing at the declared rate.

    Each step grows by (1 + rate) ** (days / 365.25), using the rate in force in
    that month. Real PPF/EPF interest is credited once a year and depends on
    deposit timing, so this is an illustration, not an account statement.
    """
    days = pd.Series(rates.index, index=rates.index).diff().dt.days.fillna(0).to_numpy()
    factors = (1 + rates.to_numpy(dtype=float) / 100.0) ** (days / DAYS_PER_YEAR)
    return pd.Series(100.0 * np.cumprod(factors), index=rates.index)


def _rate_result(
    inv_id: str, loaded, rates: pd.Series, accrual: Optional[pd.Series]
) -> RateInvestmentResult:
    meta = loaded.metadata
    changed = (rates - rates.shift(1)).abs() > 1e-9  # the first value compares with NaN: False
    return RateInvestmentResult(
        id=inv_id,
        identifier=meta.identifier,
        name=meta.name,
        asset_type=meta.asset_type,
        series_kind=meta.series_kind,
        currency=meta.currency,
        unit=meta.unit,
        source=meta.source,
        native_frequency=meta.frequency,
        history_start=loaded.series.index[0].date().isoformat(),
        history_end=loaded.series.index[-1].date().isoformat(),
        first_rate_pct=round(float(rates.iloc[0]), 2),
        latest_rate_pct=round(float(rates.iloc[-1]), 2),
        average_rate_pct=round(float(rates.mean()), 2),
        minimum_rate_pct=round(float(rates.min()), 2),
        maximum_rate_pct=round(float(rates.max()), 2),
        change_over_window_pp=round(float(rates.iloc[-1] - rates.iloc[0]), 2),
        number_of_rate_changes=int(changed.sum()),
        accrual_total_return_pct=_pct(accrual.iloc[-1] / 100 - 1) if accrual is not None else None,
    )


def compare_investments(
    refs: List[CompareInvestmentRef], period: str = "5y", frequency: str = "monthly"
) -> CompareResponse:
    # ---- 1. Validate inputs ----
    freq_req = (frequency or "").strip().lower()
    if freq_req not in RESAMPLE_RULES:
        raise InvalidRequestError(
            f"Unsupported frequency '{frequency}'. Allowed: {', '.join(RESAMPLE_RULES)}."
        )
    requested_start = get_start_date(period)  # also validates the period
    period_key = period.strip().lower()
    _validate_selection(refs)

    warnings: List[str] = []

    # ---- 2. Choose one common frequency (never finer than the coarsest data) ----
    def native_order(ref: CompareInvestmentRef) -> int:
        cat = _category(ref.asset_type)
        if cat.data_frequency == DataFrequency.PERIODIC:
            return FREQ_ORDER["monthly"]  # rate series are served as monthly step lines
        return FREQ_ORDER.get(cat.data_frequency.value, 1)

    coarsest = max(native_order(r) for r in refs)
    effective_order = max(FREQ_ORDER[freq_req], coarsest)
    effective = next(name for name, order in FREQ_ORDER.items() if order == effective_order)
    if effective != freq_req:
        slow = [r.symbol.strip() for r in refs if native_order(r) == effective_order]
        warnings.append(
            f"You asked for {freq_req} comparison, but {', '.join(slow)} only has "
            f"{effective} data. All investments were converted to {effective} so they "
            "can be compared fairly."
        )

    # ---- 3. Load every series (same function /history and /analyze use) ----
    loaded_map = {}
    rate_ids = set()
    for ref in refs:
        symbol = ref.symbol.strip()
        inv_id = f"{ref.asset_type.value}:{symbol}"
        try:
            loaded_map[inv_id] = load_series(ref.asset_type, symbol, period_key, effective)
        except MarketDataError as exc:
            exc.message = f"{symbol} ({ref.asset_type.value}): {exc.message}"
            raise
        if is_rate_ref(ref):
            rate_ids.add(inv_id)

    # ---- 4. Align on common dates ----
    try:
        df = align_series({k: v.series for k, v in loaded_map.items()}, effective)
    except InsufficientDataError:
        ranges = "; ".join(
            f"{k}: {v.series.index[0].date()} to {v.series.index[-1].date()}"
            for k, v in loaded_map.items()
        )
        raise InsufficientDataError(
            "The selected investments do not have enough overlapping dates to be "
            f"compared. Their data ranges are: {ranges}."
        )

    # align_series labels the last monthly/weekly point with the period-end date
    # (e.g. 30 Nov), which can be a FUTURE date. Use the real last data date.
    last_real = min(v.latest_date for v in loaded_map.values())
    if df.index[-1] > last_real:
        labels = df.index.tolist()
        labels[-1] = last_real
        df.index = pd.DatetimeIndex(labels)

    start_ts, end_ts = df.index[0], df.index[-1]
    tolerance = COVERAGE_TOLERANCE_DAYS[effective]

    # Warn when an investment with older data ends the window early
    latest_dates = {k: v.latest_date for k, v in loaded_map.items()}
    ends_early = min(latest_dates, key=latest_dates.get)
    if (max(latest_dates.values()) - end_ts).days > 7:
        warnings.append(
            f"The comparison window ends on {end_ts.date()} because {ends_early} only has "
            f"data up to {latest_dates[ends_early].date()}. Newer data of the other "
            "investments is not used."
        )

    history_years = round((end_ts - start_ts).days / DAYS_PER_YEAR, 2)
    shorter = (
        requested_start is not None
        and (start_ts - pd.Timestamp(requested_start)).days > tolerance
    )
    starts = {k: v.series.index[0] for k, v in loaded_map.items()}
    latest_id = max(starts, key=starts.get)
    limited_by = (
        latest_id if (starts[latest_id] - min(starts.values())).days > tolerance else None
    )
    if limited_by:
        warnings.append(
            f"The comparison window starts on {start_ts.date()} because {limited_by} only "
            f"has history from {starts[limited_by].date()}. Older history of the other "
            "investments is not used, so every investment is measured over the same dates."
        )
    elif shorter:
        warnings.append(
            f"Only about {history_years} years of overlapping history are available, "
            f"less than the requested {period_key}."
        )
    if len(df) < 12:
        warnings.append(
            f"Only {len(df)} aligned data points are available. Metrics based on so few "
            "points are not reliable."
        )

    # ---- 5. Metrics on the common window ----
    market_refs = [r for r in refs if not is_rate_ref(r)]
    all_crypto = bool(market_refs) and all(r.asset_type == AssetType.CRYPTO for r in market_refs)
    ppy = 365 if (effective == "daily" and all_crypto) else get_periods_per_year(effective)

    market_results: List[CompareInvestmentResult] = []
    rate_results: List[RateInvestmentResult] = []
    accruals: Dict[str, pd.Series] = {}
    for inv_id, loaded in loaded_map.items():
        meta = loaded.metadata
        column = df[inv_id]
        if inv_id in rate_ids:
            accrual = _accrual(column) if meta.asset_type in ACCRUAL_TYPES else None
            if accrual is not None:
                accruals[inv_id] = accrual
            rate_results.append(_rate_result(inv_id, loaded, column, accrual))
        else:
            market_results.append(
                CompareInvestmentResult(
                    id=inv_id,
                    identifier=meta.identifier,
                    name=meta.name,
                    asset_type=meta.asset_type,
                    series_kind=meta.series_kind,
                    currency=meta.currency,
                    unit=meta.unit,
                    source=meta.source,
                    native_frequency=meta.frequency,
                    history_start=loaded.series.index[0].date().isoformat(),
                    history_end=loaded.series.index[-1].date().isoformat(),
                    first_value=round(float(column.iloc[0]), 4),
                    last_value=round(float(column.iloc[-1]), 4),
                    metrics=_metrics(column, ppy),
                )
            )

    # ---- 6. Chart data for Flutter ----
    dates = [d.date().isoformat() for d in df.index]
    names = {r.id: r.name for r in market_results}

    performance_series = [
        NormalizedSeries(
            id=r.id,
            label=r.name,
            values=[round(float(v), 2) for v in normalize_to_base(df[r.id]).tolist()],
        )
        for r in market_results
    ]
    for rate in rate_results:
        if rate.id in accruals:
            performance_series.append(
                NormalizedSeries(
                    id=rate.id,
                    label=f"{rate.name} (illustration: 100 growing at the declared rate)",
                    values=[round(float(v), 2) for v in accruals[rate.id].tolist()],
                )
            )
    performance = PerformanceChart(
        base_value=100.0,
        dates=dates if performance_series else [],
        series=performance_series,
    )
    bars = BarCharts(
        total_return_pct=[
            BarPoint(id=r.id, label=r.name, value=r.metrics.total_return_pct)
            for r in market_results
        ],
        annualized_volatility_pct=[
            BarPoint(id=r.id, label=r.name, value=r.metrics.annualized_volatility_pct)
            for r in market_results
        ],
        max_drawdown_pct=[
            BarPoint(id=r.id, label=r.name, value=r.metrics.max_drawdown_pct)
            for r in market_results
        ],
    )
    rate_levels: Optional[RateLevelChart] = None
    if rate_results:
        rate_levels = RateLevelChart(
            dates=dates,
            series=[
                NormalizedSeries(
                    id=r.id,
                    label=r.name,
                    values=[round(float(v), 2) for v in df[r.id].tolist()],
                )
                for r in rate_results
            ],
        )

    # ---- 7. Rate vs market table ----
    rate_vs_market = [
        RateVsMarketRow(
            market_id=m.id,
            market_label=m.name,
            rate_id=r.id,
            rate_label=r.name,
            market_total_return_pct=m.metrics.total_return_pct,
            market_cagr_pct=m.metrics.cagr_pct,
            rate_average_pct=r.average_rate_pct,
            rate_accrual_total_return_pct=r.accrual_total_return_pct,
            cagr_minus_average_rate_pp=(
                round(m.metrics.cagr_pct - r.average_rate_pct, 2)
                if m.metrics.cagr_pct is not None
                else None
            ),
        )
        for m in market_results
        for r in rate_results
    ]

    # ---- 8. Correlation of periodic RETURNS (market investments only) ----
    corr_result: Optional[CorrelationResult] = None
    market_columns = [r.id for r in market_results]
    if len(market_columns) >= 2:
        returns_df = df[market_columns].pct_change().dropna(how="any")
        try:
            corr, n_obs = correlation_matrix(returns_df, min_overlap=12)
            corr_result = CorrelationResult(
                ids=list(corr.columns),
                labels=[names[c] for c in corr.columns],
                matrix=[
                    [None if pd.isna(v) else round(float(v), 3) for v in row]
                    for row in corr.values.tolist()
                ],
                observations=n_obs,
                return_frequency=effective,
            )
            if n_obs < 30:
                warnings.append(
                    f"Correlation is based on only {n_obs} return observations and may be "
                    "unreliable. Use a longer period or a finer frequency for more observations."
                )
        except InsufficientDataError as exc:
            warnings.append(f"Correlation was not calculated: {exc.message}")
    elif rate_results:
        warnings.append(
            "Correlation is calculated only between market investments, so it is not shown "
            "for this selection."
        )

    # ---- 9. Honest warnings about what is being compared ----
    currencies = {(loaded.metadata.currency or "unknown") for loaded in loaded_map.values()}
    if len(currencies) > 1:
        warnings.append(
            f"These investments use different currencies ({', '.join(sorted(currencies))}). "
            "Each return is calculated in its own currency and is NOT adjusted for "
            "exchange-rate changes."
        )
    kinds = {r.series_kind for r in market_results}
    if len(kinds) > 1:
        warnings.append(
            "This comparison mixes different kinds of series ("
            + ", ".join(sorted(k.value.replace("_", " ") for k in kinds))
            + "). Raw values are not comparable, so only percentage returns are compared."
        )
    if SeriesKind.NAV in kinds and any(r.asset_type in DISTRIBUTING_TYPES for r in market_results):
        warnings.append(
            "Stock prices and price indices exclude dividends, while Growth-option fund "
            "NAVs include reinvested income. ETFs vary: some keep dividends inside their "
            "price, others pay them out. The fund can look slightly better than a "
            "like-for-like total-return comparison against a stock or index."
        )
    if SeriesKind.COMMODITY_PRICE in kinds and len(kinds) > 1:
        warnings.append(
            "Commodity prices are monthly averages, while stocks and funds use the last "
            "value of each month. Month-to-month returns are therefore not measured at "
            "exactly the same moments, which can understate short-term correlation."
        )
    if rate_results:
        warnings.append(
            "Interest-rate series (such as PPF and EPF) are declared rates, not market "
            "prices. They carry no market price risk, so volatility, drawdown and "
            "correlation are not calculated for them. A declared rate and a market return "
            "are not equivalent: market returns can be negative and are not guaranteed."
        )
        if accruals:
            warnings.append(
                "The rate lines on the performance chart are an illustration of 100 growing "
                "at the declared rate. Real PPF/EPF interest is credited once a year and "
                "depends on when money was deposited."
            )
    if effective == "monthly":
        warnings.append(
            "Monthly points use the last available value in each month. The final point "
            "may cover a partial month."
        )

    methodology = [
        f"Dates: each investment is converted to {effective} frequency, and only dates "
        f"where every investment has a value are kept ({len(df)} dates, "
        f"{start_ts.date()} to {end_ts.date()}). Nothing is filled in or estimated.",
    ]
    if market_results:
        methodology += [
            "Normalized performance = value / first value x 100. Every line starts at 100, "
            "so 130 means +30% since the start of the window. Raw prices are never compared "
            "because their scales differ.",
            "Total return, CAGR, volatility and maximum drawdown use the same formulas as "
            "/analyze, calculated over the common window.",
            f"Volatility = sample standard deviation of {effective} returns x sqrt({ppy}).",
            f"Correlation = Pearson correlation of {effective} percentage returns (not "
            "prices). It measures historical co-movement only. It does not show causation "
            "and does not guarantee future diversification.",
        ]
    if rate_results:
        methodology += [
            "Rate series: latest, average, minimum and maximum are taken from the rate "
            "values in the common window. The average counts each period equally.",
            "Where shown, the illustration line grows 100 by (1 + declared rate) ^ (days / "
            "365.25) for each step, using the rate in force in that month.",
        ]
        if market_results:
            methodology.append(
                "rate_vs_market compares each market investment's CAGR with the average "
                "declared rate over the same window. The difference is in percentage points."
            )
    methodology.append("All figures are historical. Past performance does not guarantee future results.")

    comparison_type = "mixed" if (market_results and rate_results) else (
        "rate" if rate_results else "market"
    )

    return CompareResponse(
        period=period_key,
        requested_frequency=freq_req,
        comparison_frequency=effective,
        window=ComparisonWindow(
            requested_period=period_key,
            requested_start_date=requested_start.isoformat() if requested_start else None,
            start_date=start_ts.date().isoformat(),
            end_date=end_ts.date().isoformat(),
            aligned_points=len(df),
            history_years=history_years,
            shorter_than_requested=shorter,
            limited_by=limited_by,
        ),
        comparison_type=comparison_type,
        investments=market_results,
        rate_investments=rate_results,
        rate_vs_market=rate_vs_market,
        charts=CompareCharts(
            performance=performance,
            bars=bars,
            correlation_matrix=corr_result,
            rate_levels=rate_levels,
        ),
        warnings=warnings,
        methodology=methodology,
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        disclaimer=DISCLAIMER,
    )