"""Metadata describing each supported investment CATEGORY.

This is NOT a list of investments. Individual investments (TCS, a mutual
fund, ...) are discovered dynamically through each provider's search.
"""
from typing import List

from app.modules.module2_market_analysis.schemas import (
    AssetType, CategoryInfo, ComparisonBasis, DataFrequency, SeriesKind,
)

MT, FI, LT = "market_traded", "fixed_income", "long_term"
PRICE = ComparisonBasis.PRICE_RETURN
RATE = ComparisonBasis.RATE_LEVEL

CATEGORIES: List[CategoryInfo] = [
    CategoryInfo(
        id=AssetType.STOCK, name="Stocks / Equities", group=MT,
        description="Listed company shares. Historical traded prices.",
        data_frequency=DataFrequency.DAILY, series_kind=SeriesKind.MARKET_PRICE,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=PRICE, geography="India (NSE/BSE) + international",
        primary_source="Yahoo Finance via yfinance",
        notes="yfinance is an unofficial wrapper, not an exchange feed. Data may be "
              "delayed or revised. Check Yahoo's terms before commercial use.",
    ),
    CategoryInfo(
        id=AssetType.MUTUAL_FUND, name="Mutual Funds", group=MT,
        description="Indian mutual fund schemes. Historical NAV, identified by AMFI scheme code.",
        data_frequency=DataFrequency.DAILY, series_kind=SeriesKind.NAV,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=PRICE, geography="India",
        primary_source="AMFI India NAV data, served via the community API MFapi.in",
        notes="NAV is a per-unit value published once per business day, not a traded "
              "price. NAV may be missing on some dates. Growth-option NAVs reflect "
              "reinvested gains; IDCW options do not.",
    ),
    CategoryInfo(
        id=AssetType.ETF, name="ETFs", group=MT,
        description="Exchange-traded funds. Historical market prices.",
        data_frequency=DataFrequency.DAILY, series_kind=SeriesKind.MARKET_PRICE,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=PRICE, geography="India + international",
        primary_source="Yahoo Finance via yfinance",
        notes="Market price can differ slightly from the ETF's NAV.",
    ),
    CategoryInfo(
        id=AssetType.GOLD, name="Gold", group=MT,
        description="Gold commodity price.",
        data_frequency=DataFrequency.MONTHLY, series_kind=SeriesKind.COMMODITY_PRICE,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=PRICE, geography="Global (USD per troy ounce)",
        primary_source="World Bank Commodity Markets (Pink Sheet)",
        notes="Monthly averages in USD, not INR and not daily. Cross-asset comparisons "
              "with INR assets must be resampled to monthly and carry a currency warning.",
    ),
    CategoryInfo(
        id=AssetType.SILVER, name="Silver", group=MT,
        description="Silver commodity price.",
        data_frequency=DataFrequency.MONTHLY, series_kind=SeriesKind.COMMODITY_PRICE,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=PRICE, geography="Global (USD per troy ounce)",
        primary_source="World Bank Commodity Markets (Pink Sheet)",
        notes="Monthly averages in USD.",
    ),
    CategoryInfo(
        id=AssetType.COMMODITY, name="Other Commodities", group=MT,
        description="Other commodities in the World Bank Pink Sheet (e.g. crude oil).",
        data_frequency=DataFrequency.MONTHLY, series_kind=SeriesKind.COMMODITY_PRICE,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=PRICE, geography="Global",
        primary_source="World Bank Commodity Markets (Pink Sheet)",
        notes="Units and currency vary per commodity and are reported with each series.",
    ),
    CategoryInfo(
        id=AssetType.REIT, name="REITs", group=MT,
        description="Real Estate Investment Trusts listed on exchanges.",
        data_frequency=DataFrequency.DAILY, series_kind=SeriesKind.MARKET_PRICE,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=PRICE, geography="India + international",
        primary_source="Yahoo Finance via yfinance",
        notes="Short listing history for Indian REITs. Distributions are excluded from price return.",
    ),
    CategoryInfo(
        id=AssetType.INVIT, name="InvITs", group=MT,
        description="Infrastructure Investment Trusts listed on exchanges.",
        data_frequency=DataFrequency.DAILY, series_kind=SeriesKind.MARKET_PRICE,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=PRICE, geography="India",
        primary_source="Yahoo Finance via yfinance",
        notes="Short listing history. Distributions are excluded from price return.",
    ),
    CategoryInfo(
        id=AssetType.CRYPTO, name="Cryptocurrency", group=MT,
        description="Crypto assets. Historical market prices.",
        data_frequency=DataFrequency.DAILY, series_kind=SeriesKind.MARKET_PRICE,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=PRICE, geography="Global",
        primary_source="CoinGecko API",
        notes="Free CoinGecko tier: only the last 365 days of history, low rate limits "
              "(a free Demo key in .env raises them), and non-commercial use only. "
              "Crypto trades 365 days a year, so daily annualisation uses 365 periods.",
    ),
    CategoryInfo(
        id=AssetType.FOREX, name="Currency Pairs / Forex", group=MT,
        description="Exchange rates between currencies.",
        data_frequency=DataFrequency.DAILY, series_kind=SeriesKind.MARKET_PRICE,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=PRICE, geography="Global",
        primary_source="Yahoo Finance via yfinance",
        notes="An exchange rate is not an investment return by itself.",
    ),
    CategoryInfo(
        id=AssetType.GOVERNMENT_BOND, name="Government Bonds", group=FI,
        description="Sovereign bond yields.",
        data_frequency=DataFrequency.PERIODIC, series_kind=SeriesKind.YIELD,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=RATE, geography="India",
        primary_source="RBI Database on Indian Economy (DBIE)",
        notes="Yield is NOT price and NOT total return. Compared as yield levels only.",
    ),
    CategoryInfo(
        id=AssetType.GSEC, name="Government Securities (G-Secs)", group=FI,
        description="Central/State government security yields.",
        data_frequency=DataFrequency.PERIODIC, series_kind=SeriesKind.YIELD,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=RATE, geography="India",
        primary_source="RBI Database on Indian Economy (DBIE)",
        notes="Yield is NOT price and NOT total return.",
    ),
    CategoryInfo(
        id=AssetType.TBILL, name="Treasury Bills", group=FI,
        description="Short-term government discount instruments (cut-off yields).",
        data_frequency=DataFrequency.PERIODIC, series_kind=SeriesKind.YIELD,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=RATE, geography="India",
        primary_source="RBI Database on Indian Economy (DBIE)",
        notes="Auction yields are published per auction, not daily.",
    ),
    CategoryInfo(
        id=AssetType.CORPORATE_BOND, name="Corporate Bonds", group=FI,
        description="Company-issued bonds.",
        data_frequency=DataFrequency.PERIODIC, series_kind=SeriesKind.YIELD,
        historical_data_supported=False, comparison_supported=False,
        comparison_basis=RATE, geography="India",
        primary_source="No reliable free historical source identified yet",
        notes="Free, official historical corporate bond price/yield data is limited. "
              "Will return a clear 'unavailable' message instead of estimated data.",
    ),
    CategoryInfo(
        id=AssetType.FIXED_DEPOSIT, name="Fixed Deposits", group=FI,
        description="Bank FD published interest rates by bank and tenure.",
        data_frequency=DataFrequency.PERIODIC, series_kind=SeriesKind.INTEREST_RATE,
        historical_data_supported=False, comparison_supported=False,
        comparison_basis=RATE, geography="India",
        primary_source="Official bank / RBI published rates (curated catalogue)",
        notes="No official, machine-readable history of bank FD rates is connected yet, so "
              "no FD data is shown rather than estimated numbers. FD rates are published "
              "rates for new deposits, not market returns.",
    ),
    CategoryInfo(
        id=AssetType.PPF, name="PPF", group=LT,
        description="Public Provident Fund. Government-declared quarterly rates.",
        data_frequency=DataFrequency.PERIODIC, series_kind=SeriesKind.INTEREST_RATE,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=RATE, geography="India",
        primary_source="Government of India / Ministry of Finance notifications (curated catalogue)",
        notes="Administered rate, not a market return.",
    ),
    CategoryInfo(
        id=AssetType.EPF, name="EPF", group=LT,
        description="Employees' Provident Fund. Declared annual rates.",
        data_frequency=DataFrequency.PERIODIC, series_kind=SeriesKind.INTEREST_RATE,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=RATE, geography="India",
        primary_source="EPFO / Government notifications (curated catalogue)",
        notes="One declared rate per financial year, not a market return.",
    ),
    CategoryInfo(
        id=AssetType.NPS, name="NPS", group=LT,
        description="National Pension System scheme NAVs.",
        data_frequency=DataFrequency.DAILY, series_kind=SeriesKind.NAV,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=PRICE, geography="India",
        primary_source="NPS Trust / PFRDA published scheme NAVs (to be verified)",
        notes="Availability of a machine-readable official source will be verified "
              "before this provider is built.",
    ),    CategoryInfo(
        id=AssetType.INDEX, name="Market Indices", group=MT,
        description="Market index levels (for example Nifty 50, Sensex, S&P 500), "
                    "useful as benchmarks.",
        data_frequency=DataFrequency.DAILY, series_kind=SeriesKind.MARKET_PRICE,
        historical_data_supported=True, comparison_supported=True,
        comparison_basis=PRICE, geography="India + international",
        primary_source="Yahoo Finance via yfinance",
        notes="A price index is not directly investable and excludes dividends. Funds "
              "and ETFs that track it have expenses and tracking error, so their "
              "returns differ.",
    ),
]