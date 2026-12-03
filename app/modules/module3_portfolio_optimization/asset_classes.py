"""Which asset class is each candidate, and may it be in a portfolio at all?

Classes come from RULES, never from the client: Module 1's equity cap must not be
bypassable by relabelling. When a rule cannot tell, the holding counts as EQUITY
(the safe side for the user's equity limit).
"""
import math
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from app.modules.module2_market_analysis.schemas import AssetType

EQUITY, DEBT, GOLD, COMMODITY = "equity", "debt", "gold", "commodity"

INVESTABLE_TYPES = {
    AssetType.STOCK, AssetType.MUTUAL_FUND, AssetType.ETF, AssetType.REIT, AssetType.INVIT,
}
SINGLE_ISSUER_TYPES = {AssetType.STOCK, AssetType.REIT, AssetType.INVIT}

MAX_WEIGHT_SINGLE_ISSUER = 0.35   # one company or trust
MAX_WEIGHT_DIVERSIFIED = 0.60     # a fund or ETF already holds many securities
MIN_CANDIDATES = 3
MAX_CANDIDATES = 15

_NOT_INVESTABLE = {
    AssetType.INDEX: "An index is a calculated number, not something you can buy. Use an "
                     "ETF or index fund that tracks it (for example NIFTYBEES.NS).",
    AssetType.GOLD: "World Bank gold is a monthly average price in US dollars, not something "
                    "you can hold. Use a gold ETF such as GOLDBEES.NS.",
    AssetType.SILVER: "World Bank silver is a monthly average price in US dollars, not "
                      "something you can hold. Use a silver ETF if one is available.",
    AssetType.COMMODITY: "World Bank commodity prices are reference series, not holdings.",
    AssetType.FOREX: "A currency pair is not a portfolio holding here.",
    AssetType.CRYPTO: "Crypto is not included in portfolios yet: the free data source only "
                      "provides the last 365 days.",
    AssetType.PPF: "PPF has contribution limits and a lock-in, so it cannot be freely "
                   "allocated. Its declared rate is used as the risk-free benchmark.",
    AssetType.EPF: "EPF depends on salary contributions, so it cannot be freely allocated. "
                   "Its declared rate is used as a benchmark.",
}


def not_investable_reason(asset_type: AssetType) -> str:
    return _NOT_INVESTABLE.get(
        asset_type, "This category is not available for portfolios yet (no verified data)."
    )


def max_weight_for(asset_type: AssetType) -> float:
    return MAX_WEIGHT_SINGLE_ISSUER if asset_type in SINGLE_ISSUER_TYPES else MAX_WEIGHT_DIVERSIFIED


def allows_fractional_units(asset_type: AssetType) -> bool:
    return asset_type == AssetType.MUTUAL_FUND


@dataclass
class Classification:
    asset_class: str
    basis: str
    counts_toward_equity_cap: bool
    notes: List[str] = field(default_factory=list)


_GOLD_WORD = re.compile(r"\bgold\b", re.IGNORECASE)
_SILVER_WORD = re.compile(r"\bsilver\b", re.IGNORECASE)
_DEBT_WORDS = re.compile(
    r"\b(liquid|overnight|gilt|g-?sec|bonds?|treasury|sdl|money market|debt|fixed maturity)\b",
    re.IGNORECASE,
)


def _category_from_notes(series_notes: List[str]) -> Optional[str]:
    for note in series_notes:
        if note.startswith("Category:"):
            return note[len("Category:"):].strip().rstrip(".")
    return None


def _by_name(name: str) -> Optional[Tuple[str, str]]:
    if _GOLD_WORD.search(name):
        return GOLD, "the name contains 'gold'"
    if _SILVER_WORD.search(name):
        return COMMODITY, "the name contains 'silver'"
    if _DEBT_WORDS.search(name):
        return DEBT, "the name contains a debt word (liquid, gilt, bond, ...)"
    return None


def classify(asset_type: AssetType, name: str, series_notes: List[str]) -> Classification:
    if asset_type in (AssetType.STOCK, AssetType.REIT, AssetType.INVIT):
        notes = []
        if asset_type != AssetType.STOCK:
            notes.append("REIT/InvIT units count toward the equity limit (the safe side).")
        return Classification(EQUITY, "listed share or unit", True, notes)

    if asset_type == AssetType.MUTUAL_FUND:
        category = _category_from_notes(series_notes)
        if category:
            low = category.lower()
            if low.startswith("debt"):
                return Classification(DEBT, f"AMFI category: {category}", False)
            if low.startswith("equity"):
                return Classification(EQUITY, f"AMFI category: {category}", True)
            if low.startswith("hybrid"):
                return Classification(
                    EQUITY, f"AMFI category: {category}", True,
                    ["Hybrid funds hold both equity and debt. They are counted fully as "
                     "equity, the safe side for your limit."],
                )
        guess = _by_name(name)
        if guess:
            return Classification(guess[0], f"fund name rule: {guess[1]}", guess[0] == EQUITY)
        return Classification(
            EQUITY, "unclear, so counted as equity (the safe side)", True,
            ["This fund could not be classified automatically, so it counts as equity."],
        )

    # ETF
    guess = _by_name(name)
    if guess:
        return Classification(guess[0], f"ETF name rule: {guess[1]}", guess[0] == EQUITY)
    return Classification(
        EQUITY, "ETF name rule: no gold or debt words found, counted as equity", True
    )



def check_feasibility(max_equity_pct: int, items: List[Tuple]) -> dict:
    """
    Check whether selected candidates can reach 100% allocation.

    Supports:
      Old format: (is_equity, max_weight)
      New format: (is_equity, asset_class, max_weight)
    """
    cap = max_equity_pct / 100

    equity_room = 0.0
    gold_commodity_room = 0.0
    debt_room = 0.0

    for item in items:
        if len(item) == 2:
            is_equity, max_weight = item
            asset_class = EQUITY if is_equity else DEBT
        elif len(item) == 3:
            is_equity, asset_class, max_weight = item
        else:
            raise ValueError("Invalid feasibility item format")

        if is_equity:
            equity_room += max_weight
        elif asset_class in (GOLD, COMMODITY):
            gold_commodity_room += max_weight
        else:
            debt_room += max_weight

    reachable = (
        min(cap, equity_room)
        + min(MAX_GOLD_COMMODITY_WEIGHT, gold_commodity_room)
        + debt_room
    )

    feasible = reachable >= 1 - 1e-9
    missing = max(0.0, 1 - reachable)

    extra = (
        0 if feasible
        else math.ceil(missing / MAX_WEIGHT_DIVERSIFIED - 1e-9)
    )

    return {
        "feasible": feasible,
        "max_investable_pct": round(min(reachable, 1.0) * 100, 1),
        "extra_non_equity_candidates_needed": extra,
    }

    
MAX_WEIGHT_SINGLE_ISSUER = 0.35
MAX_WEIGHT_DIVERSIFIED = 0.60
MAX_GOLD_COMMODITY_WEIGHT = 0.25