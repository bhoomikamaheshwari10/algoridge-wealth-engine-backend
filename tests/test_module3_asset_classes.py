from app.modules.module2_market_analysis.schemas import AssetType
from app.modules.module3_portfolio_optimization.asset_classes import (
    DEBT, EQUITY, GOLD, check_feasibility, classify, max_weight_for,
)


def test_stock_is_equity():
    c = classify(AssetType.STOCK, "Tata Consultancy Services Limited", [])
    assert c.asset_class == EQUITY and c.counts_toward_equity_cap


def test_gold_etf_is_gold():
    c = classify(AssetType.ETF, "Nippon India ETF Gold BeES", [])
    assert c.asset_class == GOLD and not c.counts_toward_equity_cap


def test_index_etf_defaults_to_equity():
    assert classify(AssetType.ETF, "Nippon India ETF Nifty 50 BeES", []).asset_class == EQUITY


def test_liquid_etf_is_debt():
    assert classify(AssetType.ETF, "Nippon India ETF Liquid BeES", []).asset_class == DEBT


def test_fund_uses_amfi_category():
    debt = classify(AssetType.MUTUAL_FUND, "Some Fund", ["Category: Debt Schemes - Liquid Fund."])
    equity = classify(AssetType.MUTUAL_FUND, "Some Fund", ["Category: Equity Schemes - ELSS- Tax Saver Fund."])
    assert debt.asset_class == DEBT and equity.asset_class == EQUITY


def test_hybrid_fund_counts_as_equity():
    c = classify(AssetType.MUTUAL_FUND, "Some Fund", ["Category: Hybrid Schemes - Balanced Advantage."])
    assert c.asset_class == EQUITY and c.counts_toward_equity_cap


def test_unclear_fund_counts_as_equity():
    c = classify(AssetType.MUTUAL_FUND, "Mystery Plan", [])
    assert c.asset_class == EQUITY and "unclear" in c.basis


def test_all_equity_selection_is_infeasible_under_50_cap():
    result = check_feasibility(50, [(True, 0.35)] * 3)
    assert result["feasible"] is False
    assert result["max_investable_pct"] == 50.0
    assert result["extra_non_equity_candidates_needed"] == 1


def test_selection_with_debt_is_feasible():
    result = check_feasibility(50, [(True, 0.35), (True, 0.6), (False, 0.6), (False, 0.6)])
    assert result["feasible"] is True


def test_max_weights_by_type():
    assert max_weight_for(AssetType.STOCK) == 0.35
    assert max_weight_for(AssetType.ETF) == 0.60