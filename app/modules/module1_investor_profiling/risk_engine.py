"""Python risk scoring engine (Module 1).

This file alone decides the score, the caps and the final category.
Neither Flutter nor the LLM can change them.
"""

SCORING_VERSION = "v1-heuristic"

CATEGORIES = ["low", "medium", "high"]
CATEGORY_LABEL = {"low": "Low Risk", "medium": "Medium Risk", "high": "High Risk"}
MAX_EQUITY_PCT = {"low": 20, "medium": 50, "high": 80}  # used later by Module 3

LOW_MAX = 35             # 0-35   -> low
MEDIUM_MAX = 65          # 36-65  -> medium, 66+ -> high
BUDGET_TO_INCOME_CAP = 0.5
CONTRADICTION_GAP = 0.6

# Display options: (value sent by Flutter, label shown to the user)
OPTIONS = {
    "employment_type": [("student", "Student"), ("salaried", "Salaried"),
                        ("self_employed", "Self-employed or business"), ("retired", "Retired")],
    "monthly_income": [("under_25k", "Under ₹25k"), ("25k_50k", "₹25-50k"),
                       ("50k_1l", "₹50k-1L"), ("1l_2l", "₹1-2L"), ("above_2l", "Above ₹2L")],
    "emergency_fund": [("none", "None"), ("under_3m", "Under 3 months"),
                       ("3_6m", "3-6 months"), ("over_6m", "Over 6 months")],
    "loan_status": [("none", "None"), ("small", "Small (under 20%)"),
                    ("moderate", "Moderate (20-40%)"), ("heavy", "Heavy (over 40%)")],
    "financial_goal": [("long_term_wealth", "Build long-term wealth"), ("retirement", "Retirement"),
                       ("house_or_car", "Buy a house or car"),
                       ("child_education", "Child's education"),
                       ("short_term_savings", "Short-term savings")],
    "investment_duration": [("under_1", "Under 1 year"), ("1_3", "1-3 years"),
                            ("3_5", "3-5 years"), ("5_10", "5-10 years"), ("over_10", "10+ years")],
    "market_reaction": [("sell_all", "Sell everything"), ("sell_some", "Sell some"),
                        ("hold", "Hold and wait"), ("buy_more", "Buy more")],
    "acceptable_loss": [(5, "5%"), (10, "10%"), (20, "20%"), (30, "30% or more")],
    "investment_experience": [("never", "Never"), ("fd_only", "FD or savings only"),
                              ("mutual_funds_gold", "Mutual funds or gold"), ("stocks", "Stocks")],
}

EXPERIENCE_SUMMARY_LABEL = {"never": "Never invested", "fd_only": "FD or savings only",
                            "mutual_funds_gold": "Mutual funds or gold", "stocks": "Stocks"}
ATTITUDE_LABEL = {"low": "Low", "moderate": "Moderate", "high": "High"}

# ---- Scoring tables (initial heuristic weights, not validated standards) ----
AGE_BANDS = [(25, 5), (35, 4), (45, 3), (60, 2), (80, 1)]  # (max age, score)
EMPLOYMENT = {"salaried": 5, "self_employed": 4, "student": 2, "retired": 1}
DEPENDENTS = {0: 5, 1: 4, 2: 3, 3: 2, 4: 1}  # 4 means "4 or more"
INCOME = {"under_25k": 1, "25k_50k": 3, "50k_1l": 5, "1l_2l": 8, "above_2l": 10}
EMERGENCY_FUND = {"none": 0, "under_3m": 3, "3_6m": 7, "over_6m": 10}
LOANS = {"none": 10, "small": 7, "moderate": 4, "heavy": 1}
GOAL = {"long_term_wealth": 5, "retirement": 4, "house_or_car": 3,
        "child_education": 4, "short_term_savings": 1}
DURATION = {"under_1": 1, "1_3": 3, "3_5": 5, "5_10": 8, "over_10": 10}
MARKET_REACTION = {"sell_all": 0, "sell_some": 5, "hold": 13, "buy_more": 20}
ACCEPTABLE_LOSS = {5: 2, 10: 6, 20: 11, 30: 15}
EXPERIENCE = {"never": 0, "fd_only": 1, "mutual_funds_gold": 3, "stocks": 5}

MAX_SCORES = {
    "age": 5, "employment": 5, "dependents": 5, "income": 10, "emergency_fund": 10,
    "loans": 10, "goal": 5, "duration": 10, "market_reaction": 20,
    "acceptable_loss": 15, "experience": 5,
}  # sums to 100

# Income range midpoint (Rs per month), only for the budget-to-income ratio
INCOME_MIDPOINT = {"under_25k": 15_000, "25k_50k": 37_500, "50k_1l": 75_000,
                   "1l_2l": 150_000, "above_2l": 250_000}

# (code, maximum category, reason shown to the user, condition(answers, ratio))
CAP_RULES = [
    ("sell_all_reaction", "low",
     "You said you would sell everything if your investments fell sharply.",
     lambda a, r: a["market_reaction"] == "sell_all"),
    ("max_loss_5_pct", "low",
     "You can accept a loss of only about 5% in a bad year.",
     lambda a, r: a["acceptable_loss"] == 5),
    ("horizon_under_1_year", "low",
     "You need the money in under a year.",
     lambda a, r: a["investment_duration"] == "under_1"),
    ("goal_short_term", "low",
     "Your goal is short-term savings.",
     lambda a, r: a["financial_goal"] == "short_term_savings"),
    ("horizon_1_3_years", "medium",
     "You need the money within 1 to 3 years.",
     lambda a, r: a["investment_duration"] == "1_3"),
    ("no_emergency_fund", "medium",
     "You reported having no emergency fund.",
     lambda a, r: a["emergency_fund"] == "none"),
    ("heavy_debt", "medium",
     "Your loan or EMI burden is heavy.",
     lambda a, r: a["loan_status"] == "heavy"),
    ("budget_over_half_income", "medium",
     "The amount you want to invest is more than half of your yearly income.",
     lambda a, r: r > BUDGET_TO_INCOME_CAP),
]


def option_label(field: str, code) -> str:
    return dict(OPTIONS[field])[code]


def _age_score(age: int) -> int:
    for max_age, score in AGE_BANDS:
        if age <= max_age:
            return score
    return AGE_BANDS[-1][1]


def _category_from_score(score: float) -> str:
    if score <= LOW_MAX:
        return "low"
    if score <= MEDIUM_MAX:
        return "medium"
    return "high"


def assess(a: dict) -> dict:
    """a = questionnaire answers. Returns the full risk assessment (no explanation)."""
    breakdown = {
        "age": _age_score(a["age"]),
        "employment": EMPLOYMENT[a["employment_type"]],
        "dependents": DEPENDENTS[min(a["dependents"], 4)],
        "income": INCOME[a["monthly_income"]],
        "emergency_fund": EMERGENCY_FUND[a["emergency_fund"]],
        "loans": LOANS[a["loan_status"]],
        "goal": GOAL[a["financial_goal"]],
        "duration": DURATION[a["investment_duration"]],
        "market_reaction": MARKET_REACTION[a["market_reaction"]],
        "acceptable_loss": ACCEPTABLE_LOSS[a["acceptable_loss"]],
        "experience": EXPERIENCE[a["investment_experience"]],
    }

    # Q10 vs Q11 contradiction: use the more cautious of the two
    flags = []
    r_max, l_max = MAX_SCORES["market_reaction"], MAX_SCORES["acceptable_loss"]
    r_frac = breakdown["market_reaction"] / r_max
    l_frac = breakdown["acceptable_loss"] / l_max
    if abs(r_frac - l_frac) > CONTRADICTION_GAP:
        low = min(r_frac, l_frac)
        breakdown["market_reaction"] = round(low * r_max, 1)
        breakdown["acceptable_loss"] = round(low * l_max, 1)
        flags.append({
            "code": "inconsistent_risk_answers",
            "message": ("Your answers about market falls and acceptable loss point in "
                        "different directions, so the more cautious one was used."),
        })

    score_raw = round(sum(breakdown.values()), 1)
    if score_raw == int(score_raw):
        score_raw = int(score_raw)
    score_category = _category_from_score(score_raw)

    ratio = a["investment_budget"] / (INCOME_MIDPOINT[a["monthly_income"]] * 12)

    # Only caps that actually lower the category are reported
    score_idx = CATEGORIES.index(score_category)
    binding = [(code, cat, reason) for code, cat, reason, cond in CAP_RULES
               if cond(a, ratio) and CATEGORIES.index(cat) < score_idx]
    final_idx = min([CATEGORIES.index(cat) for _, cat, _ in binding] + [score_idx])
    risk_category = CATEGORIES[final_idx]

    # Risk attitude = average of the Q10 and Q11 scores as a fraction of their maximum
    attitude_frac = (breakdown["market_reaction"] / r_max + breakdown["acceptable_loss"] / l_max) / 2
    attitude = "high" if attitude_frac >= 0.7 else "moderate" if attitude_frac >= 0.4 else "low"

    return {
        "scoring_version": SCORING_VERSION,
        "score_raw": score_raw,
        "score_category": score_category,
        "score_category_label": CATEGORY_LABEL[score_category],
        "risk_category": risk_category,
        "risk_category_label": CATEGORY_LABEL[risk_category],
        "caps_applied": [{"code": c, "maximum_category": cat, "reason": why}
                         for c, cat, why in binding],
        "flags": flags,
        "investment_budget_inr": a["investment_budget"],
        "budget_to_annual_income_ratio": round(ratio, 3),
        "profile_summary": {
            "investment_horizon": {
                "code": a["investment_duration"],
                "label": option_label("investment_duration", a["investment_duration"])},
            "investment_experience": {
                "code": a["investment_experience"],
                "label": EXPERIENCE_SUMMARY_LABEL[a["investment_experience"]]},
            "risk_attitude": {"code": attitude, "label": ATTITUDE_LABEL[attitude]},
        },
        "breakdown": breakdown,
        "max_equity_pct": MAX_EQUITY_PCT[risk_category],
    }