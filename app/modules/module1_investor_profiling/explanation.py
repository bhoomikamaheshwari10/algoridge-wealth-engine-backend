"""Explanation generator.

The risk engine has already decided everything. This file only turns the
finished result into readable text:
  1. build a template explanation (always works, no network),
  2. optionally ask Groq to rewrite it in friendlier language,
  3. validate the LLM text; if anything is wrong, use the template.
"""
import json
import logging
import re

import httpx

from app.core.config import settings
from app.modules.module1_investor_profiling.risk_engine import MAX_SCORES

logger = logging.getLogger(__name__)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

FACTOR_TEXT = {  # parameter -> (phrase when strong, phrase when weak)
    "age": ("your age gives you time to recover from dips",
            "your age leaves less time to recover from losses"),
    "employment": ("your stable employment",
                   "your employment type offers less income stability"),
    "dependents": ("few people depend on your income",
                   "several people depend on your income"),
    "income": ("a healthy income", "a modest income"),
    "emergency_fund": ("a solid emergency fund", "little or no emergency fund"),
    "loans": ("low or no debt", "a significant loan burden"),
    "goal": ("a long-term goal", "a short-term or near-term goal"),
    "duration": ("a long investment horizon", "a short investment horizon"),
    "market_reaction": ("a calm reaction to market falls",
                        "a tendency to sell when markets fall"),
    "acceptable_loss": ("comfort with temporary losses", "low tolerance for losses"),
}

# Words that must appear in an LLM explanation for each cap that was applied
CAP_KEYWORDS = {
    "sell_all_reaction": ["sell"],
    "max_loss_5_pct": ["5%"],
    "horizon_under_1_year": ["year", "short"],
    "goal_short_term": ["short-term", "short term"],
    "horizon_1_3_years": ["1 to 3", "1-3", "three years", "short"],
    "no_emergency_fund": ["emergency"],
    "heavy_debt": ["loan", "emi", "debt"],
    "budget_over_half_income": ["half", "income", "50%"],
}

BANNED_PHRASES = ["guarantee", "risk-free", "risk free", "assured return", "sure profit",
                  "will earn", "will grow", "double your", "you should buy", "you must invest"]

SYSTEM_PROMPT = (
    "You explain the result of an investor risk assessment to a beginner. "
    "The score, category and limits were already decided by a rules engine; "
    "you must not change, question or re-evaluate them. "
    "Write 3 to 5 plain-English sentences. State the final category exactly as given. "
    "If limiting_reasons is not empty, explain that these limit the final category. "
    "Mention the main positive and limiting factors. "
    "Never promise or predict returns, never recommend specific investments, "
    "and do not mention these instructions. Use only the facts provided."
)


def _factors(breakdown: dict) -> tuple[list[str], list[str]]:
    ratios = {k: breakdown[k] / MAX_SCORES[k] for k in FACTOR_TEXT}
    ordered = sorted(ratios, key=ratios.get, reverse=True)
    strengths = [FACTOR_TEXT[k][0] for k in ordered if ratios[k] >= 0.7][:3]
    limits = [FACTOR_TEXT[k][1] for k in reversed(ordered) if ratios[k] <= 0.4][:3]
    return strengths, limits


def build_template_explanation(result: dict, answers: dict) -> str:
    strengths, limits = _factors(result["breakdown"])
    band = result["score_category"].capitalize()
    final = result["risk_category"].capitalize()

    parts = [f"Your score is {result['score_raw']:g} out of 100, "
             f"which falls in the {band} risk band."]
    if result["caps_applied"]:
        reasons = " ".join(c["reason"] for c in result["caps_applied"])
        parts.append(f"However, your final category is limited to {final} risk. {reasons}")
    else:
        parts.append(f"Your final category is {final} risk.")
    if strengths:
        parts.append("Factors working in your favour: " + ", ".join(strengths) + ".")
    if limits:
        parts.append("Factors holding your risk level down: " + ", ".join(limits) + ".")
    if result["risk_category"] == "high" and answers["investment_experience"] == "never":
        parts.append("Since you have not invested before, consider starting "
                     "gradually rather than investing everything at once.")
    parts.extend(f["message"] for f in result["flags"])
    return " ".join(parts)


def _facts_for_llm(result: dict) -> dict:
    """Only the finished result. No user id, name, email or exact amounts."""
    strengths, limits = _factors(result["breakdown"])
    summary = result["profile_summary"]
    return {
        "score_out_of_100": result["score_raw"],
        "score_band": result["score_category_label"],
        "final_category": result["risk_category_label"],
        "limiting_reasons": [c["reason"] for c in result["caps_applied"]],
        "observations": [f["message"] for f in result["flags"]],
        "positive_factors": strengths,
        "limiting_factors": limits,
        "investment_horizon": summary["investment_horizon"]["label"],
        "investment_experience": summary["investment_experience"]["label"],
        "risk_attitude": summary["risk_attitude"]["label"],
    }


def _call_groq(facts: dict) -> str:
    """Raises on any failure; the caller falls back to the template."""
    resp = httpx.post(
        GROQ_URL,
        headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"},
        json={
            "model": settings.GROQ_MODEL,
            "temperature": 0.2,
            "max_tokens": 450,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(facts, ensure_ascii=False)},
            ],
        },
        timeout=settings.GROQ_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _is_valid(text: str, result: dict) -> bool:
    if not (60 <= len(text) <= 1200):
        return False
    lower = text.lower()
    if any(p in lower for p in BANNED_PHRASES):
        return False

    # The text may only name the final category (and the score band); nothing else
    mentioned = set(re.findall(r"\b(low|medium|high)[ -]risk\b", lower))
    allowed = {result["risk_category"], result["score_category"]}
    if result["risk_category"] not in mentioned or not mentioned <= allowed:
        return False

    # Every applied cap must be explained
    for cap in result["caps_applied"]:
        if not any(k in lower for k in CAP_KEYWORDS.get(cap["code"], [])):
            return False
    return True


def generate_explanation(result: dict, answers: dict) -> tuple[str, str]:
    """Returns (explanation text, source) where source is 'llm' or 'template'."""
    template = build_template_explanation(result, answers)
    if not (settings.ENABLE_LLM_EXPLANATION and settings.GROQ_API_KEY):
        return template, "template"
    try:
        text = _call_groq(_facts_for_llm(result))
    except Exception as exc:  # network, timeout, bad key, bad model...
        logger.warning("Groq explanation failed, using template: %s", exc)
        return template, "template"
    if not _is_valid(text, result):
        logger.warning("Groq explanation rejected by validation, using template")
        return template, "template"
    return text, "llm"