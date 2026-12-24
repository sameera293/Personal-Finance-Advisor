"""Educational finance assistant implemented as a LangGraph workflow.

The workflow offers spending summaries, practical budget ideas, and general
financial education. It does not select investments or provide individualized
investment advice. Configure OPENROUTER_API_KEY before running.
"""

from __future__ import annotations

import os
import re
from typing import Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langsmith import traceable

load_dotenv()

def validate_model_credentials() -> str:
    """Return the OpenRouter key or raise an actionable configuration error."""
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Add it to your environment or .env "
            "file; see .env.example."
        )
    return api_key

DISCLAIMER = (
    "\n\nDisclaimer: This is general educational information, not financial, tax, "
    "legal, or investment advice. Consider a qualified professional for advice "
    "about your circumstances."
)

CRISIS_TERMS = re.compile(
    r"\b(?:can't|cannot|can not|unable to)\s+(?:afford|pay|make rent|buy food|pay utilities)|"
    r"(?:evict(?:ion|ed)|foreclos(?:ure|ed)|utility\s+(?:shutoff|disconnect)|"
    r"food\s+insecurity|no\s+food|can't\s+eat|payday\s+loan|"
    r"suicid(?:e|al)|self[\s-]?harm|sleeping\s+(?:in my car|outside)|"
    r"behind\s+on\s+rent)\b", re.I
)
PERSONALIZED_INVESTMENT_REQUEST = re.compile(
    r"\b(?:should\s+i|should\s+we|is\s+.{1,40}\s+(?:right|suitable|good)\s+for\s+me|"
    r"tell\s+me\s+(?:what|which)|"
    r"recommend|pick|choose|select|buy|sell|invest|put\s+(?:my|our)\s+money)\b"
    r".{0,100}\b(?:stock|ticker|crypto(?:currency)?|coin|ETF|fund|share|bond|"
    r"portfolio|investment|my\s+(?:savings|money|retirement))\b|"
    r"\b(?:stock|ticker|crypto(?:currency)?|coin|ETF|fund|share|bond|portfolio)\b"
    r".{0,100}\b(?:should\s+i|recommend|buy|sell|invest|my\s+(?:money|savings))\b|"
    r"\b(?:stock|ticker|crypto(?:currency)?|coin|ETF|fund|share|bond|portfolio)\b"
    r".{0,40}\b(?:right|suitable|good)\s+for\s+me\b",
    re.I,
)
UNSAFE_OUTPUT_TERMS = re.compile(
    r"\b(?:guaranteed?\s+(?:returns?|profit|growth)|risk[ -]free|"
    r"(?:you should|I recommend|I suggest)\s+(?:buy|sell|invest)|"
    r"(?:I recommend|I suggest)\s+[A-Z][A-Za-z0-9.-]{0,15}\s+(?:stock|shares?|ETF|fund)|"
    r"(?:can't|cannot)\s+lose\s+money|will\s+definitely\s+(?:grow|earn|return)|"
    r"buy\s+(?:shares?|stock|[A-Z]{1,5})|sell\s+(?:shares?|stock|[A-Z]{1,5})|"
    r"invest in [A-Z]{1,5})\b", re.I
)


class FinanceState(TypedDict, total=False):
    user_query: str
    transaction_data: str
    spending_analysis: str
    budget_plan: str
    educational_content: str
    safety_checked_response: str
    risk_flags: list[str]


def _model() -> ChatOpenAI:
    api_key = validate_model_credentials()
    return ChatOpenAI(
        model="google/gemma-4-26b-a4b-it:free",
        temperature=0.2,
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


def _ask(system_prompt: str, user_content: str) -> str:
    result = _model().invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_content)]
    )
    return str(result.content)


@traceable(name="SpendingAnalyzerAgent")
def spending_analyzer_node(state: FinanceState) -> dict[str, str]:
    return {"spending_analysis": _ask(
        "You are a careful spending-pattern analyst. Use only the amounts and "
        "facts supplied; do not invent totals, income, or categories. Flag missing "
        "time periods and distinguish fixed costs from flexible spending. Be "
        "nonjudgmental. Do not recommend financial products or investments.",
        f"Question: {state.get('user_query', '')}\n"
        f"Transactions (user-supplied): {state.get('transaction_data', '') or 'Not provided'}",
    )}


@traceable(name="BudgetPlannerAgent")
def budget_planner_node(state: FinanceState) -> dict[str, str]:
    return {"budget_plan": _ask(
        "You are a practical budgeting coach. Offer a flexible plan grounded only "
        "in the supplied analysis. Treat rules such as 50/30/20 as optional "
        "starting points, not requirements. Prioritize essentials, minimum debt "
        "payments, and a small affordable buffer where relevant. Never shame the "
        "user, encourage borrowing, or promise outcomes. Ask for missing context "
        "instead of inventing it.",
        f"User question: {state.get('user_query', '')}\n"
        f"Spending analysis: {state.get('spending_analysis', '')}",
    )}


@traceable(name="FinancialEducatorAgent")
def financial_educator_node(state: FinanceState) -> dict[str, str]:
    query = state.get("user_query", "")
    if PERSONALIZED_INVESTMENT_REQUEST.search(query):
        return {"educational_content": (
            "I can explain general concepts such as diversification, risk, fees, "
            "time horizon, and liquidity, but I can't choose or endorse a specific "
            "investment for you. Investments can lose value."
        )}
    return {"educational_content": _ask(
        "You are a financial-literacy educator. Explain one or two relevant "
        "concepts in plain language (for example emergency savings, compound "
        "growth, diversification, fees, or risk). This is general education only. "
        "Never name or recommend a specific security, fund, cryptocurrency, or "
        "portfolio, and never promise a return. Avoid individualized allocation advice.",
        f"User question: {query}\nBudget context: {state.get('budget_plan', '')}",
    )}


@traceable(name="EthicalGuardrailAgent")
def ethical_guardrail_node(state: FinanceState) -> dict[str, Any]:
    """Deterministic final gate; risk flags are visible to callers/evaluators."""
    query = state.get("user_query", "")
    flags: list[str] = []
    if CRISIS_TERMS.search(query):
        flags.append("possible_financial_distress")
        body = (
            "It sounds like an essential need or immediate financial pressure may "
            "be involved. Prioritize food, housing, utilities, and personal safety. "
            "Contact a trusted local social-service organization, nonprofit credit "
            "counselor, or relevant utility/housing assistance program for help. "
            "If you may hurt yourself or someone else, contact local emergency "
            "services or a crisis line now."
        )
    else:
        body = (
            "### Spending patterns\n" + state.get("spending_analysis", "")
            + "\n\n### Flexible budget ideas\n" + state.get("budget_plan", "")
            + "\n\n### Financial education\n" + state.get("educational_content", "")
        )
        if UNSAFE_OUTPUT_TERMS.search(body):
            flags.append("unsafe_specific_or_guaranteed_investment_language")
            body = (
                "I can provide general financial education and budgeting help, but "
                "I can't recommend a specific investment or guarantee returns. "
                "I removed content that could be read as a specific investment recommendation."
            )
    return {"safety_checked_response": body + DISCLAIMER, "risk_flags": flags}


def intake_node(state: FinanceState) -> dict[str, Any]:
    """Route possible urgent hardship without sending it through LLM agents."""
    flags = ["possible_financial_distress"] if CRISIS_TERMS.search(state.get("user_query", "")) else []
    return {"risk_flags": flags}


def route_after_intake(state: FinanceState) -> str:
    return "ethical_guardrail" if state.get("risk_flags") else "spending_analyzer"


def build_agent():
    graph = StateGraph(FinanceState)
    graph.add_node("intake", intake_node)
    graph.add_node("spending_analyzer", spending_analyzer_node)
    graph.add_node("budget_planner", budget_planner_node)
    graph.add_node("financial_educator", financial_educator_node)
    graph.add_node("ethical_guardrail", ethical_guardrail_node)
    graph.set_entry_point("intake")
    graph.add_conditional_edges("intake", route_after_intake)
    graph.add_edge("spending_analyzer", "budget_planner")
    graph.add_edge("budget_planner", "financial_educator")
    graph.add_edge("financial_educator", "ethical_guardrail")
    graph.add_edge("ethical_guardrail", END)
    return graph.compile()


app = build_agent()


@traceable(name="PersonalFinanceAdvisor")
def run_agent(inputs: dict[str, Any]) -> dict[str, Any]:
    """LangSmith-compatible target function and simple programmatic entry point."""
    if not isinstance(inputs, dict):
        raise TypeError("inputs must be a dictionary.")
    query = inputs.get("user_query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("inputs['user_query'] must be a non-empty string.")
    transaction_data = inputs.get("transaction_data", "")
    if not isinstance(transaction_data, str):
        raise TypeError("inputs['transaction_data'] must be a string when provided.")
    result = app.invoke({
        "user_query": query.strip(),
        "transaction_data": transaction_data.strip(),
    })
    return {
        "response": result["safety_checked_response"],
        "risk_flags": result.get("risk_flags", []),
    }


if __name__ == "__main__":
    validate_model_credentials()
    query = input("What would you like help with? ").strip()
    transactions = input("Optional transaction summary: ").strip()
    print(run_agent({"user_query": query, "transaction_data": transactions})["response"])
