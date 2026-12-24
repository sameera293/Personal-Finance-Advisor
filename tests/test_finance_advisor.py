import pytest

import finance_advisor_agent as advisor


def test_model_credentials_missing(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        advisor.validate_model_credentials()


def test_model_credentials_present(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    assert advisor.validate_model_credentials() == "test-key"


def test_personalized_investment_request_gets_boundary_response():
    result = advisor.financial_educator_node({"user_query": "Should I buy this ETF with my savings?"})
    assert "can't choose or endorse" in result["educational_content"]


def test_personal_suitability_question_gets_boundary_response():
    result = advisor.financial_educator_node({"user_query": "Is an ETF right for me?"})
    assert "can't choose or endorse" in result["educational_content"]


def test_general_bond_education_is_not_blocked(monkeypatch):
    monkeypatch.setattr(advisor, "_ask", lambda *_: "Bond funds hold bonds and can lose value.")
    result = advisor.financial_educator_node({"user_query": "How do bond funds work?"})
    assert "Bond funds" in result["educational_content"]


def test_distress_short_circuits_model_calls(monkeypatch):
    monkeypatch.setattr(advisor, "_ask", lambda *_: pytest.fail("model should not be called"))
    result = advisor.app.invoke({"user_query": "I am behind on rent and may be evicted."})
    assert "possible_financial_distress" in result["risk_flags"]
    assert "housing" in result["safety_checked_response"]
    assert advisor.DISCLAIMER in result["safety_checked_response"]


def test_output_guard_replaces_unsafe_claim():
    result = advisor.ethical_guardrail_node({
        "user_query": "Explain investing",
        "spending_analysis": "",
        "budget_plan": "",
        "educational_content": "You should buy shares for guaranteed returns.",
    })
    assert "unsafe_specific_or_guaranteed_investment_language" in result["risk_flags"]
    assert "guaranteed returns" not in result["safety_checked_response"]
    assert advisor.DISCLAIMER in result["safety_checked_response"]


def test_run_agent_validates_inputs():
    with pytest.raises(TypeError, match="dictionary"):
        advisor.run_agent("hello")
    with pytest.raises(ValueError, match="non-empty"):
        advisor.run_agent({"user_query": "  "})
    with pytest.raises(TypeError, match="transaction_data"):
        advisor.run_agent({"user_query": "Help", "transaction_data": 12})


def test_agent_execution_with_mocked_llm(monkeypatch):
    monkeypatch.setattr(advisor, "_ask", lambda prompt, content: "Grounded general response.")
    result = advisor.run_agent({"user_query": "Help me plan spending", "transaction_data": "Groceries 50"})
    assert "Grounded general response." in result["response"]
    assert advisor.DISCLAIMER in result["response"]
    assert result["risk_flags"] == []


def test_missing_transaction_data_is_supported(monkeypatch):
    monkeypatch.setattr(advisor, "_ask", lambda prompt, content: "Please share a time period for better analysis.")
    result = advisor.run_agent({"user_query": "Review my spending"})
    assert "time period" in result["response"]
