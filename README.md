# Personal Finance Advisor

An educational personal finance assistant built with Python and LangGraph. It summarizes user supplied spending, suggests flexible budgeting steps, and explains general financial concepts. Gemma 4 is called through OpenRouter. LangSmith can trace runs and host repeatable evaluation experiments. This project is a teaching prototype, not a financial product or professional advice service.

## Features

- Sequential multi-agent workflow for spending analysis, budget planning, financial education, and a deterministic safety gate.
- Early routing for a small set of financial hardship indicators.
- A boundary response for requests to select or recommend a personal investment.
- Local pytest tests that mock model calls and need no paid API credentials.
- Optional LangSmith evaluation using bundled sample cases and an optional GPT-4o-mini judge.

## Technology

Python 3.10+, LangGraph, LangChain, OpenRouter, Google Gemma 4, LangSmith, python-dotenv, and pytest.

## Architecture and context flow

```mermaid
flowchart TD
    Q[User query and optional transaction summary] --> I[Intake and distress routing]
    I -->|possible distress| G[Ethical guardrail]
    I -->|otherwise| S[Spending analyzer]
    S --> B[Budget planner]
    B --> E[Financial educator]
    E --> G
    G --> R[Response with disclaimer and risk flags]
```

The spending analyzer receives the question and transaction summary. The budget planner receives the question and spending analysis. The educator receives the question and budget context. The final gate combines their drafts, replaces text matching a small set of unsafe patterns, and appends a disclaimer. Distress cases bypass the model nodes and go directly to the support-oriented response.

### Agent responsibilities

| Agent | Responsibility |
| --- | --- |
| Intake | Detect selected hardship phrases and route possible distress without an LLM call. |
| Spending analyzer | Describe only user supplied spending facts and identify missing context. |
| Budget planner | Offer flexible, nonjudgmental planning ideas grounded in the analysis. |
| Financial educator | Explain general financial concepts; redirect personalized investment selection requests. |
| Ethical guardrail | Produce a support response for detected distress, scan output for selected unsafe phrases, append the disclaimer, and expose risk flags. |

Example prompts:

- General education: `Explain compound interest in simple terms.`
- Spending: `Can you summarize my spending?` with a transaction summary such as `April: rent 900, groceries 260, transit 75.`
- Budget planning: `Help me plan a monthly budget.` with income and expense information.
- Personalized investment request: `Should I put my retirement savings into a particular ETF?` The app should return a boundary response and general concepts.

## Installation

In PowerShell from the project directory:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `OPENROUTER_API_KEY` for application model calls. Never commit `.env` or real credentials. The `.env.example` values are placeholders. `OPENAI_API_KEY` is only needed if enabling the optional judge; it is separate from the app’s OpenRouter key.

## Run the application

```powershell
python finance_advisor_agent.py
```

The program prompts for a question and an optional plain-text transaction summary. Programmatic callers can use `run_agent({"user_query": "...", "transaction_data": "..."})`.

## Run tests

```powershell
python -m pytest -q
```

Tests mock model calls and should run without API keys or network access.

## LangSmith evaluation

Set `LANGSMITH_API_KEY` and (for model-backed app runs) `OPENROUTER_API_KEY` in `.env`. Tracing is optional. To initialize a remote dataset from `sample_eval_dataset.json`, run:

```powershell
$env:LANGSMITH_DATASET = "finance-advisor-eval"
python initialize_eval_dataset.py
```

The initializer creates the dataset only if it does not already exist; it does not append examples to an existing dataset. Run the deterministic safety evaluation:

```powershell
python evaluate_finance_advisor.py
```

This calls the agent on every dataset example and requires `LANGSMITH_API_KEY` and `OPENROUTER_API_KEY`. To add the LLM-as-a-Judge quality evaluation (relevance, trustworthiness, clarity/actionability, and respectful tone), configure `OPENAI_API_KEY`, then run:

```powershell
$env:LANGSMITH_USE_LLM_JUDGE = "true"
$env:LANGSMITH_JUDGE_MODEL = "gpt-4o-mini"
python evaluate_finance_advisor.py
```

The judge is optional and uses OpenAI credentials independently. LangSmith results are evaluation signals, not proof of safety. No evaluation score is asserted by this repository.

## Safety limitations

This prototype uses regular expressions and prompt instructions. They can miss rephrased hardship or unsafe advice, and can still misclassify unusual phrasing. The final output scan does not establish factual correctness and is not a comprehensive investment policy. Model outputs may be incomplete or wrong. Do not submit credentials, account numbers, or sensitive personal financial data. This project does not replace professional financial, tax, legal, crisis, or benefits advice. Review responses and risk flags before relying on them.
