# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT05 — Exercise 1: LLM Fundamentals and Kaizen
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Ask questions about a dataset in two ways: with a Delegate, which
#   answers in free text under a cost budget, and with agents whose answers
#   follow a Signature, which lists the fields the answer must have.
#
# TASKS:
#   1. Ask three questions, each with its own Delegate and cost budget
#   2. Write two custom Signatures (InputField/OutputField)
#   3. Run SimpleQAAgent, then BaseAgent with each of your Signatures
#   4. Compare free-text answers with structured answers
#   5. Read the tokens and the rough cost of each question
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import os

from dotenv import load_dotenv

from kaizen import Signature, InputField, OutputField
from kaizen.core.base_agent import BaseAgent, BaseAgentConfig
from kaizen_agents import Delegate
from kaizen_agents.agents.specialized.simple_qa import SimpleQAAgent
from kaizen_agents.delegate import (
    BudgetExhausted,
    ErrorEvent,
    TextDelta,
    TurnComplete,
)

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()

model = os.environ.get("DEFAULT_LLM_MODEL", os.environ.get("OPENAI_PROD_MODEL"))
if not model or not os.environ.get("OPENAI_API_KEY"):
    print("Set OPENAI_API_KEY and DEFAULT_LLM_MODEL in .env to run this exercise")
    raise SystemExit(0)
print(f"LLM Model: {model}")


# ── Data Loading ──────────────────────────────────────────────────────

loader = ASCENTDataLoader()
customers = loader.load("ascent04", "ecommerce_customers.parquet")

# Prepare a text summary of the data for the agents
data_summary = f"""
E-commerce Customer Dataset:
- {customers.height:,} customers
- Columns: {', '.join(customers.columns)}
- Revenue range: ${customers['total_revenue'].min():.0f} - ${customers['total_revenue'].max():.0f}
- Average orders: {customers['order_count'].mean():.1f}
"""

print(f"=== Data Context ===")
print(data_summary)


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Delegate with cost budget
# ══════════════════════════════════════════════════════════════════════


async def delegate_analysis():
    """Use Delegate for autonomous data analysis Q&A."""

    questions = [
        "Based on this customer data, what are the top 3 customer segments you'd recommend for targeted marketing?",
        "What metrics should we track to predict customer churn from this dataset?",
        "If we wanted to build a recommendation system, which features would be most important?",
    ]

    print(f"\n=== Delegate Analysis (budget: $2.00 per question) ===")
    results = []
    for i, question in enumerate(questions):
        prompt = f"{data_summary}\n\nQuestion: {question}"
        print(f"\nQ{i+1}: {question}")

        # A new Delegate for each question. One Delegate for all three would
        # remember the earlier questions and count their tokens again.
        delegate = Delegate(
            model=model,
            budget_usd=2.0,  # Set a budget for every Delegate in this module
        )

        response_text = ""
        usage = {}
        async for event in delegate.run(prompt):
            # A Delegate reports a failure as an event and does not raise it.
            # Without this check, a failure would look like an empty answer.
            if isinstance(event, (ErrorEvent, BudgetExhausted)):
                raise RuntimeError(f"The Delegate stopped: {event}")
            # TextDelta events carry the answer piece by piece. The last event
            # (TurnComplete) repeats the whole answer, so do not add it again.
            if isinstance(event, TextDelta):
                response_text += event.text
            elif isinstance(event, TurnComplete):
                usage = event.usage

        print(f"A{i+1}: {response_text[:300]}...")
        results.append(
            {
                "question": question,
                "answer": response_text,
                "usage": usage,
                "cost": delegate.consumed_usd,
            }
        )

    return results


delegate_results = asyncio.run(delegate_analysis())


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Custom Signature for structured output
# ══════════════════════════════════════════════════════════════════════


class CustomerSegmentAnalysis(Signature):
    """Analyse customer data and return structured segment recommendations."""

    data_context: str = InputField(description="Summary of the customer dataset")
    question: str = InputField(description="Analysis question to answer")

    segments: list[str] = OutputField(
        description="List of recommended customer segments"
    )
    reasoning: str = OutputField(
        description="Step-by-step reasoning for the segmentation"
    )
    confidence: float = OutputField(
        description="Confidence score 0-1 for the recommendation"
    )
    next_steps: list[str] = OutputField(description="Recommended next actions")


class ChurnPrediction(Signature):
    """Predict churn risk factors from customer data context."""

    data_context: str = InputField(description="Summary of the customer dataset")

    risk_factors: list[str] = OutputField(description="Top churn risk factors")
    key_metrics: list[str] = OutputField(
        description="Metrics to track for churn prediction"
    )
    model_recommendation: str = OutputField(description="Recommended ML approach")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Agents with a Signature
# ══════════════════════════════════════════════════════════════════════


# These agents read their fields from JSON, so tell the model to answer in JSON.
# Without this setting, this version of Kaizen offers the model extra tools, and
# the model may call a tool instead of answering.
JSON_ANSWER = {"type": "json_object"}


def check(result: dict) -> dict:
    """Stop when an agent failed: it returns its error in the result and does not raise it."""
    if "error" in result:
        raise RuntimeError(f"The agent failed: {result['error']}")
    return result


def structured_analysis():
    """Run one agent with a built-in Signature and two with your own."""

    question = (
        "What customer segments should we target for a premium loyalty programme?"
    )

    # SimpleQAAgent has its own fixed Signature: question and context in;
    # answer, confidence and reasoning out.
    qa_agent = SimpleQAAgent(model=model, provider_config=JSON_ANSWER)
    qa_result = check(qa_agent.run(question=question, context=data_summary))

    print(f"\n=== SimpleQAAgent (built-in Signature) ===")
    for key, value in qa_result.items():
        print(f"  {key}: {str(value)[:200]}")

    # A BaseAgent answers with the fields of the Signature you give it.
    config = BaseAgentConfig(
        llm_provider="openai", model=model, response_format=JSON_ANSWER
    )

    segment_agent = BaseAgent(config=config, signature=CustomerSegmentAnalysis())
    segment_result = check(
        segment_agent.run(data_context=data_summary, question=question)
    )

    print(f"\n=== Structured Segment Analysis (your Signature) ===")
    for key, value in segment_result.items():
        print(f"  {key}: {str(value)[:200]}")

    churn_agent = BaseAgent(config=config, signature=ChurnPrediction())
    churn_result = check(churn_agent.run(data_context=data_summary))

    print(f"\n=== Structured Churn Analysis (your Signature) ===")
    for key, value in churn_result.items():
        print(f"  {key}: {str(value)[:200]}")

    return qa_result, segment_result, churn_result


qa_result, segment_result, churn_result = structured_analysis()


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Compare outputs
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== Free Text vs Signature ===")
print(f"Delegate: free text. Flexible, but code cannot rely on its structure")
print(f"Signature agents: a dictionary. The Signature asks the model for named fields")
print(f"  Fields asked for:   {sorted(CustomerSegmentAnalysis().output_fields)}")
print(f"  Fields received:    {sorted(segment_result)}")
print(f"  When a field is missing, the agent returns an error, and check() stops the program.")
print(f"  Nothing checks the types: confidence could be text, so check it before you use it.")
print(f"\nWhen to use each:")
print(f"  Delegate: exploratory analysis, open-ended questions")
print(f"  Signature agents: programs that need the answer in named fields")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Cost tracking
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== LLM Cost Governance ===")
for i, result in enumerate(delegate_results):
    usage = result["usage"]
    print(
        f"Q{i+1}: {usage['prompt_tokens']:,} tokens in, "
        f"{usage['completion_tokens']:,} tokens out, about ${result['cost']:.4f}"
    )
print(f"Total: about ${sum(r['cost'] for r in delegate_results):.4f}")
print(f"The token counts are what the provider reported. The dollars are a rough estimate:")
print(f"the Delegate guesses a price from the first letters of the model name, so a small")
print(f"model may be counted at the price of a large one. For the real cost, multiply the")
print(f"tokens by the prices of {model} on your provider's website.")
print(f"\nA Delegate adds the cost after each run() and refuses the next run once its budget is")
print(f"used up. It cannot stop one long run halfway, so also limit max_turns when it has tools.")
print(f"SimpleQAAgent and BaseAgent do not take budget_usd, so nothing caps them here.")
print(f"\nIn production:")
print(f"  1. Set budget_usd per agent based on expected task complexity")
print(f"  2. Monitor actual spend vs budget")
print(f"  3. Alert if spend approaches limit")
print(f"  4. Module 6: PACT GovernanceEngine formalises cost envelopes")

print("\n✓ Exercise 1 complete — Delegate with a budget, and agents with a Signature")
