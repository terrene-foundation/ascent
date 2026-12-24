# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT05 — Exercise 2: Chain-of-Thought Reasoning
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Use a ChainOfThoughtAgent (CoT) that reasons step by step about
#   customer clusters like those in Module 4. Compare it with a direct answer.
#
# TASKS:
#   1. Ask a ChainOfThoughtAgent three questions about the clusters
#   2. Ask a Delegate the first question again, without step-by-step reasoning
#   3. Compare the two answers
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import os

from dotenv import load_dotenv

from kaizen_agents import Delegate
from kaizen_agents.agents.specialized.chain_of_thought import ChainOfThoughtAgent
from kaizen_agents.delegate import BudgetExhausted, ErrorEvent, TextDelta

from shared.kailash_helpers import setup_environment

setup_environment()

model = os.environ.get("DEFAULT_LLM_MODEL", os.environ.get("OPENAI_PROD_MODEL"))
if not model or not os.environ.get("OPENAI_API_KEY"):
    print("Set OPENAI_API_KEY and DEFAULT_LLM_MODEL in .env to run this exercise")
    raise SystemExit(0)


# ── The clusters to interpret ────────────────────────────────────────

# These numbers are made up for this exercise. They have the same form as a
# K-means summary from Module 4, but they are not your own Module 4 results.
cluster_summary = """
Clustering Results (K-means, K=4, Silhouette=0.42):

Cluster 0 (n=12,500 — "Casual Browsers"):
  avg_revenue: $45, avg_orders: 1.2, avg_session_duration: 3.5min
  ▼ revenue, ▼ orders, ─ sessions

Cluster 1 (n=8,200 — "Power Shoppers"):
  avg_revenue: $890, avg_orders: 15.3, avg_session_duration: 12.1min
  ▲ revenue, ▲ orders, ▲ sessions

Cluster 2 (n=18,000 — "Window Shoppers"):
  avg_revenue: $120, avg_orders: 3.1, avg_session_duration: 22.5min
  ─ revenue, ─ orders, ▲ sessions (high browse, low buy)

Cluster 3 (n=11,300 — "Bargain Hunters"):
  avg_revenue: $210, avg_orders: 8.7, avg_session_duration: 8.3min
  ─ revenue, ▲ orders (high frequency, low basket)
"""


# ══════════════════════════════════════════════════════════════════════
# TASK 1: ChainOfThoughtAgent
# ══════════════════════════════════════════════════════════════════════


# This agent reads its fields from JSON, so tell the model to answer in JSON.
# Without this setting, this version of Kaizen offers the model extra tools, and
# the model may call a tool instead of answering.
JSON_ANSWER = {"type": "json_object"}


async def cot_analysis():
    cot_agent = ChainOfThoughtAgent(model=model, provider_config=JSON_ANSWER)

    questions = [
        "Why did Cluster 2 form separately from Cluster 0? Both have low revenue.",
        "Which cluster represents the highest ROI opportunity for marketing spend?",
        "If we could only target one cluster for a retention campaign, which one and why?",
    ]

    results = []
    for q in questions:
        result = cot_agent.run(
            problem=q,
            context=cluster_summary,
        )

        # A failed agent returns its error in the result and does not raise it.
        # Without a first step and an answer, this is no step-by-step reasoning.
        if "error" in result or not (result.get("step1") and result.get("final_answer")):
            raise RuntimeError(f"The agent failed: {result}")

        print(f"\n=== Q: {q} ===")
        # The result is a dict: step1 to step5, final_answer and confidence
        for n in range(1, 6):
            print(f"Step {n}: {str(result.get(f'step{n}', ''))[:200]}")
        print(f"Answer: {str(result.get('final_answer', ''))[:300]}")
        print(f"Confidence: {result.get('confidence', 'not given')}")
        results.append(result)

    return results


cot_results = asyncio.run(cot_analysis())


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Compare with direct answering (no CoT)
# ══════════════════════════════════════════════════════════════════════


async def direct_analysis():
    delegate = Delegate(model=model, budget_usd=1.0)

    question = (
        "Why did Cluster 2 form separately from Cluster 0? Both have low revenue."
    )
    prompt = (
        f"{cluster_summary}\n\nAnswer directly (no step-by-step reasoning): {question}"
    )

    direct_answer = ""
    async for event in delegate.run(prompt):
        if isinstance(event, (ErrorEvent, BudgetExhausted)):
            raise RuntimeError(f"The Delegate stopped: {event}")
        if isinstance(event, TextDelta):
            direct_answer += event.text

    print(f"\n=== Direct Answer (no CoT) ===")
    print(direct_answer[:500])

    return direct_answer


direct_answer = asyncio.run(direct_analysis())


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Compare the reasoning
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== CoT vs Direct Comparison ===")
print(f"CoT first step: {str(cot_results[0].get('step1', ''))[:200]}")
print(f"CoT answer:     {str(cot_results[0].get('final_answer', ''))[:200]}")
print(f"Direct answer:  {direct_answer[:200]}")
print()
print("CoT returns named fields: five steps, an answer and a confidence score.")
print("The direct answer is free text.")
print()
print("Why visible steps help:")
print("  1. When the answer is wrong, you can look for the step that went wrong")
print("  2. Other people can check the reasoning before they rely on the answer")
print()
print("Take care: the steps are text from the model. They can sound right and still be")
print("wrong, and the confidence score is the model's own guess, not a measured one.")
print()
print("Module 6 shows how to keep an audit record of what an agent did.")

print("\n✓ Exercise 2 complete — ChainOfThoughtAgent compared with a direct answer")
