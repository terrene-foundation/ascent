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
    # TODO: Implement cot_analysis():
    #   1. Create ChainOfThoughtAgent(model=model, provider_config=JSON_ANSWER)
    #   2. Define three interpretation questions (why clusters differ, ROI opportunity, retention target)
    #   3. For each question: call cot_agent.run(problem=q, context=cluster_summary).
    #      This call needs no await.
    #   4. The result is a dictionary. Read "step1" to "step5" (the reasoning),
    #      "final_answer" and "confidence".
    #      A failed agent returns its error in the result and does not raise it. So raise
    #      RuntimeError when "error" is in the result, or when "step1" or "final_answer" is
    #      empty: then you did not get a step-by-step answer.
    #   5. Print the question, each step, the answer and the confidence; append the result to a list
    #   6. Return results list
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____


cot_results = asyncio.run(cot_analysis())


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Compare with direct answering (no CoT)
# ══════════════════════════════════════════════════════════════════════


async def direct_analysis():
    # TODO: Implement direct_analysis():
    #   1. Create Delegate(model=model, budget_usd=1.0)
    #   2. Build a prompt from cluster_summary and the FIRST question of Task 1, and ask
    #      for a direct answer without step-by-step reasoning
    #   3. Stream delegate.run(prompt) with async for. Raise RuntimeError when the event is an
    #      ErrorEvent or BudgetExhausted. Add event.text to direct_answer only when
    #      isinstance(event, TextDelta)
    #   4. Print the first 500 characters of direct_answer; return direct_answer
    ____
    ____
    ____
    ____
    ____
    ____
    ____


direct_answer = asyncio.run(direct_analysis())


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Compare the reasoning
# ══════════════════════════════════════════════════════════════════════

# TODO: Print a comparison of the two answers to the first question:
#   - The first reasoning step from cot_results[0] (key "step1") and its "final_answer",
#     200 characters each
#   - The first 200 characters of direct_answer
#   - What differs: CoT gives named fields (steps, answer, confidence); direct is free text
#   - Why visible steps help: you can check them and look for the step that went wrong
____
____
____
____
____
____
____
____
____

print("\n✓ Exercise 2 complete — ChainOfThoughtAgent compared with a direct answer")
