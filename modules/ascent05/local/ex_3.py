# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT05 — Exercise 3: ReAct Agents with Tools
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Build an agent that follows the ReAct pattern (reason, act, observe,
#   repeat). It chooses among four data tools that you write, and you read the
#   trace of the tools it called.
#
# TASKS:
#   1. Write four tools and register them so that the model can call them
#   2. Run a Delegate with these tools and a cost budget
#   3. Read the trace: which tools were called, and in what order
#   4. Safety: what limits an agent that can call tools?
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import os

import polars as pl
from dotenv import load_dotenv

from kaizen_agents import Delegate
from kaizen_agents.delegate import (
    BudgetExhausted,
    ErrorEvent,
    TextDelta,
    ToolCallEnd,
    ToolCallStart,
)
from kaizen_agents.delegate.loop import ToolRegistry

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()

model = os.environ.get("DEFAULT_LLM_MODEL", os.environ.get("OPENAI_PROD_MODEL"))
if not model or not os.environ.get("OPENAI_API_KEY"):
    print("Set OPENAI_API_KEY and DEFAULT_LLM_MODEL in .env to run this exercise")
    raise SystemExit(0)


# ── Data Loading ──────────────────────────────────────────────────────

loader = ASCENTDataLoader()
credit = loader.load("ascent03", "sg_credit_scoring.parquet")

# Two columns must not be used as inputs:
#   customer_id only names the row
#   future_default_indicator is known only AFTER a customer has defaulted, so a
#   model that sees it is reading the answer. This mistake is called leakage.
credit = credit.drop("customer_id", "future_default_indicator")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Define tools for the agent
# ══════════════════════════════════════════════════════════════════════


# Tools are async functions that take simple values and return text for the model
async def tool_profile_data(dataset_name: str) -> str:
    """Profile a dataset using DataExplorer and return summary."""
    # TODO: Import DataExplorer from kailash_ml; profile a 10_000-row sample of credit (seed=42)
    #   Return formatted string: "Dataset: {dataset_name}\nRows: ...\nColumns: ...\nAlerts: ...\nTypes: ...\nTop alerts: ..."
    #   profile attributes: .n_rows, .n_columns, .alerts, .type_summary. Remember to await
    #   explorer.profile(...). Each alert is a dictionary with "type" and either "column"
    #   or "columns"; show the first five.
    ____
    ____
    ____
    ____
    ____


async def tool_check_correlations(threshold: float = 0.8) -> str:
    """Find highly correlated features."""
    # TODO: Import DataExplorer from kailash_ml and AlertConfig from
    #   kailash_ml.engines.data_explorer; create
    #   DataExplorer(alert_config=AlertConfig(high_correlation_threshold=threshold))
    #   Profile a 5000-row sample; iterate profile.correlation_matrix (dict[str, dict[str, float]])
    #   Collect pairs where abs(corr) > threshold; skip self-pairs, values that are None and
    #   pairs already seen in the other order (use a set)
    #   Return formatted string listing high-correlation pairs up to 10
    ____
    ____
    ____
    ____
    ____
    ____
    ____


async def tool_describe_column(column_name: str) -> str:
    """Get statistics for a specific column."""
    # TODO: Return error string if column_name not in credit.columns
    #   For numeric (Float64/Float32/Int64/Int32): return mean, std, min, max, null_count
    #   For categorical: return n_unique, null_count, top 5 value_counts
    ____
    ____
    ____
    ____
    ____


async def tool_default_rate_by(column_name: str) -> str:
    """Compute default rate grouped by a column."""
    # TODO: Return error string if column_name not in credit.columns
    #   Group credit by column_name; agg default mean (alias "default_rate") and count (alias "n")
    #   Sort descending, head(10); format rows as "  {val}: {rate:.3f} (n={n})"
    ____
    ____
    ____
    ____
    ____
    ____


# Tool registry. The model sees each tool's name, description and parameters
# (written as JSON Schema) and asks for a call. The Delegate then runs the function.
tools = ToolRegistry()
tools.register(
    name="profile_data",
    description="Profile the credit dataset: size, column types and quality alerts.",
    parameters={
        "type": "object",
        "properties": {
            "dataset_name": {"type": "string", "description": "Name for the report"}
        },
        "required": ["dataset_name"],
    },
    executor=tool_profile_data,
)
tools.register(
    name="check_correlations",
    description="List pairs of numeric columns whose correlation is above a threshold.",
    parameters={
        "type": "object",
        "properties": {
            "threshold": {"type": "number", "description": "From 0 to 1, default 0.8"}
        },
    },
    executor=tool_check_correlations,
)
column_parameter = {
    "type": "object",
    "properties": {
        "column_name": {"type": "string", "description": "A column of the dataset"}
    },
    "required": ["column_name"],
}
tools.register(
    name="describe_column",
    description="Get statistics for one column.",
    parameters=column_parameter,
    executor=tool_describe_column,
)
tools.register(
    name="default_rate_by",
    description="Compute the default rate for each value of one column.",
    parameters=column_parameter,
    executor=tool_default_rate_by,
)


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Run an agent that can call the tools
# ══════════════════════════════════════════════════════════════════════


async def run_react_agent():
    # TODO: Implement run_react_agent():
    #   1. Create Delegate(model=model, tools=tools, budget_usd=2.0, max_turns=15).
    #      max_turns is the most model calls it may make in one run.
    #   2. Build the prompt: explore the credit dataset, profile it, check correlations,
    #      find which columns go with a higher default rate, recommend preprocessing.
    #      Add the row count and the column names, so the model knows what it can ask for.
    #   3. Print tools.tool_names
    #   4. Stream delegate.run(prompt) with async for, and check each event's type:
    #      - ErrorEvent or BudgetExhausted: raise RuntimeError with the event in the message
    #      - ToolCallStart: print event.name and append it to a trace list
    #      - ToolCallEnd: print event.error if it is not empty, else event.result[:150]
    #      - TextDelta: add event.text to the answer
    #   5. Print the answer and delegate.consumed_usd; return (answer, trace)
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
    ____
    ____
    ____
    ____


react_answer, react_trace = asyncio.run(run_react_agent())


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Read the reasoning-action trace
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== Reasoning-Action Trace ===")
print("ReAct loop: Thought → Action → Observation → Thought → ...")
print(f"Tools called, in order: {react_trace}")
print(f"The model chose these tools and their order. Your code only offered them.")
print(f"If the list is empty, the model answered without looking at the data.")
print(f"This is the key difference from CoT (Exercise 2):")
print(f"  CoT: reason step-by-step, produce answer")
print(f"  ReAct: reason, ACT (call a tool), OBSERVE the result, then reason again")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Safety — cost budgets and runaway agents
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== Safety: Cost Budgets ===")
print(
    """
What limits an agent that can call tools?

1. max_turns limits the model calls in ONE run. Without a limit, the agent could
   keep calling tools: 100 calls at $0.05 each would cost $5.00.
2. budget_usd limits the cost over SEVERAL runs. The Delegate adds the cost when a
   run ends and refuses the next run once the budget is used up.
3. Neither limits what a tool does. A tool that profiles a 100 GB dataset could use
   up the memory, so limit the work inside the tool. Ours profile a sample.

Set both limits for every agent that has tools.

In production:
  - Set budgets proportional to task complexity
  - Monitor actual spend vs budget
  - Module 6 shows how PACT describes such limits as operating envelopes
"""
)

print("\n✓ Exercise 3 complete — a ReAct agent with tools and limits")
