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
    from kailash_ml import DataExplorer

    explorer = DataExplorer()
    profile = await explorer.profile(
        credit.sample(n=min(10_000, credit.height), seed=42)
    )
    return (
        f"Dataset: {dataset_name}\n"
        f"Rows: {profile.n_rows}, Columns: {profile.n_columns}\n"
        f"Alerts: {len(profile.alerts)}\n"
        f"Types: {profile.type_summary}\n"
        f"Top alerts: {[a['type'] + ':' + str(a.get('column') or a.get('columns', '')) for a in profile.alerts[:5]]}"
    )


async def tool_check_correlations(threshold: float = 0.8) -> str:
    """Find highly correlated features."""
    from kailash_ml import DataExplorer
    from kailash_ml.engines.data_explorer import AlertConfig

    explorer = DataExplorer(
        alert_config=AlertConfig(high_correlation_threshold=threshold)
    )
    profile = await explorer.profile(credit.sample(n=5000, seed=42))

    if profile.correlation_matrix:
        high_corrs = []
        seen = set()
        for col_a, row in profile.correlation_matrix.items():
            for col_b, corr in row.items():
                if (
                    col_a != col_b
                    and corr is not None
                    and abs(corr) > threshold
                    and (col_b, col_a) not in seen
                ):
                    seen.add((col_a, col_b))
                    high_corrs.append(f"{col_a} <-> {col_b}: {corr:.3f}")
        return f"High correlations (>{threshold}):\n" + "\n".join(high_corrs[:10])
    return "No correlation matrix available"


async def tool_describe_column(column_name: str) -> str:
    """Get statistics for a specific column."""
    if column_name not in credit.columns:
        return f"Column '{column_name}' not found. Available: {credit.columns}"
    col = credit[column_name]
    if col.dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32):
        return (
            f"{column_name}: mean={col.mean():.3f}, std={col.std():.3f}, "
            f"min={col.min()}, max={col.max()}, nulls={col.null_count()}"
        )
    return f"{column_name}: unique={col.n_unique()}, nulls={col.null_count()}, top={col.value_counts().head(5)}"


async def tool_default_rate_by(column_name: str) -> str:
    """Compute default rate grouped by a column."""
    if column_name not in credit.columns:
        return f"Column '{column_name}' not found"
    result = (
        credit.group_by(column_name)
        .agg(
            pl.col("default").mean().alias("default_rate"),
            pl.col("default").count().alias("n"),
        )
        .sort("default_rate", descending=True)
        .head(10)
    )
    rows = [
        f"  {row[column_name]}: {row['default_rate']:.3f} (n={row['n']})"
        for row in result.iter_rows(named=True)
    ]
    return f"Default rate by {column_name}:\n" + "\n".join(rows)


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
    delegate = Delegate(
        model=model,
        tools=tools,
        budget_usd=2.0,
        max_turns=15,  # The most model calls it may make in one run
    )

    prompt = (
        "Explore the Singapore credit scoring dataset with your tools. "
        "Profile the data, check for high correlations, "
        "find which columns go with a higher default rate, "
        "and recommend preprocessing steps for a classification model.\n\n"
        f"The dataset has {credit.height:,} rows and these columns: {credit.columns}"
    )

    print(f"\n=== ReAct Exploration ===")
    print(f"Available tools: {tools.tool_names}")
    print(f"Budget: ${delegate.budget_usd:.2f}\n")

    answer = ""
    trace = []
    async for event in delegate.run(prompt):
        if isinstance(event, (ErrorEvent, BudgetExhausted)):
            raise RuntimeError(f"The Delegate stopped: {event}")
        if isinstance(event, ToolCallStart):
            print(f"  ACT      {event.name}")
            trace.append(event.name)
        elif isinstance(event, ToolCallEnd):
            print(f"  OBSERVE  {(event.error or event.result)[:150]}")
        elif isinstance(event, TextDelta):
            answer += event.text

    print(f"\n=== Answer ===")
    print(answer)
    print(f"\nEstimated cost: ${delegate.consumed_usd:.4f}")

    return answer, trace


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
