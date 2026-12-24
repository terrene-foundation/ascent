# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT05 — Exercise 5: MCP Servers and Tool Integration
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Build an MCP server that offers data tools to agents. Learn how
#   MCP works, how to register a tool, and how a client reaches the server.
#
# TASKS:
#   1. Understand the MCP architecture (server / client / protocol)
#   2. Create an MCP server with MCPServer
#   3. Register four data tools on the server
#   4. Learn which transports (ways to connect) the server can run
#   5. Test each tool by calling its function directly
#   6. Give the same four tools to an agent
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import os

import polars as pl

from kailash_mcp import MCPServer
from kaizen_agents import Delegate
from kaizen_agents.delegate import (
    BudgetExhausted,
    ErrorEvent,
    TextDelta,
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
customers = loader.load("ascent04", "ecommerce_customers.parquet")

print(f"=== MCP Server Exercise ===")
print(f"Credit dataset: {credit.shape}")
print(f"Customers dataset: {customers.shape}")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: MCP Architecture
# ══════════════════════════════════════════════════════════════════════
#
# MCP (Model Context Protocol) is a standard for agents to discover and
# call tools hosted on a server, independent of agent implementation.
#
# Architecture:
#
#   ┌─────────────────────┐       MCP protocol        ┌──────────────────────┐
#   │   Agent / Client    │ ─────────────────────────► │    MCPServer         │
#   │  (Delegate/ReAct)   │ ◄───────────────────────── │  (tool registry)     │
#   └─────────────────────┘   tool_call / tool_result  └──────────────────────┘
#                                                                │
#                                                    ┌───────────┼───────────┐
#                                                    ▼           ▼           ▼
#                                             profile     describe     target
#                                             _dataset    _column      _analysis …
#
# Transport options in the MCP standard:
#   stdio            — the client starts the server as a program and talks to it
#                      through its standard input and output. Good for local tools.
#   Streamable HTTP  — the server runs at a web address. It replaces the older
#                      HTTP + SSE (Server-Sent Events) transport.
#
# Why MCP?
#   - Tool definitions live on the server, not hardcoded in agent
#   - Agents discover tools dynamically at runtime
#   - Same server can serve many different agents
#   - Tool versions and access can be managed in one place

print(f"\n=== MCP Architecture ===")
print(f"Protocol: the client sends tools/list, then tools/call for each call")
print(f"Transport: stdio (local) or Streamable HTTP (remote)")
print(f"Discovery: the answer to tools/list gives each tool's name and parameters")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Create MCPServer with metadata
# ══════════════════════════════════════════════════════════════════════


def create_ml_mcp_server() -> MCPServer:
    """Build an MCPServer that wraps kailash-ml tools."""
    server = MCPServer(name="kailash-ml-tools")
    return server


server = create_ml_mcp_server()
print(f"\n=== MCPServer Created ===")
print(f"Name: {server.name}")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Register ML tools
# ══════════════════════════════════════════════════════════════════════
# @server.tool() turns a function into a tool. The name comes from the function, the
# description from its docstring, and the parameters from its type hints.


@server.tool()
async def profile_dataset(dataset: str, sample_size: int = 5000) -> str:
    """Profile a dataset using DataExplorer. Returns row count, column types,
    null rates, distribution statistics, and data quality alerts.

    Args:
        dataset: Which dataset to profile ('credit' or 'customers')
        sample_size: Number of rows to sample (default 5000)
    """
    from kailash_ml import DataExplorer

    df = credit if dataset == "credit" else customers
    sample = df.sample(n=min(sample_size, df.height), seed=42)

    explorer = DataExplorer()
    profile = await explorer.profile(sample)

    return (
        f"Dataset: {dataset}\n"
        f"Rows: {profile.n_rows:,}, Columns: {profile.n_columns}\n"
        f"Types: {profile.type_summary}\n"
        f"Alerts ({len(profile.alerts)}): "
        f"{[a['type'] + ':' + str(a.get('column') or a.get('columns', '')) for a in profile.alerts[:5]]}"
    )


@server.tool()
async def describe_column(dataset: str, column: str) -> str:
    """Get detailed statistics for a specific column in a dataset.
    Returns mean, std, min, max, null count, and value distribution.

    Args:
        dataset: Which dataset to query ('credit' or 'customers')
        column: Column name to describe
    """
    df = credit if dataset == "credit" else customers

    if column not in df.columns:
        return f"Column '{column}' not found. Available: {df.columns}"

    col = df[column]
    if col.dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32, pl.Int16):
        return (
            f"Column: {column} ({col.dtype})\n"
            f"  Mean:   {col.mean():.4f}\n"
            f"  Std:    {col.std():.4f}\n"
            f"  Min:    {col.min()}\n"
            f"  Max:    {col.max()}\n"
            f"  Nulls:  {col.null_count()} ({col.null_count()/len(col):.1%})\n"
            f"  P25:    {col.quantile(0.25):.4f}\n"
            f"  Median: {col.quantile(0.5):.4f}\n"
            f"  P75:    {col.quantile(0.75):.4f}"
        )
    else:
        vc = col.value_counts().sort("count", descending=True).head(5)
        return (
            f"Column: {column} ({col.dtype})\n"
            f"  Unique: {col.n_unique()}\n"
            f"  Nulls:  {col.null_count()}\n"
            f"  Top values:\n"
            + "\n".join(
                f"    {row[column]}: {row['count']}" for row in vc.iter_rows(named=True)
            )
        )


@server.tool()
async def target_analysis(dataset: str, feature: str, target: str) -> str:
    """Analyse the relationship between a feature column and a target column.
    Returns group-level statistics and default/conversion rates.

    Args:
        dataset: Which dataset ('credit' or 'customers')
        feature: Feature column to group by
        target: Target column to aggregate (e.g., 'default')
    """
    df = credit if dataset == "credit" else customers

    if feature not in df.columns:
        return f"Feature '{feature}' not found. Available: {df.columns}"
    if target not in df.columns:
        return f"Target '{target}' not found. Available: {df.columns}"

    feat_col = df[feature]
    if feat_col.dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32):
        # Bin numeric features at the quartiles. For a count such as
        # num_late_payments two quartiles can be equal, and cut() needs different
        # values, so the set keeps each value once.
        quartiles = {feat_col.quantile(q) for q in (0.25, 0.5, 0.75)}
        binned = df.with_columns(
            pl.col(feature).cut(breaks=sorted(quartiles)).alias(f"{feature}_bin")
        )
        result_df = (
            binned.group_by(f"{feature}_bin")
            .agg(
                pl.col(target).mean().alias(f"{target}_rate"),
                pl.col(target).count().alias("n"),
            )
            .sort(f"{target}_rate", descending=True)
        )
    else:
        result_df = (
            df.group_by(feature)
            .agg(
                pl.col(target).mean().alias(f"{target}_rate"),
                pl.col(target).count().alias("n"),
            )
            .sort(f"{target}_rate", descending=True)
            .head(10)
        )

    rows = [
        f"  {row[feature if feature in result_df.columns else f'{feature}_bin']}: "
        f"{row[f'{target}_rate']:.4f} (n={row['n']})"
        for row in result_df.iter_rows(named=True)
    ]
    return f"{target} rate by {feature} (top 10):\n" + "\n".join(rows)


@server.tool()
async def list_columns(dataset: str) -> str:
    """List all columns in a dataset with their data types.

    Args:
        dataset: Which dataset ('credit' or 'customers')
    """
    df = credit if dataset == "credit" else customers
    col_info = "\n".join(
        f"  {col}: {dtype}" for col, dtype in zip(df.columns, df.dtypes)
    )
    return f"Dataset '{dataset}' ({df.height:,} rows):\n{col_info}"


print(f"\n=== Tools Registered ===")
stats = server.get_server_stats()
for tool_name, tool_info in stats.get("tools", {}).get("tools", {}).items():
    print(f"  {tool_name}: registered")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Configure transports
# ══════════════════════════════════════════════════════════════════════
#
# You choose the transport when you create the server, and run() starts it:
#   MCPServer(name="kailash-ml-tools").run()      # stdio, the default
#   MCPServer(name="kailash-ml-tools", transport="websocket",
#             websocket_port=3001).run()          # WebSocket (outside the MCP standard)
#
# With the kailash-mcp version used in this course, run() supports only these two.
# run() keeps the program busy until you stop it, so this exercise does not call it.
# You test the tool functions inside this program instead.

print(f"\n=== Transport Configuration ===")
print(f"stdio:     the client starts the server as a program on the same computer")
print(f"websocket: clients connect to an address such as ws://127.0.0.1:3001")
print(f"This server is set to: {server.transport}")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Test tool invocation directly
# ══════════════════════════════════════════════════════════════════════
# Before you give the tools to an agent, check that each one works on its own.
# This calls the Python functions. It does not use the MCP protocol.


async def test_tools_directly():
    """Invoke registered tools directly to verify they work."""
    print(f"\n=== Direct Tool Tests ===")

    # Tool 1: list columns
    result = await list_columns(dataset="credit")
    print(f"\ntool: list_columns(credit)")
    print(result[:300])

    # Tool 2: describe a specific column
    result = await describe_column(dataset="credit", column="income_sgd")
    print(f"\ntool: describe_column(credit, income_sgd)")
    print(result)

    # Tool 3: target analysis
    result = await target_analysis(
        dataset="credit", feature="num_late_payments", target="default"
    )
    print(f"\ntool: target_analysis(credit, num_late_payments, default)")
    print(result[:400])

    # Tool 4: profile
    result = await profile_dataset(dataset="credit", sample_size=2000)
    print(f"\ntool: profile_dataset(credit, sample_size=2000)")
    print(result[:400])


asyncio.run(test_tools_directly())


# ══════════════════════════════════════════════════════════════════════
# TASK 6: Give the same tools to an agent
# ══════════════════════════════════════════════════════════════════════
# In a real system the server runs as its own program, and the agent asks it for
# its tools. Here everything is in one program, so you register the same four
# functions in the agent's ToolRegistry. The summary at the end shows the real way.

DATASET = {"type": "string", "description": "'credit' or 'customers'"}


def tool_parameters(**properties) -> dict:
    """Describe a tool's parameters as JSON Schema; all of them are required."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
    }


# tool function → its parameters
agent_tools = {
    list_columns: tool_parameters(dataset=DATASET),
    describe_column: tool_parameters(dataset=DATASET, column={"type": "string"}),
    target_analysis: tool_parameters(
        dataset=DATASET, feature={"type": "string"}, target={"type": "string"}
    ),
    profile_dataset: tool_parameters(
        dataset=DATASET, sample_size={"type": "integer"}
    ),
}


async def agent_with_mcp_tools():
    """Run a Delegate with the functions that the MCP server offers."""

    print(f"\n=== Tools on the MCP Server ===")
    tool_stats = server.get_server_stats().get("tools", {}).get("tools", {})
    print(f"Tools available: {list(tool_stats.keys())}")

    registry = ToolRegistry()
    for function, parameters in agent_tools.items():
        registry.register(
            name=function.__name__,
            description=function.__doc__,
            parameters=parameters,
            executor=function,
        )

    agent = Delegate(model=model, tools=registry, budget_usd=3.0, max_turns=20)

    task = (
        "Analyse the Singapore credit scoring dataset. "
        "List the columns, profile the data, and investigate which features "
        "are most strongly associated with default. "
        "Recommend the top 5 predictive features."
    )

    print(f"\n=== Agent with the Same Tools ===")
    print(f"Task: {task}")

    response_text = ""
    async for event in agent.run(task):
        if isinstance(event, (ErrorEvent, BudgetExhausted)):
            raise RuntimeError(f"The Delegate stopped: {event}")
        if isinstance(event, ToolCallStart):
            print(f"  calls {event.name}")
        elif isinstance(event, TextDelta):
            response_text += event.text

    print(f"\nAgent response:")
    print(f"  {response_text[:500]}...")

    return response_text


mcp_result = asyncio.run(agent_with_mcp_tools())


# ══════════════════════════════════════════════════════════════════════
# Summary: MCP in Production
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== MCP in Production ===")
print(
    """
Why MCP matters at scale:

  Tools inside the agent script (Exercise 3):
    - Tool functions defined inside each agent script
    - Changing a tool means changing every script that contains it

  MCP server pattern:
    - Tools live on the server, agents discover them at runtime
    - Update the server → all agents get the updated tool
    - Access checks and rate limits can be added on the server. MCPServer applies
      them only when you also give it a login provider (auth_provider=...)
    - One server can serve many agents

To use a real MCP server with a Delegate:
  1. Move the server, its data and its tools into their own file, my_server.py,
     and end that file with server.run()
  2. In the agent's file, import McpClient, McpServerConfig and register_mcp_tools
     from kaizen_agents.delegate.mcp
  3. client = McpClient(McpServerConfig(name="ml", command="python",
                                        args=["my_server.py"]))
     await client.start()                         # starts my_server.py
     await register_mcp_tools(client, registry)   # sends tools/list
  4. Pass registry to the Delegate, and call await client.stop() at the end

Module 6 shows how to decide which agent may use which tool.
"""
)

print("✓ Exercise 5 complete — an MCP server with four tools, used by an agent")
