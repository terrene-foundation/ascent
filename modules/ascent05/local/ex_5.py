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
    # TODO: Instantiate MCPServer with name="kailash-ml-tools"
    server = ____  # Hint: MCPServer(name="kailash-ml-tools")
    return server


server = create_ml_mcp_server()
print(f"\n=== MCPServer Created ===")
print(f"Name: {server.name}")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Register ML tools
# ══════════════════════════════════════════════════════════════════════
# @server.tool() turns a function into a tool. The name comes from the function, the
# description from its docstring, and the parameters from its type hints.


# TODO: Register profile_dataset as an MCP tool using the @server.tool() decorator.
#   The function must be async and accept dataset (str) and sample_size (int = 5000).
#   Use DataExplorer to profile a sample of credit or customers;
#   return formatted string: dataset name, rows, columns, types, and alerts.
#   Each alert is a dictionary with "type" and either "column" or "columns".
#   Write a docstring for every tool: the model reads it to choose a tool.
# Hint: @server.tool()
#       async def profile_dataset(dataset: str, sample_size: int = 5000) -> str:
____
____
____
____
____
____
____
____


# TODO: Register describe_column as an MCP tool using @server.tool().
#   Accepts dataset (str) and column (str).
#   For numeric dtypes: return mean, std, min, max, nulls, P25, median, P75.
#   For categorical: return n_unique, nulls, and top 5 value_counts.
# Hint: @server.tool()
#       async def describe_column(dataset: str, column: str) -> str: ...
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


# TODO: Register target_analysis as an MCP tool using @server.tool().
#   Accepts dataset (str), feature (str), target (str).
#   For numeric features: bin at the quartiles with pl.col(feature).cut(breaks=[...]).
#   Two quartiles can be equal (num_late_payments), and cut() needs different values,
#   so use sorted({q25, q50, q75}): a set keeps each value once.
#   For categorical: group directly. Return target rate by feature group (top 10).
# Hint: @server.tool()
#       async def target_analysis(dataset: str, feature: str, target: str) -> str: ...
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


# TODO: Register list_columns as an MCP tool using @server.tool().
#   Accepts dataset (str).
#   Returns all column names and their dtypes for the selected dataset.
# Hint: @server.tool()
#       async def list_columns(dataset: str) -> str: ...
____
____
____
____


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

    # TODO: Call list_columns with dataset="credit" and print first 300 chars
    result = ____  # Hint: await list_columns(dataset="credit")
    print(f"\ntool: list_columns(credit)")
    print(result[:300])

    # TODO: Call describe_column on dataset="credit", column="income_sgd"
    result = (
        ____  # Hint: await describe_column(dataset="credit", column="income_sgd")
    )
    print(f"\ntool: describe_column(credit, income_sgd)")
    print(result)

    # TODO: Call target_analysis with dataset="credit", feature="num_late_payments", target="default"
    result = ____  # Hint: await target_analysis(dataset="credit", feature="num_late_payments", target="default")
    print(f"\ntool: target_analysis(credit, num_late_payments, default)")
    print(result[:400])

    # TODO: Call profile_dataset with dataset="credit" and sample_size=2000
    result = ____  # Hint: await profile_dataset(dataset="credit", sample_size=2000)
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

    # TODO: Create a ToolRegistry. For each function and its parameters in agent_tools,
    #   call registry.register(name=function.__name__, description=function.__doc__,
    #   parameters=parameters, executor=function)
    ____
    ____
    ____

    # TODO: Create a Delegate with model, tools=registry, budget_usd=3.0 and max_turns=20.
    #   A plain list of functions would not work: tools takes a ToolRegistry.
    agent = ____

    task = (
        "Analyse the Singapore credit scoring dataset. "
        "List the columns, profile the data, and investigate which features "
        "are most strongly associated with default. "
        "Recommend the top 5 predictive features."
    )

    print(f"\n=== Agent with the Same Tools ===")
    print(f"Task: {task}")

    # TODO: Stream agent.run(task) with async for. When the event is an ErrorEvent or
    #   BudgetExhausted, raise RuntimeError: the Delegate does not raise by itself.
    #   When isinstance(event, ToolCallStart), print event.name; when
    #   isinstance(event, TextDelta), add event.text to response_text
    response_text = ""
    ____
    ____
    ____
    ____
    ____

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
