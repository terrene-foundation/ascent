# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Nexus / MCP Transport
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Configure MCP transport for AI agent integration
# LEVEL: Intermediate
# PARITY: Full — Rust has MCPTransport with same namespace/port pattern
# VALIDATES: MCPTransport, Transport ABC, what app.start() really starts,
#            MCPServer from kailash-mcp
#
# Run: uv run python textbook/python/02-nexus/03_mcp_transport.py
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

from nexus.transports import MCPTransport, Transport

# ── 1. MCPTransport overview ──────────────────────────────────────
# MCPTransport registers Nexus handlers as MCP tools via FastMCP.
# AI agents can call these tools over the MCP protocol. The transport
# runs in a background thread with its own event loop, matching the MCP
# server's async requirements.
#
# In this version, a Nexus app does NOT offer your handlers to agents by
# itself. Sections 7 and 8 show this. Section 9 shows what does work.

assert issubclass(MCPTransport, Transport)

# ── 2. Create an MCPTransport ─────────────────────────────────────
# Key parameters:
#   port:        WebSocket port for MCP server (default 3001)
#   namespace:   Tool name prefix to avoid collisions (default "nexus")
#   server_name: FastMCP server identity (default "kailash-nexus")

mcp = MCPTransport(
    port=4001,
    namespace="myapp",
    server_name="my-nexus-service",
)

assert isinstance(mcp, MCPTransport)
assert isinstance(mcp, Transport)

# ── 3. Inspect transport properties ───────────────────────────────
# MCPTransport identifies itself as "mcp".

assert mcp.name == "mcp"
assert mcp.port == 4001
assert mcp.is_running is False

# Before start(), no FastMCP server exists.
assert mcp._server is None

# ── 4. Tool naming convention ─────────────────────────────────────
# When a handler named "greet" is registered, MCPTransport creates
# an MCP tool named "{namespace}_{handler_name}".
# With namespace="myapp", the tool becomes "myapp_greet".
#
# This prevents collisions when multiple Nexus instances serve
# different tools through the same MCP platform.

assert mcp._namespace == "myapp"

# ── 5. Health check ───────────────────────────────────────────────
# Like all transports, MCPTransport provides health_check().

health = mcp.health_check()

assert health["transport"] == "mcp"
assert health["running"] is False
assert health["port"] == 4001
assert health["server"] is False  # No FastMCP server yet

# ── 6. MCPTransport with default namespace ────────────────────────
# The default namespace is "nexus", so a handler called "add"
# becomes the MCP tool "nexus_add".

mcp_default = MCPTransport()

assert mcp_default.port == 3001
assert mcp_default._namespace == "nexus"
assert mcp_default._server_name == "kailash-nexus"

# ── 7. Adding MCPTransport to Nexus ───────────────────────────────
# app.add_transport() adds a transport to a list inside Nexus. In this
# version, that is all it does for MCPTransport:
#   - app.start() does not start the added transport.
#   - A new handler is not passed on to it.
#   - app.stop() does not call its stop().
# To see this for ourselves, we use an MCPTransport that notes each call.

import asyncio

from nexus import Nexus


class RecordingMCPTransport(MCPTransport):
    """An MCPTransport that notes each call it gets from Nexus."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.calls: list[str] = []

    async def start(self, registry) -> None:
        self.calls.append("start")

    async def stop(self) -> None:
        self.calls.append("stop")

    def on_handler_registered(self, handler_def) -> None:
        self.calls.append("on_handler_registered")


app = Nexus(api_port=8000, enable_durability=False)
custom_mcp = RecordingMCPTransport(port=5001, namespace="tutorial")
result = app.add_transport(custom_mcp)

assert result is app  # add_transport() returns the app, so calls can be chained
assert custom_mcp in app._transports

# ── 8. What app.start() really starts ─────────────────────────────
# Register a handler. Then call app.start(). Normally it opens a port and
# waits. Here we replace the function that opens the port, so that it only
# writes down its name.


@app.handler("greet", description="Greet a user")
async def greet(name: str) -> dict:
    return {"message": f"Hello, {name}!"}


assert custom_mcp.calls == []  # The added transport was not told

servers_started: list[str] = []
app._http_transport.run_blocking = lambda host: servers_started.append("HTTP")

app.start()
app.stop()

assert servers_started == ["HTTP"]
assert app._mcp_server is None  # Nexus made no MCP server
assert custom_mcp.calls == []  # Never started, and never stopped

# When you register a handler, the log prints "MCP Tool: workflow_greet".
# Do not trust that line: no MCP server is running.
#
# The option enable_http_transport=True makes Nexus create an MCP server.
# In this version, your handlers do not reach it: it offers no tools.

option_app = Nexus(enable_durability=False, enable_http_transport=True)


@option_app.handler("greet", description="Greet a user")
async def greet_again(name: str) -> dict:
    return {"message": f"Hello, {name}!"}


assert asyncio.run(option_app._mcp_server._mcp.list_tools()) == []

# If you want to use an MCPTransport, your own code must call its start()
# and stop(). It also needs the separate fastmcp package. If fastmcp is
# missing, start() only writes a log message. So check mcp.is_running.

import importlib.util

if importlib.util.find_spec("fastmcp") is None:
    asyncio.run(mcp.start(app._registry))
    assert mcp.is_running is False  # No error, but it does not run

# ── 9. Offer a tool to agents with MCPServer ──────────────────────
# The kailash-mcp package has an MCP server that works. Put your tools on
# it with @tool_server.tool(). Named arguments work as you expect.

from kailash_mcp import MCPServer

tool_server = MCPServer("greeter")


@tool_server.tool()
async def greet_user(name: str) -> dict:
    """Greet a user."""
    return {"message": f"Hello, {name}!"}


# Ask the server the way an agent does: list the tools, then call one
tools = asyncio.run(tool_server._mcp.list_tools())
assert [tool.name for tool in tools] == ["greet_user"]
assert list(tools[0].inputSchema["properties"]) == ["name"]

reply = asyncio.run(tool_server._mcp.call_tool("greet_user", {"name": "Ada"}))
assert "Hello, Ada!" in str(reply)

# To use it, put the server in its own file and end the file with
# tool_server.run(). The agent's program starts that file and talks to it
# through standard input and output. No network port is opened.

# ── 10. Background thread architecture ────────────────────────────
# MCPTransport runs the FastMCP server in a daemon thread with its
# own asyncio event loop. This is because the main thread is blocked
# by uvicorn (HTTP), so MCP needs its own loop.
#
# Thread lifecycle, when you call these methods:
#   start() -> creates FastMCP, registers tools, spawns thread
#   stop()  -> signals the loop to stop, joins the thread (5s timeout)
#
# The daemon flag ensures the thread dies with the process.

assert mcp._thread is None  # No thread until start() is called

# ── 11. Key concepts ──────────────────────────────────────────────
# - MCPTransport registers handlers as MCP tools for AI agents
# - Tool names are "{namespace}_{handler_name}" to avoid collisions
# - Runs in a background daemon thread with its own event loop
# - app.add_transport() lists a transport, but app.start() does not start it
# - app.start() runs only the HTTP server: agents cannot reach your handlers
# - To offer tools to agents, use MCPServer from kailash-mcp
# - health_check() reports transport status
# - on_handler_registered() adds one tool, but Nexus does not call it
# - NOTE: The app.start() call above opened no port. A real one blocks.

print("PASS: 02-nexus/03_mcp_transport")
