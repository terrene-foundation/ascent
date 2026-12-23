# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ═══���════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Nexus / Hello Nexus
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Create a Nexus instance, register a workflow, and inspect
#            the registration without starting the server
# LEVEL: Basic
# PARITY: Full — Rust has Nexus::new() with same constructor pattern
# VALIDATES: Nexus(), register(), @handler, handler_count
#
# Run: uv run python textbook/python/02-nexus/01_hello_nexus.py
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

from kailash import WorkflowBuilder
from nexus import Nexus

# ── 1. Create a Nexus instance ──────────────────────────────────────
# Nexus is a deployment platform. Like FastAPI, it gives you one app
# object. Workflows that you register become an HTTP API, and a small CLI
# client can call them too. The default port is 8000.

app = Nexus(
    api_port=8000,
    cors_origins=["http://localhost:3000"],  # Allow local frontend
    enable_durability=False,  # Disable caching for tutorial
)

assert isinstance(app, Nexus)

# ── 2. Register a workflow ──────────────────────────────────────────
# register(name, workflow) makes the workflow available:
#   - HTTP: POST /workflows/{name}/execute
#   - CLI:  python -m nexus.cli run {name} --param key=value
# The log also prints "MCP Tool: workflow_{name}". In this version, that is
# not true: no MCP server is running. Tutorial 03 shows how to offer a tool
# to AI agents.

builder = WorkflowBuilder()
builder.add_node(
    "PythonCodeNode",
    "greet",
    {
        "code": "output = f'Hello, {name}!'",
        "inputs": {"name": "str"},
        "output_type": "str",
    },
)
workflow = builder.build(name="greeter")

app.register("greet", workflow)

# ── 3. Register via @handler decorator ──────────────────────────────
# @handler is the preferred pattern — it inspects the function signature
# to derive workflow parameters automatically.


@app.handler("add", description="Add two numbers")
async def add(a: int, b: int = 0) -> dict:
    return {"sum": a + b}


# ── 4. Inspect registered handlers ─────────────────────────────────
# The registry tracks everything you registered. A handler is wrapped in a
# workflow, so list_workflows() shows both names. list_handlers() shows
# only the functions registered with @handler.

registry = app._registry

assert set(registry.list_workflows()) == {"greet", "add"}
assert [h.name for h in registry.list_handlers()] == ["add"]
assert app._mcp_server is None  # No MCP server

print(f"Registered workflows: {sorted(registry.list_workflows())}")

# ── 5. Preset system ───────────────────────────────────────────────
# Nexus supports presets for one-line middleware configuration:
#   "none"        — no middleware
#   "lightweight" — CORS and security headers
#   "standard", "saas" and "enterprise" — these add CSRF protection
# No preset checks logins or limits the number of requests. Read
# 06_presets.py before you put an app on a network.

from nexus import get_preset, PRESETS

assert set(PRESETS) == {"none", "lightweight", "standard", "saas", "enterprise"}
assert get_preset("lightweight") is PRESETS["lightweight"]

# ── 6. Nexus with preset ───────────────────────────────────────────

app_prod = Nexus(
    preset="lightweight",
    cors_origins=["https://app.example.com"],
    enable_durability=False,
)

assert isinstance(app_prod, Nexus)

# ── 7. Key Nexus concepts ──────────────────────────────────────────
# - register(): workflow → HTTP API
# - @handler: function → workflow → HTTP API
# - preset: one-line middleware stack
# - start(): begins listening (NOT called in this tutorial)
#
# NOTE: We don't call app.start() because it blocks — that's for
# production. Tutorials validate registration and configuration only.

print("PASS: 02-nexus/01_hello_nexus")
