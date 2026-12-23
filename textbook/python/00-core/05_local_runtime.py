# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Core / LocalRuntime Execution
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Execute workflows with LocalRuntime, inspect results, and
#            use parameter overrides
# LEVEL: Basic
# PARITY: Equivalent (DIV-005: Python has separate sync/async runtimes;
#         Rust has single Runtime with sync wrapper)
#         (DIV-008: Rust ExecutionResult has metadata; Python returns tuple)
# VALIDATES: LocalRuntime(), execute(), context manager, parameters
#
# Run: uv run python textbook/python/00-core/05_local_runtime.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

from kailash import LocalRuntime, Workflow, WorkflowBuilder
from kailash.security import SecurityConfig, set_security_config

# ── Setup: memory limit ─────────────────────────────────────────────
# PythonCodeNode limits memory to 512 MB by default. On Linux the limit
# covers the whole Python program, and the libraries the SDK loads can
# need more than that. Then a node fails, even if its code is tiny. Set a
# higher limit once, before you run a workflow. Do not remove the limit:
# it stops code that uses too much memory.

set_security_config(SecurityConfig(memory_limit=16 * 1024**3))  # 16 GB

# ── Helper: build a simple workflow ─────────────────────────────────


def build_math_workflow() -> Workflow:
    """Two-node workflow: generate a number, then double it."""
    builder = WorkflowBuilder()
    builder.add_node(
        "PythonCodeNode",
        "generate",
        {"code": "output = 21", "output_type": "int"},
    )
    builder.add_node(
        "PythonCodeNode",
        "double",
        {
            "code": "output = value * 2",
            "inputs": {"value": "int"},
            "output_type": "int",
        },
    )
    builder.connect("generate", "double", mapping={"output": "value"})
    return builder.build(name="math-demo")


# ── 1. Basic execution ──────────────────────────────────────────────
# LocalRuntime.execute() returns (results_dict, run_id).
# Results are keyed by node_id. Open the runtime in a "with" block: it
# closes the event loop and other resources for you, even after an error.

workflow = build_math_workflow()

with LocalRuntime() as runtime:
    results, run_id = runtime.execute(workflow)

assert isinstance(results, dict), "Results is a dict"
assert run_id is not None, "run_id is always returned"
assert "generate" in results, "Each node produces output"
assert "double" in results

# Each result holds the node's settings and every variable its code set
assert results["generate"]["output"] == 21
assert results["double"]["output"] == 42

print(f"Run ID: {run_id}")
print(f"Generate: {results['generate']['output']}")
print(f"Double: {results['double']['output']}")

# ── 2. Context manager pattern (recommended) ────────────────────────
# Ensures proper cleanup of the runtime's event loop and resources.

with LocalRuntime() as rt:
    results2, run_id2 = rt.execute(workflow)

assert results2 is not None
assert run_id2 != run_id, "Each execution gets a unique run_id"

# ── 3. Parameter overrides ──────────────────────────────────────────
# Pass parameters={node_id: {param: value}} to override node inputs
# at execution time without rebuilding the workflow.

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
wf_greet = builder.build(name="param-demo")

with LocalRuntime() as rt:
    results3, _ = rt.execute(wf_greet, parameters={"greet": {"name": "Kailash"}})

greet_output = results3["greet"]["output"]
assert greet_output == "Hello, Kailash!"
print(f"Greeting: {greet_output}")

# ── 4. Multiple executions on same runtime ──────────────────────────
# A single runtime instance can execute multiple workflows.
# Connection pools and async resources are reused.

with LocalRuntime() as rt:
    r1, id1 = rt.execute(workflow)
    r2, id2 = rt.execute(workflow)

assert id1 != id2, "Each execution gets a unique run_id"

# ── 5. Return structure ─────────────────────────────────────────────
# DIV-008: In Rust, execute() returns ExecutionResult { results, run_id,
# metadata } with nodes_executed, levels_executed, duration. Python
# returns a simpler (dict, str) tuple.

assert isinstance(results, dict)
assert isinstance(run_id, (str, type(None)))

# ── 6. Edge case: empty workflow ────────────────────────────────────

empty_wf = WorkflowBuilder().build(name="empty")
with LocalRuntime() as rt:
    empty_results, empty_id = rt.execute(empty_wf)

assert isinstance(empty_results, dict)
assert len(empty_results) == 0, "Empty workflow produces no results"

# ── 7. Edge case: a node that fails ─────────────────────────────────
# If a node fails and no other node uses its output, execute() does NOT
# raise an error. The result of that node has the key "failed" instead.
# So check the results, and do not trust a run only because it finished.

bad_builder = WorkflowBuilder()
bad_builder.add_node(
    "PythonCodeNode", "divide", {"code": "output = 1 / 0", "output_type": "float"}
)

with LocalRuntime() as rt:
    bad_results, _ = rt.execute(bad_builder.build(name="failing-node"))

assert bad_results["divide"]["failed"] is True
assert "division by zero" in bad_results["divide"]["error"]
assert "output" not in bad_results["divide"], "There is no output to use"
print("The run finished, but the results show that a node failed")

print("PASS: 00-core/05_local_runtime")
