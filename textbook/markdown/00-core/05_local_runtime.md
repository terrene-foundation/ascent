# Chapter 5: LocalRuntime Execution

## Overview

Once you have a built `Workflow`, you need a **runtime** to execute it. `LocalRuntime` is the synchronous, single-machine runtime that runs all nodes in topological order and returns results as a dictionary. This chapter covers basic execution, the context manager pattern, parameter overrides, multiple executions on a single runtime, and the result structure.

## Prerequisites

- Python 3.10+ installed
- Kailash SDK installed (`pip install kailash`)
- Completed [Chapter 1: WorkflowBuilder Basics](01_workflow_builder.md) and [Chapter 4: Connections](04_connections.md)
- Understanding of `WorkflowBuilder.build()` producing a `Workflow`

## Concepts

### Concept 1: The Runtime Abstraction

A runtime takes a `Workflow` and executes it. Kailash provides two runtimes: `LocalRuntime` (synchronous, for scripts and CLI tools) and `AsyncLocalRuntime` (asynchronous, for servers and Docker). `LocalRuntime` wraps the async internals with its own event loop, so you never need `await`.

- **What**: A synchronous executor that runs workflows on the local machine
- **Why**: Provides a simple `execute(workflow)` call without requiring async boilerplate
- **How**: Internally creates an event loop, executes nodes in topological order, and returns a `(results_dict, run_id)` tuple
- **When**: Use `LocalRuntime` for scripts, CLI tools, notebooks, and tests. Use `AsyncLocalRuntime` for web servers and production deployments

### Concept 2: The Result Tuple

`execute()` returns a tuple of `(results: dict, run_id: str)`. The results dictionary is keyed by node ID, and each value contains that node's output. The `run_id` is a unique identifier for this execution -- useful for logging and debugging.

- **What**: A `(dict, str)` pair containing all node outputs and a unique execution identifier
- **Why**: The dict provides access to every node's output, not just the final one, enabling inspection and debugging
- **How**: Results are collected as each node completes; the dict is built incrementally during execution
- **When**: Always -- every call to `execute()` returns this tuple

A failed node does not always raise an error. If a node fails and no other node uses its output, `execute()` still returns normally. That node's result then has `"failed": True` and an `"error"` text instead of an output. Check the results before you use them.

### Concept 3: Context Manager Pattern

`LocalRuntime` manages an internal event loop and connection resources. Using `with LocalRuntime() as rt:` ensures proper cleanup. Without the context manager, you must call `runtime.close()` manually.

- **What**: Python's `with` statement applied to runtime lifecycle management
- **Why**: Guarantees resources are released even if an exception occurs during execution
- **How**: `__enter__` initializes the runtime; `__exit__` calls `close()` to tear down the event loop
- **When**: Always prefer the context manager unless you need the runtime to persist across multiple function boundaries

### Concept 4: Parameter Overrides

You can pass `parameters={node_id: {param: value}}` to `execute()` to inject values into nodes at runtime without rebuilding the workflow. This is how you make workflows reusable with different inputs.

- **What**: A dictionary of node-level parameter overrides passed at execution time
- **Why**: Separates the workflow definition (what to do) from the workflow input (what data to process)
- **How**: Overrides are merged into each node's input namespace before the node's code runs
- **When**: Use for any workflow that processes external input -- user queries, file paths, configuration values

## Key API

| Method / Property | Parameters                                      | Returns        | Description                                |
| ----------------- | ----------------------------------------------- | -------------- | ------------------------------------------ |
| `LocalRuntime()`  | --                                              | `LocalRuntime` | Create a synchronous runtime               |
| `execute()`       | `workflow: Workflow`, `parameters: dict = None` | `(dict, str)`  | Run the workflow, return (results, run_id) |
| `close()`         | --                                              | `None`         | Release all runtime resources              |
| Context manager   | `with LocalRuntime() as rt:`                    | `LocalRuntime` | Auto-cleanup runtime lifecycle             |

## Code Walkthrough

```python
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
```

### Step-by-Step Explanation

1. **Helper function**: `build_math_workflow()` creates a reusable two-node pipeline that generates 21 and doubles it to 42. Separating workflow construction from execution is a standard pattern.

2. **Basic execution**: Create a `LocalRuntime`, call `execute(workflow)`, then `close()`. The result tuple gives you every node's output plus a unique run ID for this execution.

3. **Context manager**: `with LocalRuntime() as rt:` is the recommended pattern. It handles `close()` automatically, even if your code raises an exception.

4. **Parameter overrides**: `parameters={"greet": {"name": "Kailash"}}` injects `name="Kailash"` into the `"greet"` node at execution time. The workflow definition stays unchanged -- you can reuse it with different parameters.

5. **Multiple executions**: A single runtime instance can execute the same or different workflows multiple times. Each call returns a new, unique `run_id`. Internal resources like connection pools are reused.

6. **Empty workflow**: Executing a workflow with zero nodes is valid. It returns an empty dict and a run ID.

7. **A node that fails**: The code divides by zero. No other node needs the output, so `execute()` raises nothing. The only sign is `failed` and `error` in the results.

The memory limit at the top of the script is explained in [Chapter 2](02_node_types.md).

## Common Mistakes

| Mistake                                            | Correct Pattern                      | Why                                                                                      |
| -------------------------------------------------- | ------------------------------------ | ---------------------------------------------------------------------------------------- |
| `runtime.execute(builder)` (no `.build()`)         | `runtime.execute(builder.build())`   | The runtime expects a `Workflow`, not a `WorkflowBuilder`. Missing `.build()` is a crash |
| Trusting a run because it finished                 | Check each result for `"failed"`     | A failed node with no followers raises nothing                                           |
| Forgetting to call `close()`                       | Use `with LocalRuntime() as rt:`     | Leaked runtimes hold event loops and connection pools open indefinitely                  |
| Unpacking only results: `results = rt.execute(wf)` | `results, run_id = rt.execute(wf)`   | `execute()` returns a tuple; assigning to one variable gives you the tuple, not the dict |
| Using `LocalRuntime` in async code                 | Use `AsyncLocalRuntime` with `await` | `LocalRuntime` creates its own event loop, which conflicts with an existing one          |

## Exercises

1. Build a three-node pipeline where the first node generates a list of names, the second filters names starting with "A", and the third counts them. Execute it and inspect all three nodes' results from the returned dict.

2. Create a workflow with a `"greet"` node that uses a `name` input parameter. Execute it three times with different names using parameter overrides, all on the same `LocalRuntime` instance. Verify each run gets a unique `run_id`.

3. What happens if you pass a parameter override for a node ID that does not exist in the workflow? Try `parameters={"nonexistent": {"x": 1}}` and observe the behavior.

## Key Takeaways

- `LocalRuntime` is the synchronous runtime for scripts, CLI tools, and notebooks
- `execute()` returns `(results_dict, run_id)` -- results are keyed by node ID
- Always use the context manager pattern (`with LocalRuntime() as rt:`) for automatic cleanup
- `execute()` can finish even though a node failed: look for `"failed"` in the results
- Parameter overrides let you reuse workflows with different inputs without rebuilding
- A single runtime can execute multiple workflows; each gets a unique run ID
- Empty workflows execute successfully and return an empty results dict

## Next Chapter

[Chapter 6: PythonCodeNode Deep Dive](06_python_code_node.md) -- Master PythonCodeNode for custom logic: code strings, inputs, multiple outputs, `from_function()`, and `from_class()`.
