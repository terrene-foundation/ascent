# Chapter 6: PythonCodeNode Deep Dive

## Overview

`PythonCodeNode` is the most flexible node in Kailash -- it runs any Python code that you give it as a string. This chapter covers the full range of PythonCodeNode patterns: simple code strings, typed inputs, multiple outputs, stdlib imports, chaining, direct instantiation, `from_function()` for wrapping existing functions, and `from_class()` for stateful processing.

## Prerequisites

- Python 3.11+ installed
- Kailash SDK installed (`pip install kailash`)
- Completed [Chapter 5: LocalRuntime Execution](05_local_runtime.md)
- Familiarity with `WorkflowBuilder`, `connect()`, and `LocalRuntime`

## Concepts

### Concept 1: Code Strings and the Output Variable

The simplest PythonCodeNode pattern takes a `"code"` string that sets a variable named `output`. The runtime captures this variable as the node's result. Config keys are `"code"` (the Python source), `"output_type"` (the expected type), and optionally `"inputs"` (declared input variables).

- **What**: A Python code string that runs with its own variables, producing a result via the `output` variable
- **Why**: Allows custom logic without writing a full custom node class
- **How**: The runtime compiles and executes the code string, then extracts `output` from the resulting namespace
- **When**: Use for any custom transformation, computation, or logic that built-in nodes do not cover

> **Warning**: PythonCodeNode only allows imports from a fixed list of modules, but this list is not a security barrier. It also contains `os` and `pathlib`, so the code can read, change and delete your files. Never run a code string that came from a user, a website or an AI model unchecked.

### Concept 2: Input Variables

The `"inputs"` config key declares named variables that the code expects to receive from upstream connections. These variables are injected directly into the execution namespace before the code runs.

- **What**: A dictionary mapping variable names to type strings, declaring what the code expects
- **Why**: Makes the node's data contract explicit, enabling validation and documentation
- **How**: The runtime injects each declared input as a local variable in the code's namespace
- **When**: Use whenever the code needs data from upstream nodes

### Concept 3: Multiple Outputs

When the code sets multiple variables (not just `output`), all of them become named outputs for downstream connections, except names that start with an underscore. Set `"output_type": "dict"` when producing multiple named values.

- **What**: Exporting several variables from a single code execution
- **Why**: A single node can split or decompose data without needing separate nodes
- **How**: All local variables in the code's namespace after execution are captured as outputs
- **When**: Use when a node needs to produce multiple distinct values consumed by different downstream nodes

### Concept 4: from_function() and from_class()

Beyond code strings, PythonCodeNode can wrap existing Python functions (`from_function()`) and stateful classes (`from_class()`). `from_function()` introspects the function's type annotations to build input and output types automatically. `from_class()` wraps a class whose `process()` method is called on each invocation, maintaining state across calls within one workflow run.

- **What**: Factory methods that create PythonCodeNode instances from functions or classes
- **Why**: Enables reuse of existing Python code without rewriting it as a code string
- **How**: `from_function()` reads type hints; `from_class()` instantiates the class and delegates to its `process()` method
- **When**: Use `from_function()` for pure transformations; use `from_class()` when you need accumulated state

## Key API

| Method / Config Key | Parameters                                     | Returns          | Description                     |
| ------------------- | ---------------------------------------------- | ---------------- | ------------------------------- |
| `"code"`            | Python source string                           | --               | The code to execute             |
| `"inputs"`          | `{name: type_string}` dict                     | --               | Declared input variables        |
| `"output_type"`     | Type string (`"int"`, `"str"`, `"dict"`, etc.) | --               | Expected output type            |
| `PythonCodeNode()`  | `name`, `code`, `input_types`, `output_type`   | `PythonCodeNode` | Direct constructor              |
| `from_function()`   | `func: Callable`                               | `PythonCodeNode` | Wrap a typed function as a node |
| `from_class()`      | `cls: type`                                    | `PythonCodeNode` | Wrap a stateful class as a node |

## Code Walkthrough

```python
from __future__ import annotations

import os

from kailash import LocalRuntime, WorkflowBuilder
from kailash.nodes.code.python import PythonCodeNode
from kailash.security import SecurityConfig, set_security_config

# ── Setup: memory limit ─────────────────────────────────────────────
# PythonCodeNode limits memory to 512 MB by default. On Linux the limit
# covers the whole Python program, and the libraries the SDK loads can
# need more than that. Then a node fails, even if its code is tiny. Set a
# higher limit once, before you run a workflow. Do not remove the limit:
# it stops code that uses too much memory.

set_security_config(SecurityConfig(memory_limit=16 * 1024**3))  # 16 GB

# ── 1. Simple code string — no inputs ──────────────────────────────
# The most basic pattern: a code string that sets the "output" variable.
# Config keys: "code" (str), "output_type" (str)

builder = WorkflowBuilder()
builder.add_node(
    "PythonCodeNode",
    "constant",
    {
        "code": "output = 42",
        "output_type": "int",
    },
)

workflow = builder.build(name="simple-code")

with LocalRuntime() as rt:
    results, run_id = rt.execute(workflow)

constant_out = results["constant"]["output"]
assert constant_out == 42
print(f"Simple code output: {constant_out}")
assert run_id is not None, "Execution must produce a run_id"

# ── 2. Code with inputs — the "inputs" config key ──────────────────
# Use "inputs" to declare named input variables the code expects.
# Input variables are injected directly into the execution namespace.

builder2 = WorkflowBuilder()
builder2.add_node(
    "PythonCodeNode",
    "source",
    {
        "code": "output = 'kailash sdk'",
        "output_type": "str",
    },
)
builder2.add_node(
    "PythonCodeNode",
    "shout",
    {
        "code": "output = text.upper() + '!'",
        "inputs": {"text": "str"},
        "output_type": "str",
    },
)
builder2.connect("source", "shout", mapping={"output": "text"})

workflow2 = builder2.build(name="code-with-inputs")

with LocalRuntime() as rt:
    results2, _ = rt.execute(workflow2)

shout_out = results2["shout"]["output"]
assert shout_out == "KAILASH SDK!"
print(f"Code with inputs: {shout_out}")

# ── 3. Multiple outputs — exporting several variables ──────────────
# When you set multiple variables (not just "output"), all become
# available as named outputs for downstream connections.

builder3 = WorkflowBuilder()
builder3.add_node(
    "PythonCodeNode",
    "splitter",
    {
        "code": "first_half = text[:len(text)//2]\nsecond_half = text[len(text)//2:]",
        "inputs": {"text": "str"},
        "output_type": "dict",
    },
)
builder3.add_node(
    "PythonCodeNode",
    "source3",
    {
        "code": "output = 'HelloWorld'",
        "output_type": "str",
    },
)
builder3.connect("source3", "splitter", mapping={"output": "text"})

workflow3 = builder3.build(name="multi-output")

with LocalRuntime() as rt:
    results3, _ = rt.execute(workflow3)

splitter_out = results3["splitter"]
assert splitter_out["first_half"] == "Hello"
assert splitter_out["second_half"] == "World"
print(f"Splitter outputs: {splitter_out}")

# ── 4. Code importing stdlib modules ───────────────────────────────
# PythonCodeNode only allows importing from a fixed list of modules
# (math, json, datetime, collections, itertools, etc.).
#
# WARNING: this list is not a security barrier. It also contains os and
# pathlib, so the code can read, change and delete your files. Never run a
# code string that came from a user, a website or an AI model unchecked.

builder4 = WorkflowBuilder()
builder4.add_node(
    "PythonCodeNode",
    "math_node",
    {
        "code": "import math\noutput = math.sqrt(144) + math.pi",
        "output_type": "float",
    },
)

workflow4 = builder4.build(name="stdlib-import")

with LocalRuntime() as rt:
    results4, _ = rt.execute(workflow4)

math_out = results4["math_node"]["output"]
assert 15.14 < math_out < 15.15, "12 + pi"
print(f"Math node output: {math_out}")

# A module that is not on the list makes the node fail
builder4b = WorkflowBuilder()
builder4b.add_node("PythonCodeNode", "blocked", {"code": "import socket\noutput = 1"})
builder4b.add_node("PythonCodeNode", "files", {"code": "import os\noutput = os.sep"})

with LocalRuntime() as rt:
    results4b, _ = rt.execute(builder4b.build(name="import-list"))

assert results4b["blocked"]["failed"] is True
assert "'socket' is not allowed" in results4b["blocked"]["error"]
assert results4b["files"]["output"] == os.sep, "os is on the list"

# ── 5. Chaining multiple PythonCodeNodes ───────────────────────────
# A three-node pipeline: generate list -> filter -> sum.

builder5 = WorkflowBuilder()
builder5.add_node(
    "PythonCodeNode",
    "gen_list",
    {
        "code": "output = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]",
        "output_type": "list",
    },
)
builder5.add_node(
    "PythonCodeNode",
    "filter_evens",
    {
        "code": "output = [x for x in numbers if x % 2 == 0]",
        "inputs": {"numbers": "list"},
        "output_type": "list",
    },
)
builder5.add_node(
    "PythonCodeNode",
    "sum_them",
    {
        "code": "output = sum(values)",
        "inputs": {"values": "list"},
        "output_type": "int",
    },
)
builder5.connect("gen_list", "filter_evens", mapping={"output": "numbers"})
builder5.connect("filter_evens", "sum_them", mapping={"output": "values"})

workflow5 = builder5.build(name="chain-demo")

with LocalRuntime() as rt:
    results5, _ = rt.execute(workflow5)

sum_out = results5["sum_them"]["output"]
assert sum_out == 30, "2 + 4 + 6 + 8 + 10"
print(f"Chained pipeline result: {sum_out}")

# ── 6. Direct instantiation — PythonCodeNode constructor ───────────
# Beyond the config-dict pattern, you can instantiate PythonCodeNode
# directly with typed parameters and add the instance to a workflow.
# add_node() prints a UserWarning for instances. It is advice, not an error:
# the {config} form is easier to save and reload.

direct_node = PythonCodeNode(
    name="direct_greet",
    code="result = f'Hello, {name}!'",
    input_types={"name": str},
    output_type=str,
)

assert direct_node.code == "result = f'Hello, {name}!'"
assert direct_node.output_type is str
assert "name" in direct_node.input_types

# Use the instance in a workflow
builder6 = WorkflowBuilder()
builder6.add_node(direct_node, "greeter")

workflow6 = builder6.build(name="direct-instance")
assert workflow6.get_node("greeter") is direct_node, "The same object is used"

# ── 7. from_function — wrap a Python function as a node ────────────
# PythonCodeNode.from_function() introspects the function signature
# to build input_types and output_type automatically.


def fahrenheit_to_celsius(temp_f: float) -> float:
    """Convert Fahrenheit to Celsius."""
    return (temp_f - 32) * 5 / 9


fn_node = PythonCodeNode.from_function(fahrenheit_to_celsius)

assert fn_node.function is fahrenheit_to_celsius
assert "temp_f" in fn_node.input_types

# from_function nodes work in workflows like any other node
builder7 = WorkflowBuilder()
builder7.add_node(fn_node, "converter")

workflow7 = builder7.build(name="from-function-demo")
assert workflow7.get_node("converter") is fn_node

with LocalRuntime() as rt:
    results7, _ = rt.execute(workflow7, parameters={"converter": {"temp_f": 212.0}})

# The function's return value arrives under the name "result"
assert results7["converter"]["result"] == 100.0
print(f"212 F in Celsius: {results7['converter']['result']}")

# ── 8. from_class — wrap a stateful class as a node ────────────────
# Classes maintain state across invocations within the same workflow run.


class RunningTotal:
    """Accumulates values across calls."""

    def __init__(self):
        self.total = 0

    def process(self, value: float) -> dict:
        self.total += value
        return {"total": self.total, "last_value": value}


cls_node = PythonCodeNode.from_class(RunningTotal)

assert cls_node.class_type is RunningTotal
assert cls_node.instance is not None, "Class is pre-instantiated"

# ── 9. Edge case: code with no output variable ─────────────────────
# "output" is only a naming habit. Every variable the code sets becomes a
# named output, except names that start with an underscore.

builder9 = WorkflowBuilder()
builder9.add_node(
    "PythonCodeNode",
    "no_output_var",
    {
        "code": "x = 10\ny = 20\ntotal = x + y",
        "output_type": "dict",
    },
)

workflow9 = builder9.build(name="no-output-var")

with LocalRuntime() as rt:
    results9, _ = rt.execute(workflow9)

no_output = results9.get("no_output_var", {})
assert no_output["x"] == 10
assert no_output["y"] == 20
assert no_output["total"] == 30
print(f"No explicit output variable: total={no_output['total']}")

print("PASS: 00-core/06_python_code_node")
```

### Step-by-Step Explanation

1. **Simple code string**: The most basic pattern -- `"code": "output = 42"` sets the magic `output` variable that becomes the node's result. No inputs, no connections needed.

2. **Code with inputs**: Declaring `"inputs": {"text": "str"}` tells the node to expect a `text` variable in its namespace. The upstream connection via `mapping={"output": "text"}` delivers the value.

3. **Multiple outputs**: When the code sets variables like `first_half` and `second_half` instead of just `output`, all become available as named output ports for downstream mapping.

4. **Imports**: PythonCodeNode only allows importing from a fixed list of modules (`math`, `json`, `datetime`, `collections`, `itertools`, etc.). A module that is not on the list, such as `socket`, makes the node fail. The list also contains `os`, so it does not make unknown code safe.

5. **Chaining**: Three PythonCodeNodes wired in sequence form a pipeline: generate a list, filter for even numbers, sum them. Each node's output feeds the next via mapping connections.

6. **Direct instantiation**: `PythonCodeNode(name=..., code=..., input_types=..., output_type=...)` creates a typed node instance. Pass the instance directly to `add_node(direct_node, "node_id")`.

7. **from_function()**: Wraps an existing Python function. Type annotations on the function are used to auto-populate `input_types` and `output_type`. The function itself becomes the node's execution logic.

8. **from_class()**: Wraps a class with a `process()` method. The class is instantiated once and persists across invocations within the same workflow run, enabling stateful accumulation.

9. **No output variable**: When the code does not set `output` or `result`, the runtime captures all local variables as a dictionary of outputs. `output` is only a naming habit. Names that start with an underscore are left out.

The memory limit at the top of the script is explained in [Chapter 2](02_node_types.md).

## Common Mistakes

| Mistake                                  | Correct Pattern                                 | Why                                                                                      |
| ---------------------------------------- | ----------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Forgetting `"output_type"` in config     | `{"code": "output = 42", "output_type": "int"}` | The output type declaration is required for type checking and downstream connections     |
| Using undeclared input variables         | Add `"inputs": {"var_name": "type"}` to config  | Undeclared inputs are not injected into the namespace, causing `NameError`               |
| Importing blocked modules                | Use modules from the allowed list               | A module that is not on the list makes the node fail                                     |
| Running code from someone else           | Read it first, and run only code you trust      | Allowed modules such as `os` can read, change and delete your files                      |
| Using `from_function` without type hints | Add `-> float` and parameter annotations        | `from_function()` reads type annotations; untyped functions produce untyped nodes        |

## Exercises

1. Create a PythonCodeNode that takes two string inputs (`first_name` and `last_name`) and produces a formatted greeting. Wire it to two source nodes and execute it.

2. Write a Python function with type annotations that computes the area of a circle given a radius. Use `from_function()` to wrap it as a node, add it to a workflow, and execute it with a parameter override.

3. Create a class with a `process()` method that counts how many times it has been called. Use `from_class()` and explain how the state would behave in a cyclic workflow.

## Key Takeaways

- PythonCodeNode runs code strings; the variables they set become the node's outputs
- The `"inputs"` config key declares named input variables injected from upstream connections
- Multiple local variables become named output ports when `"output_type"` is `"dict"`
- Imports are limited to a fixed list of modules, but this does not make unknown code safe to run
- `from_function()` wraps typed Python functions; `from_class()` wraps stateful classes
- Direct instantiation via `PythonCodeNode(...)` is an alternative to the config-dict pattern

## Next Chapter

[Chapter 7: Conditional Branching with SwitchNode](07_conditional_node.md) -- Implement workflow branching with SwitchNode for conditional routing based on data values.
