# Chapter 1: Delegate with Tools & Events

## Overview

The **Delegate** is the primary entry point for building autonomous AI agents in Kailash Kaizen. This chapter teaches you how to register tools that the Delegate can call during its Think-Act-Observe-Decide (TAOD) loop, and how to consume the typed event stream it produces. You will learn the ToolRegistry, ToolDef, and the complete event hierarchy.

## Prerequisites

- Python 3.11+ installed
- Kaizen Agents installed (`pip install kaizen-agents`; this also installs Kailash Kaizen)
- No API key is needed. For the optional live run at the end, put `DEFAULT_LLM_MODEL` and your provider's API key in a `.env` file
- Familiarity with async/await in Python

## Concepts

### Concept 1: ToolRegistry

ToolRegistry holds the tools a Delegate can call during execution. Each tool has a unique name, a human-readable description (for the model), a JSON Schema defining its parameters, and an async executor function that performs the action.

- **What**: A mutable container that collects tool definitions and converts them to the OpenAI function-calling wire format
- **Why**: The Delegate needs a structured way to discover and invoke tools -- the registry provides this with type safety and format conversion
- **How**: Call `registry.register(name, description, parameters, executor)` for each tool, then pass the registry to the Delegate constructor
- **When**: Use ToolRegistry whenever your Delegate needs to interact with external systems (file I/O, search, APIs, databases)

### Concept 2: ToolDef

ToolDef is the dataclass that holds a single tool's metadata (name, description, parameters). It can convert itself to the OpenAI function-calling format via `.to_openai_format()`. While ToolRegistry manages collections of tools, ToolDef represents one individual tool definition.

- **What**: A dataclass representing a single tool's schema
- **Why**: Separates tool metadata from execution, allowing introspection and serialization
- **How**: Create with `ToolDef(name=..., description=..., parameters=...)` and call `.to_openai_format()`
- **When**: Use ToolDef when you need to inspect or serialize individual tool definitions outside of a registry

### Concept 3: Delegate Event Stream

When the Delegate runs, it yields a stream of typed events. Consumers match on event type using Python's structural pattern matching (`match`/`case`). This provides a clean, type-safe way to handle streaming text, tool calls, completions, errors, and budget exhaustion.

- **What**: An async iterator of `DelegateEvent` subclasses yielded by `delegate.run()`
- **Why**: Typed events replace fragile string parsing -- each event type has specific fields, and the compiler can check exhaustiveness
- **How**: `async for event in delegate.run("prompt"): match event: case TextDelta(text=t): ...`
- **When**: Always -- this is the standard pattern for consuming Delegate output

### Concept 4: Budget Tracking

The Delegate tracks LLM token costs against a configurable USD budget. Each LLM turn (not each tool call) incurs token cost. The cost is an estimate, and it is added only when a run has finished. If the budget is used up, the next run emits a `BudgetExhausted` event and stops before calling the model. The budget does not stop a run that has already started; `max_turns` limits that.

- **What**: A spending limit that is checked before each run
- **Why**: Stops a Delegate from starting new runs after its budget is spent
- **How**: Set `budget_usd=5.0` and `max_turns=5` in the Delegate constructor; check `consumed_usd` and `budget_remaining` at any time
- **When**: Always set both for autonomous agents. A single run can go over the budget, so `max_turns` is what ends a loop

### Key API

| Class / Method                | Parameters                                                                     | Returns                        | Description                               |
| ----------------------------- | ------------------------------------------------------------------------------ | ------------------------------ | ----------------------------------------- |
| `ToolRegistry()`              | --                                                                             | `ToolRegistry`                 | Create an empty tool registry             |
| `registry.register()`         | `name: str`, `description: str`, `parameters: dict`, `executor: Callable`      | `None`                         | Register a tool with its executor         |
| `registry.has_tool()`         | `name: str`                                                                    | `bool`                         | Check if a tool is registered             |
| `registry.tool_names`         | --                                                                             | `list[str]`                    | List of registered tool names             |
| `registry.get_openai_tools()` | --                                                                             | `list[dict]`                   | Convert all tools to OpenAI wire format   |
| `ToolDef()`                   | `name: str`, `description: str`, `parameters: dict`                            | `ToolDef`                      | Create a single tool definition           |
| `ToolDef.to_openai_format()`  | --                                                                             | `dict`                         | Convert to OpenAI function-calling format |
| `Delegate()`                  | `model: str`, `adapter`, `tools: ToolRegistry`, `system_prompt: str`, `max_turns: int`, `budget_usd: float` | `Delegate` | Create a Delegate with tools and limits |
| `delegate.run()`              | `prompt: str`                                                                  | `AsyncIterator[DelegateEvent]` | Execute and stream events                 |

## Code Walkthrough

### Setting Up the Environment

```python
from __future__ import annotations

import asyncio
import json
import os

from dotenv import load_dotenv

load_dotenv()

from kaizen_agents import Delegate
from kaizen_agents.delegate import (
    BudgetExhausted,
    DelegateEvent,
    ErrorEvent,
    TextDelta,
    ToolCallEnd,
    ToolCallStart,
    TurnComplete,
)
from kaizen_agents.delegate.adapters import StreamEvent, get_adapter_for_model
from kaizen_agents.delegate.loop import ToolDef, ToolRegistry

# "offline-demo" is only a label for when no model is configured.
model = os.environ.get("DEFAULT_LLM_MODEL", "offline-demo")
```

The imports pull in the Delegate itself, the tool registration system, and the complete event hierarchy. The model is read from environment variables -- never hardcoded.

### Creating and Registering Tools

```python
registry = ToolRegistry()

assert isinstance(registry, ToolRegistry)
assert len(registry.tool_names) == 0, "Fresh registry is empty"


# Define an async executor function (tools are always async).
# To keep this tutorial self-contained, our "files" live in a dictionary.
FILES = {"app.py": "print('hello')"}


async def read_file_executor(path: str) -> str:
    """Return the contents of a file."""
    if path not in FILES:
        raise FileNotFoundError(path)
    return FILES[path]


# Register the tool with name, description, schema, and executor
registry.register(
    name="read_file",
    description="Read a file from the filesystem",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file"},
        },
        "required": ["path"],
    },
    executor=read_file_executor,
)

assert registry.has_tool("read_file"), "Tool was registered"
assert not registry.has_tool("nonexistent"), "Unknown tool not found"
assert registry.tool_names == ["read_file"]
```

A fresh `ToolRegistry` starts empty. Each tool registration requires four things: a unique name, a human-readable description (the LLM reads this to decide when to call the tool), a JSON Schema for the parameters, and an async callable that executes the action. Tool executors are always async because they typically involve I/O (file reads, API calls, database queries).

### Multiple Tool Registration

```python
async def search_executor(query: str, max_results: int = 5) -> str:
    """Return the names of files that contain the query."""
    hits = [name for name, text in FILES.items() if query in text]
    return ", ".join(hits[:max_results]) or "no matches"


registry.register(
    name="search",
    description="Search for information in the codebase",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "max_results": {
                "type": "integer",
                "description": "Max results",
                "default": 5,
            },
        },
        "required": ["query"],
    },
    executor=search_executor,
)

assert len(registry.tool_names) == 2
assert "search" in registry.tool_names
```

Real agents typically have many tools. Each follows the same registration pattern. The JSON Schema `"required"` array distinguishes mandatory from optional parameters.

### OpenAI Function-Calling Format

```python
openai_tools = registry.get_openai_tools()
assert len(openai_tools) == 2

first_tool = openai_tools[0]
assert first_tool["type"] == "function"
assert "function" in first_tool
assert first_tool["function"]["name"] == "read_file"
assert "parameters" in first_tool["function"]
```

`get_openai_tools()` converts all registered tools to the OpenAI function-calling wire format that LLM APIs expect. This is the format the model sees when deciding which tool to call.

### ToolDef -- Individual Tool Definitions

```python
tool_def = ToolDef(
    name="write_file",
    description="Write content to a file",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["path", "content"],
    },
)

assert tool_def.name == "write_file"
openai_format = tool_def.to_openai_format()
assert openai_format["type"] == "function"
assert openai_format["function"]["name"] == "write_file"
```

`ToolDef` is the standalone dataclass for a single tool's metadata. It can convert itself to OpenAI format independently of a registry -- useful for introspection and serialization.

### Delegate with Tool Registry

```python
class ScriptedAdapter:
    """Replays fixed replies in order. It stands in for a real model."""

    def __init__(self, replies: list) -> None:
        self.replies = list(replies)
        self.messages: list[dict] = []  # What the model was last sent

    async def stream_chat(self, messages, tools=None, **options):
        self.messages = list(messages)
        reply = self.replies.pop(0)
        usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
        if isinstance(reply, str):  # A text answer
            yield StreamEvent(event_type="text_delta", content=reply, delta_text=reply)
            yield StreamEvent(event_type="done", content=reply, usage=usage)
        else:  # A tool call: (call_id, tool name, arguments)
            call_id, name, arguments = reply
            call = {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            yield StreamEvent(event_type="tool_call_start", tool_calls=[call])
            yield StreamEvent(event_type="done", tool_calls=[call], usage=usage)


adapter = ScriptedAdapter(
    [
        ("call_001", "read_file", {"path": "app.py"}),
        ("call_002", "read_file", {"path": "missing.py"}),
        "app.py prints hello. missing.py does not exist.",
    ]
)

delegate_with_tools = Delegate(
    model=model,
    adapter=adapter,
    tools=registry,
    system_prompt="You are a code reviewer. Use the available tools.",
    budget_usd=5.0,
)

assert delegate_with_tools.tool_registry is registry
assert delegate_with_tools.tool_registry.has_tool("read_file")
assert delegate_with_tools.tool_registry.has_tool("search")
assert delegate_with_tools.budget_remaining == 5.0
```

Pass a `ToolRegistry`, not a list of tool names: a list of names adds no tools. A Delegate reaches its model through an **adapter**. This one replays fixed replies, so the page needs no network and no API key. The Delegate's AgentLoop uses these tools during its TAOD (Think-Act-Observe-Decide) loop: the model decides which tool to call, the loop executes it, and the result is fed back to the model.

### Event Type System

```python
td = TextDelta(text="Hello")
assert td.event_type == "text_delta"
assert td.text == "Hello"
assert td.timestamp > 0, "Monotonic timestamp is always positive"

tcs = ToolCallStart(call_id="call_001", name="read_file")
assert tcs.event_type == "tool_call_start"
assert tcs.call_id == "call_001"
assert tcs.name == "read_file"

tce = ToolCallEnd(call_id="call_001", name="read_file", result="file contents")
assert tce.event_type == "tool_call_end"
assert tce.result == "file contents"
assert tce.error == "", "No error by default"

tc = TurnComplete(
    text="Analysis complete", usage={"prompt_tokens": 100, "completion_tokens": 50}
)
assert tc.event_type == "turn_complete"
assert tc.usage["prompt_tokens"] == 100

be = BudgetExhausted(budget_usd=5.0, consumed_usd=5.01)
assert be.event_type == "budget_exhausted"
assert be.consumed_usd > be.budget_usd

err = ErrorEvent(error="Connection timeout", details={"exception_type": "TimeoutError"})
assert err.event_type == "error"
assert err.details["exception_type"] == "TimeoutError"
```

The complete event hierarchy consists of six types, all inheriting from `DelegateEvent`:

| Event             | Purpose                         | Key Fields                           |
| ----------------- | ------------------------------- | ------------------------------------ |
| `TextDelta`       | Streaming text from the model   | `text`                               |
| `ToolCallStart`   | A tool invocation has begun     | `call_id`, `name`                    |
| `ToolCallEnd`     | A tool invocation has completed | `call_id`, `name`, `result`, `error` |
| `TurnComplete`    | The model finished responding   | `text`, `usage`                      |
| `BudgetExhausted` | Budget cap exceeded             | `budget_usd`, `consumed_usd`         |
| `ErrorEvent`      | An error occurred               | `error`, `details`                   |

All events carry an `event_type` discriminator and a monotonic `timestamp`.

### Event Stream Consumption Pattern

```python
async def review(agent: Delegate, prompt: str) -> list[DelegateEvent]:
    """Show each event of a run and return them all."""
    events = []
    async for event in agent.run(prompt):
        events.append(event)
        match event:
            case TextDelta(text=text):
                print(text, end="")
            case ToolCallStart(name=name):
                print(f"[tool {name}]")
            case ToolCallEnd(result=result):
                print(f"[result {result}]")
            case TurnComplete(usage=usage):
                print(f"\nTokens: {usage['total_tokens']}")
            case BudgetExhausted():
                print("Budget exceeded")
            case ErrorEvent(error=error):
                print(f"Error: {error}")
    return events


print("The next run asks for a missing file on purpose, so an error is logged.")
events = asyncio.run(review(delegate_with_tools, "Review app.py and missing.py"))

assert [e.event_type for e in events] == [
    "tool_call_start",
    "tool_call_end",
    "tool_call_start",
    "tool_call_end",
    "text_delta",
    "turn_complete",
]

first_end = events[1]
assert first_end.call_id == "call_001"
assert first_end.result == "print('hello')", "The tool's return value"
```

This is the same code you use with a real model. The run asks for a missing file on purpose, so an error is logged. `asyncio.run()` works in a script. In a Jupyter notebook, write `events = await review(...)` instead.

### Tool Execution Error Handling

```python
failed_end = events[3]
assert failed_end.error == ""
assert json.loads(failed_end.result) == {
    "error": "Tool 'read_file' failed with FileNotFoundError"
}

# The model received that same text as a "tool" message
assert adapter.messages[-1]["role"] == "tool"
assert adapter.messages[-1]["content"] == failed_end.result
```

An exception inside a tool does not stop the run. The Delegate turns it into a small JSON error in the `result` field, and the model receives that text. The model can then retry, try a different approach, or report the failure. The separate `error` field is filled only when the execution itself was interrupted, so also look for an `"error"` key in the result.

### Budget Tracking

```python
assert events[-1].usage["total_tokens"] == 3 * 120
assert delegate_with_tools.budget_usd == 5.0
assert 0.0 < delegate_with_tools.consumed_usd < 5.0
assert delegate_with_tools.budget_remaining < 5.0
```

This run called the model three times: two tool requests and one answer. Running a tool uses no tokens itself. The cost is added when the whole run has finished.

Use a new Delegate for each task. When you reuse one, every run adds the tokens of all earlier runs again. The estimate becomes too high, and the Delegate may refuse a run too early. But a new Delegate starts at zero, so its budget does not know what earlier tasks cost. Keep your own total, as in [Cost Tracking](../03-kaizen/05_cost_tracking.md).

### The Same Delegate with a Real Model

```python
live_model = os.environ.get("DEFAULT_LLM_MODEL", "")
key_names = ["OPENAI_API_KEY"]
if live_model.startswith("claude-"):
    key_names = ["ANTHROPIC_API_KEY"]
elif live_model.startswith("gemini-"):
    key_names = ["GOOGLE_API_KEY", "GEMINI_API_KEY"]

if live_model and any(os.environ.get(name) for name in key_names):
    live = Delegate(
        model=live_model,
        adapter=get_adapter_for_model(live_model),
        tools=registry,
        system_prompt="You are a code reviewer. Use the available tools.",
        max_turns=5,
        budget_usd=0.10,
    )
    asyncio.run(review(live, "In one sentence, what does app.py do?"))
else:
    print("Live call skipped: set DEFAULT_LLM_MODEL and its API key in .env to try it.")
```

`get_adapter_for_model()` picks the provider from the model name and reads its API key from the environment. Always pass the adapter: without one, Delegate uses the OpenAI adapter for every model name. Claude and Gemini models also need an extra package: `anthropic` or `google-generativeai`.

## Common Mistakes

| Mistake                              | Correct Pattern                                 | Why                                                                                       |
| ------------------------------------ | ----------------------------------------------- | ----------------------------------------------------------------------------------------- |
| Synchronous tool executor            | `async def executor(...):`                      | All tool executors must be async because they typically involve I/O operations            |
| Missing JSON Schema `required` array | `"required": ["path"]` in parameters            | Without `required`, the model may omit mandatory parameters, causing runtime errors       |
| Checking only `ToolCallEnd.error`    | Also look for an `"error"` key in `tce.result` | A tool that raises an exception leaves `error` empty and puts the message in `result`     |
| Relying on the budget alone          | Set `max_turns` as well as `budget_usd`         | The budget is checked before a run, so one long run can spend more than the budget        |

## Exercises

1. Create a `ToolRegistry` with three tools: `list_files` (lists directory contents), `read_file` (reads a file), and `write_file` (writes content to a file). Convert the registry to OpenAI format and verify each tool has the correct parameter schema.
2. Write an event consumer function that counts how many tool calls a Delegate makes during a run. Use pattern matching to count `ToolCallStart` events and print a summary when `TurnComplete` arrives.
3. Create two `ToolDef` instances with different parameter schemas (one with required-only params, one with required + optional). Convert both to OpenAI format and compare the resulting JSON structures.

## Key Takeaways

- `ToolRegistry` is the container for all tools a Delegate can call during its TAOD loop
- Each tool requires a name, description, JSON Schema parameters, and an async executor
- `get_openai_tools()` converts registered tools to the LLM wire format
- `Delegate.run()` yields typed events -- use pattern matching for clean consumption
- Six event types cover the full lifecycle: text streaming, tool calls, completion, budget, and errors
- Set both `max_turns` (limits one run) and `budget_usd` (blocks new runs once it is spent)

## Next Chapter

[Chapter 2: SimpleQA Agent](02_simple_qa.md) -- Build a zero-config question-answering agent with structured inputs and outputs using Kaizen's signature system.
