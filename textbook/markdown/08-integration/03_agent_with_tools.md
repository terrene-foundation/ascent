# Chapter 3: Agent with ML Tools

## Overview

AI agents become powerful when they can use ML engines as tools. Instead of hardcoding an analysis pipeline, you give a **Kaizen agent** access to ML engines, such as DataExplorer, as callable tools. The agent decides **when** to call each tool based on its reasoning, not your code logic. This chapter teaches the tool wrapping pattern, how to register and test tools, two protocols between agents and engines, and how to run an agent with a budget.

## Prerequisites

- [Chapter 2: ML to Nexus Deployment](02_ml_to_nexus.md)
- Kailash Kaizen installed (`pip install kailash-kaizen`)
- Understanding of AI agent concepts (tool use)

## Concepts

### Concept 1: Signatures Define Agent Behavior

A `Signature` declares what the agent receives (InputFields) and what it must produce (OutputFields). For an agent built from the signature, the docstring becomes the system prompt, `__intent__` describes the agent's purpose, and `__guidelines__` provide behavioral constraints. The LLM reasons about these fields -- it is never hardcoded.

- **What**: A declarative specification of agent inputs, outputs, intent, and guidelines
- **Why**: Signatures separate the agent's behavioral contract from its implementation, making agents configurable without code changes
- **How**: Subclass `Signature` with typed fields decorated with `InputField` and `OutputField`
- **When**: Every agent starts with a signature definition

### Concept 2: Tool Wrapping Pattern

ML engines become agent tools by wrapping them in async functions. The function body calls the engine. The description that you register tells the agent what the tool does. The agent decides when to call each tool based on its reasoning.

- **What**: Async functions that wrap ML engine calls for agent consumption
- **Why**: Tools are dumb data endpoints -- they fetch, compute, or store. The LLM does all the reasoning about when and why to call them
- **How**: Write an async function that calls the engine and returns a short text (JSON), then register it in a `ToolRegistry` with a name, a description and its parameters
- **When**: For every ML engine you want the agent to be able to use

### Concept 3: Two Protocols

A protocol lists the methods that a class must have. `MLToolProtocol` describes what an ML engine offers to an agent (`predict`, `get_metrics`, `get_model_info`). `AgentInfusionProtocol` describes what an agent offers to an ML engine (`suggest_model`, `suggest_features`, `interpret_results`, `interpret_drift`).

- **What**: Two lists of methods, one for each side
- **Why**: You can check with `isinstance()` whether an object has the right methods
- **How**: Write a class with those methods
- **When**: When you connect your own agent or engine to Kailash ML

> **Not a security check:** a protocol says which methods exist. It does not ask for consent, and it does not stop an unsafe call. To limit what an agent may do, use PACT governance ([Chapter 4](04_governed_pipeline.md)).

### Concept 4: Budget-Governed Agents

In production, agents need a cost budget. The `Delegate` class accepts `budget_usd`. It estimates the cost when a run ends, and refuses to start the next run if the budget is used up.

> **Not a hard limit:** one run can call the model many times, and the cost is added up only after the whole run. So a single run can cost more than `budget_usd`. The cost is also an estimate. Set a small `max_turns`, and set a spending limit in your account with the model provider. That limit works even if your code does not.
>
> **Use a new Delegate for each task.** When you reuse one, every run adds the tokens of all earlier runs again. The estimate becomes too high, and the Delegate may refuse a run too early. But a new Delegate starts at zero, so its budget does not know what earlier tasks cost. Keep your own total, as in [Cost Tracking](../03-kaizen/05_cost_tracking.md).

### Key API

| Class / Method          | Parameters                                                | Returns        | Description                              |
| ----------------------- | --------------------------------------------------------- | -------------- | ---------------------------------------- |
| `Signature`             | typed fields with `InputField` / `OutputField`            | --             | Agent behavioral contract                |
| `InputField()`          | `description: str`                                        | field          | Declare an input to the agent            |
| `OutputField()`         | `description: str`                                        | field          | Declare an expected output               |
| `ToolRegistry()`        | --                                                        | `ToolRegistry` | Holds the tools of an agent              |
| `registry.register()`   | `name`, `description`, `parameters`, `executor`           | `None`         | Add one tool                             |
| `registry.execute()`    | `name`, `arguments`                                       | `str` (async)  | Run one tool, as the agent does          |
| `Delegate()`            | `model`, `adapter`, `tools`, `budget_usd`, `system_prompt` | `Delegate`     | Autonomous agent, budget checked per run |
| `MLToolProtocol`        | --                                                        | protocol       | Methods an ML engine offers to an agent  |
| `AgentInfusionProtocol` | --                                                        | protocol       | Methods an agent offers to an ML engine  |

## Code Walkthrough

```python
import asyncio
import json
import os

import polars as pl
from dotenv import load_dotenv

load_dotenv()

from kailash_ml import DataExplorer
from kailash_ml.types import AgentInfusionProtocol, MLToolProtocol
from kaizen import InputField, OutputField, Signature
from kaizen_agents import Delegate
from kaizen_agents.delegate import ErrorEvent, TextDelta, ToolCallStart
from kaizen_agents.delegate.adapters import get_adapter_for_model
from kaizen_agents.delegate.loop import ToolRegistry
```

### Defining an Agent Signature

```python
class DataAnalystSignature(Signature):
    """You are a data analyst with access to ML tools.
    Use the available tools to explore data and build insights."""

    __intent__ = "Analyze datasets and provide actionable insights"
    __guidelines__ = [
        "Always profile data before analysis",
        "Use profile_data to look at one dataset",
        "Use compare_data to find differences between two datasets",
        "Stay within budget",
    ]

    question: str = InputField(description="Analysis question")
    dataset_name: str = InputField(description="Name of the dataset to analyze")
    analysis: str = OutputField(description="Detailed analysis with findings")
    recommendations: str = OutputField(description="Actionable recommendations")


assert "question" in DataAnalystSignature._signature_inputs
assert "analysis" in DataAnalystSignature._signature_outputs
```

The signature describes the role, what the agent receives, and what it must produce. The `__guidelines__` list guides a model, but it does not force it: a model can still skip the profiling step.

This signature is a separate example. `Delegate`, which runs the live agent below, does not read it. `Delegate` follows its own `system_prompt`, so the instruction to profile first is written there again.

### Wrap ML Engines as Tools

A tool is an async function that returns text. Here each tool calls the DataExplorer engine and returns a short JSON summary. Keep the summary short: the model reads all of it, and every token costs money.

The agent sends a dataset **name**, not the data. So it can only reach the datasets that you put in this dictionary:

```python
DATASETS = {
    "flats_2023": pl.DataFrame(
        {
            "price": [410_000.0, 455_000.0, None, 520_000.0, 398_000.0],
            "area_sqm": [67.0, 82.0, 90.0, 104.0, 65.0],
        }
    ),
    "flats_2024": pl.DataFrame(
        {
            "price": [450_000.0, 498_000.0, 560_000.0, 575_000.0, 431_000.0],
            "area_sqm": [67.0, 84.0, 93.0, 104.0, 66.0],
        }
    ),
}


async def profile_data(dataset: str) -> str:
    """Summarize each column of one dataset."""
    profile = await DataExplorer().profile(DATASETS[dataset])
    return json.dumps(
        {
            "rows": profile.n_rows,
            "columns": [
                {"name": c.name, "mean": c.mean, "missing": c.null_count}
                for c in profile.columns
            ],
        }
    )


async def compare_data(first: str, second: str) -> str:
    """Compare the column averages of two datasets."""
    means = []
    for name in (first, second):
        profile = await DataExplorer().profile(DATASETS[name])
        means.append({c.name: c.mean for c in profile.columns})
    return json.dumps(
        {column: means[1][column] - means[0][column] for column in means[0]}
    )
```

### Register the Tools

The model never sees your Python code. It sees the name, the description and the parameters, and decides from them **when** to call each tool:

```python
DATASET_NAME = {"type": "string", "enum": sorted(DATASETS)}

registry = ToolRegistry()
registry.register(
    name="profile_data",
    description="Summarize each column of one dataset",
    parameters={
        "type": "object",
        "properties": {"dataset": DATASET_NAME},
        "required": ["dataset"],
    },
    executor=profile_data,
)
registry.register(
    name="compare_data",
    description="Show how column averages change from first to second dataset",
    parameters={
        "type": "object",
        "properties": {"first": DATASET_NAME, "second": DATASET_NAME},
        "required": ["first", "second"],
    },
    executor=compare_data,
)

assert registry.tool_names == ["profile_data", "compare_data"]
```

### Test the Tools Without a Model

`execute()` is what the agent uses when the model asks for a tool. Test your tools this way first. It is free and needs no API key:

```python
async def test_tools() -> None:
    summary = json.loads(
        await registry.execute("profile_data", {"dataset": "flats_2023"})
    )
    assert summary["rows"] == 5
    price = summary["columns"][0]
    assert price["name"] == "price"
    assert price["missing"] == 1

    change = json.loads(
        await registry.execute(
            "compare_data", {"first": "flats_2023", "second": "flats_2024"}
        )
    )
    assert change["price"] > 0, "Prices went up"


asyncio.run(test_tools())
```

> **In a notebook:** `asyncio.run()` fails there, because a notebook already runs an event loop. Write `await test_tools()` instead.

### Check an Object Against a Protocol

```python
class CreditModelTools:
    """An example class with the three methods of MLToolProtocol."""

    async def predict(self, model_name, features, *, options=None):
        return {"prediction": 0, "probabilities": [0.9, 0.1], "model_version": "1"}

    async def get_metrics(self, model_name, version=None, *, options=None):
        return {"metrics": {"accuracy": 0.91}, "version": "1"}

    async def get_model_info(self, model_name, *, options=None):
        return {"name": model_name, "stage": "production"}


assert isinstance(CreditModelTools(), MLToolProtocol)
assert not isinstance(CreditModelTools(), AgentInfusionProtocol)
```

### Run the Agent with a Budget

`Delegate` runs the loop: ask the model, run the tool it chose, send the result back, repeat. Always set `budget_usd` and a small `max_turns`. One run can still go over the budget, so set a spending limit with the model provider too. `get_adapter_for_model()` picks the provider from the model name. The live call runs only if you have set a model and its API key in `.env`:

```python
live_model = os.environ.get("DEFAULT_LLM_MODEL", "")
key_names = ["OPENAI_API_KEY"]
if live_model.startswith("claude-"):
    key_names = ["ANTHROPIC_API_KEY"]
elif live_model.startswith("gemini-"):
    key_names = ["GOOGLE_API_KEY", "GEMINI_API_KEY"]


async def ask(agent: Delegate, question: str) -> None:
    """Print the tools the agent uses, then its answer."""
    async for event in agent.run(question):
        match event:
            case ToolCallStart(name=name):
                print(f"[tool {name}]")
            case TextDelta(text=text):
                print(text, end="")
            case ErrorEvent(error=error):
                raise RuntimeError(error)
    print()


if live_model and any(os.environ.get(name) for name in key_names):
    analyst = Delegate(
        model=live_model,
        adapter=get_adapter_for_model(live_model),
        tools=registry,
        system_prompt=(
            "You are a data analyst. Use the tools to answer questions. "
            "Always profile the data before you analyze it."
        ),
        max_turns=5,
        budget_usd=0.10,
    )
    asyncio.run(ask(analyst, "How did flat prices change from 2023 to 2024?"))
else:
    print("Live call skipped: set DEFAULT_LLM_MODEL and its API key in .env to try it.")
```

Pass a `ToolRegistry`, as above. `Delegate` also accepts a plain list of functions without an error, but the agent then has no tools at all.

## Common Mistakes

| Mistake                        | Correct Pattern                        | Why                                                        |
| ------------------------------ | -------------------------------------- | ---------------------------------------------------------- |
| Decision logic in tools        | Tools fetch/compute only; LLM decides  | Logic in tools is invisible to the LLM's reasoning trace   |
| Missing `budget_usd`           | Always set `budget_usd` on Delegate    | Without it, no run is ever refused for its cost            |
| Trusting `budget_usd` alone    | Also set a limit with the provider     | One run can cost more than the budget                      |
| Hardcoded tool selection       | Let the LLM choose which tools to call | Hardcoded selection defeats the purpose of agent reasoning |
| Vague tool description         | Register a clear description           | The LLM reads it to decide when to call the tool           |
| A list of functions as `tools` | Pass a `ToolRegistry`                  | The list is accepted, but the agent gets no tools          |

## Exercises

1. Define a Signature for a "Model Diagnostician" agent that takes a model name and a dataset, and outputs a diagnostic report and improvement recommendations. What `__guidelines__` would you include?
2. Write three tool wrapper functions: one for DataExplorer profiling, one for TrainingPipeline training, and one for ModelVisualizer charting. Each should be an async function that returns text. Register each one with a clear description.
3. Why should you set `budget_usd` in production, and why is it not enough alone? Calculate the worst-case output cost of an agent with 20 reasoning steps using a model that costs $0.015 per 1K output tokens, assuming 500 tokens per step.

## Key Takeaways

- Agent signatures declare inputs, outputs, intent, and guidelines -- the LLM does the reasoning
- ML engines become agent tools via async wrapper functions, registered with a clear description
- Tools are dumb data endpoints: they fetch, compute, and return. They never decide.
- MLToolProtocol and AgentInfusionProtocol list methods. They are not a security check
- Always set `budget_usd`, but one run can go over it. A limit with the model provider is the real cap
- `Delegate` follows its `system_prompt`, not a signature that you define elsewhere
- The core agent loop is: reason, call a tool, observe the result, repeat

## Next Chapter

[Chapter 4: PACT-Governed Pipeline](04_governed_pipeline.md) -- Combine PACT governance with Kaizen agents and ML engines for production-safe AI systems.
