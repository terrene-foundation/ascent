# Chapter 5: Cost Tracking and Budgets

## Overview

LLM calls cost real money, so agents need budgets. The `budget_usd` parameter of `Delegate` stops new runs after the estimated cost reaches the budget. This chapter covers how the cost is estimated, what happens when the budget is used up, and which costs a budget does **not** stop.

You can run every example without an API key. A scripted adapter stands in for the model.

## Prerequisites

- Python 3.11+ installed
- Kaizen Agents installed (`pip install kaizen-agents`; this also installs Kailash Kaizen)
- Completed [Chapter 4: LLM Providers](04_llm_providers.md)
- Understanding of Delegate basics from [Chapter 2: Delegate](02_delegate.md)

## Concepts

### Concept 1: A Budget Is Checked Between Runs

One call of `delegate.run(prompt)` is one run. When a run finishes, the Delegate adds an estimated cost to `consumed_usd`. Before the next run starts, it compares `consumed_usd` with the budget.

> **Important:** `budget_usd` is **not** a hard limit. Nothing stops a run that has already started, even if it calls the model and its tools many times. So one run can cost much more than the budget. Limit the size of a run with `max_turns`.

### Concept 2: Cost Estimation

The Delegate looks up a price by the start of the model name, and multiplies it by the number of tokens:

`(prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000`

This is an approximation. Real prices change, so check your bill. If you call `run()` several times on one Delegate, the estimate is too high, because each run adds the tokens of the whole session again. The Delegate may then refuse a run too early. Create a new Delegate for each task. A new Delegate starts at zero, so its budget does not know what earlier tasks cost. Keep your own total, as section 7 of the code shows.

### Concept 3: Costs That the Budget Does Not See

A run is only counted when it finishes and reports its tokens. These runs may cost real money, but `consumed_usd` does not change:

- a run that ends with an error
- a run that you stop early, by leaving the `async for` loop
- a run where the provider reports no token usage

So retrying a failing run in a loop is never stopped by the budget. Count your retries, and set a spending limit in your provider's account as well.

### Concept 4: The BudgetExhausted Event

When the budget is used up, `run()` does not raise an exception. It yields a `BudgetExhausted` event with `budget_usd` and `consumed_usd`, and does not call the model. `run_sync()` raises `RuntimeError` instead.

### Concept 5: Budget Validation

A budget must be finite and non-negative. `NaN`, `Inf` and negative values raise `ValueError` when you create the Delegate. Zero is valid: the first run is refused. Without `budget_usd`, spending is unlimited.

## Key API

| Method / Property           | Type              | Description                                       |
| --------------------------- | ----------------- | ------------------------------------------------- |
| `Delegate(budget_usd=X)`    | `float` or `None` | Set the budget; `None` = unlimited                |
| `Delegate(max_turns=N)`     | `int`             | Limit how often one run may call the model        |
| `delegate.budget_usd`       | `float` or `None` | The budget                                        |
| `delegate.consumed_usd`     | `float`           | Estimated cost; too high if you reuse a Delegate  |
| `delegate.budget_remaining` | `float` or `None` | Budget left, never below zero                     |
| `BudgetExhausted`           | event             | The run was refused because the budget is used up |

## Code Walkthrough

```python
from __future__ import annotations

import asyncio
import math

from kaizen_agents import Delegate
from kaizen_agents.delegate import BudgetExhausted, ErrorEvent, TurnComplete
from kaizen_agents.delegate.adapters import StreamEvent

# Cost is estimated from the start of the model name. This made-up name
# selects the "claude-" prices. It is never sent to a provider.
DEMO_MODEL = "claude-example"


class ScriptedAdapter:
    """Replays a fixed reply and reports a fixed number of tokens."""

    def __init__(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        self.calls = 0

    async def stream_chat(self, messages, tools=None, **options):
        self.calls += 1
        yield StreamEvent(event_type="text_delta", content="Done.", delta_text="Done.")
        yield StreamEvent(event_type="done", content="Done.", usage=self.usage)


async def collect(delegate: Delegate, prompt: str) -> list:
    """Run the Delegate and return all its events."""
    return [event async for event in delegate.run(prompt)]


# ── 1. Budget-tracked Delegate ──────────────────────────────────────
# budget_usd sets a budget in US dollars. Three properties show its state.
# It is not a hard limit (see sections 3 and 4).

delegate = Delegate(
    model=DEMO_MODEL,
    adapter=ScriptedAdapter(prompt_tokens=1000, completion_tokens=500),
    budget_usd=1.0,
)

assert delegate.budget_usd == 1.0
assert delegate.consumed_usd == 0.0, "Starts at zero"
assert delegate.budget_remaining == 1.0

# ── 2. How cost is estimated ────────────────────────────────────────
# When a run finishes, the Delegate turns its tokens into an estimated cost.
# This is an approximation for budgets, not billing data.
#
# For "claude-" names the table says $3 per 1M input tokens and $15 per
# 1M output tokens. So 1000 prompt tokens + 500 completion tokens cost:
#   input  = 1000 / 1_000_000 * $3  = $0.0030
#   output =  500 / 1_000_000 * $15 = $0.0075
#   total  = $0.0105


def estimate_cost(prompt_tokens: int, completion_tokens: int) -> float:
    """The Delegate's sum, written out for the "claude-" prices."""
    return (prompt_tokens * 3.0 + completion_tokens * 15.0) / 1_000_000


events = asyncio.run(collect(delegate, "Summarise this report."))
assert isinstance(events[-1], TurnComplete)

assert math.isclose(delegate.consumed_usd, 0.0105)
assert math.isclose(delegate.consumed_usd, estimate_cost(1000, 500))
assert math.isclose(delegate.budget_remaining, 1.0 - 0.0105)

# Note: use a new Delegate for each task if you need this figure to be
# accurate. When you call run() again on the same Delegate, it adds the
# token total of the whole session again, not only the new tokens. The
# estimate is then higher than the real cost. But a new Delegate starts at
# zero, so keep your own total for all tasks (section 7).

reused = Delegate(
    model=DEMO_MODEL,
    adapter=ScriptedAdapter(prompt_tokens=1000, completion_tokens=500),
    budget_usd=1.0,
)
for _ in range(2):
    asyncio.run(collect(reused, "Same question"))
assert math.isclose(reused.consumed_usd, 0.0315), "Two runs cost only $0.0210"

# ── 3. BudgetExhausted event ────────────────────────────────────────
# The budget is compared with the cost of the runs that have FINISHED.
# So the run that crosses the limit still completes, and may cost more than
# the budget. The next run is refused before the model is called.

adapter = ScriptedAdapter(prompt_tokens=1000, completion_tokens=500)
small = Delegate(model=DEMO_MODEL, adapter=adapter, budget_usd=0.01)

first = asyncio.run(collect(small, "First question"))
assert isinstance(first[-1], TurnComplete), "Completes, although it costs $0.0105"
assert small.consumed_usd > small.budget_usd
assert small.budget_remaining == 0.0, "Never goes below zero"

second = asyncio.run(collect(small, "Second question"))
assert len(second) == 1
assert isinstance(second[0], BudgetExhausted)
assert second[0].budget_usd == 0.01
assert math.isclose(second[0].consumed_usd, 0.0105)
assert adapter.calls == 1, "The model was not called again"

# run() reports this as an event. run_sync() raises RuntimeError instead.
try:
    small.run_sync("Third question")
    assert False, "run_sync() should raise when the budget is used up"
except RuntimeError as e:
    assert "Budget exhausted" in str(e)

# ── 4. Costs that the budget does not see ───────────────────────────
# A run is only counted when it finishes and reports its tokens. These runs
# may cost real money, but consumed_usd does not change:
#   - a run that ends with an error
#   - a run that you stop early, by leaving the "async for" loop
#   - a run where the provider reports no token usage
# So a budget is a help, not a guarantee. Set a spending limit in your
# provider's account as well.


class FailingAdapter(ScriptedAdapter):
    """Sends some text, then breaks, like a lost connection."""

    async def stream_chat(self, messages, tools=None, **options):
        self.calls += 1
        yield StreamEvent(event_type="text_delta", content="Do", delta_text="Do")
        raise ConnectionError("Connection lost")


failing = FailingAdapter(prompt_tokens=1000, completion_tokens=500)
unlucky = Delegate(model=DEMO_MODEL, adapter=failing, budget_usd=0.01)
for _ in range(3):
    failed_run = asyncio.run(collect(unlucky, "Question"))
    assert isinstance(failed_run[-1], ErrorEvent)

assert failing.calls == 3, "The model was called three times"
assert unlucky.consumed_usd == 0.0, "None of it was counted"


async def stop_early(delegate: Delegate) -> None:
    """Read the first event, then leave the loop."""
    async for _ in delegate.run("Question"):
        break


impatient = Delegate(
    model=DEMO_MODEL,
    adapter=ScriptedAdapter(prompt_tokens=1000, completion_tokens=500),
    budget_usd=0.01,
)
asyncio.run(stop_early(impatient))
assert impatient.consumed_usd == 0.0, "Not counted either"

# ── 5. No budget = unlimited ────────────────────────────────────────

unlimited = Delegate(model=DEMO_MODEL, adapter=adapter)
assert unlimited.budget_usd is None, "No budget cap"
assert unlimited.budget_remaining is None

# ── 6. Budget validation ────────────────────────────────────────────
# Budget must be finite and non-negative

try:
    Delegate(model=DEMO_MODEL, adapter=adapter, budget_usd=-0.01)
    assert False, "Negative budget should fail"
except ValueError as e:
    assert "non-negative" in str(e)

try:
    Delegate(model=DEMO_MODEL, adapter=adapter, budget_usd=float("nan"))
    assert False, "NaN budget should fail"
except ValueError as e:
    assert "finite" in str(e)

# A zero budget is valid. The first run is refused straight away.
zero_budget = Delegate(model=DEMO_MODEL, adapter=adapter, budget_usd=0.0)
refused = asyncio.run(collect(zero_budget, "Hello"))
assert isinstance(refused[0], BudgetExhausted)

# ── 7. Production pattern: keep your own total ──────────────────────
# In production, create a new Delegate per request. Each one starts at zero
# and runs once, so its budget_usd would never refuse a request. Keep your own
# total for all requests, and check it before each one.
#
# This is a help, not a hard limit. The request that crosses the limit still
# completes, and so do requests that run at the same time. Limit the size of a
# single run with max_turns. A real app keeps the total in a database, because
# a variable is lost when the program stops.

TOTAL_BUDGET_USD = 0.003
total_spent_usd = 0.0


async def handle_request(prompt: str) -> str:
    """Answer one request, unless the total budget is used up."""
    global total_spent_usd
    if total_spent_usd >= TOTAL_BUDGET_USD:
        return "The total budget is used up"
    request_delegate = Delegate(
        model=DEMO_MODEL,
        adapter=ScriptedAdapter(prompt_tokens=200, completion_tokens=100),
        max_turns=5,
    )
    answer = "No answer"
    async for event in request_delegate.run(prompt):
        if isinstance(event, TurnComplete):
            answer = event.text
    total_spent_usd += request_delegate.consumed_usd
    return answer


# Each request costs an estimated $0.0021. The second one crosses the limit
# and still completes. The third one is refused.
answers = [asyncio.run(handle_request("Hello")) for _ in range(3)]
assert answers == ["Done.", "Done.", "The total budget is used up"]
assert math.isclose(total_spent_usd, 0.0042)

print("PASS: 03-kaizen/05_cost_tracking")
```

### Step-by-Step Explanation

1. **Budget-tracked Delegate**: `consumed_usd` starts at zero. The model name `claude-example` is made up. It only selects the prices.

2. **Cost estimation**: 1000 prompt tokens and 500 completion tokens cost an estimated $0.0105 at the `claude-` prices.

3. **BudgetExhausted**: The budget is $0.01. The first run costs $0.0105 and still completes. The second run is refused before the model is called.

4. **Costs that are not counted**: Three runs fail after the model was called, and `consumed_usd` stays at zero. The same happens when you leave the loop early.

5. **Unlimited delegates**: Without `budget_usd`, nothing is refused.

6. **Validation**: Negative and `NaN` budgets raise `ValueError`. A zero budget refuses the first run.

7. **Production pattern**: Create a new Delegate for each request, with `max_turns`. Add its cost to your own total, and check that total before the next request.

The script starts its async functions with `asyncio.run()`. That does not work in a Jupyter cell, because a cell already runs an event loop. There, write `await collect(delegate, "...")` directly.

## Common Mistakes

| Mistake                                      | Correct Pattern                                        | Why                                                                |
| -------------------------------------------- | ------------------------------------------------------ | ------------------------------------------------------------------ |
| Treating `budget_usd` as a hard limit        | Also set `max_turns`, and a limit at your provider     | The budget is only checked before a run starts                     |
| Retrying a failing run until it works        | Stop after a fixed number of tries                     | Failed runs are not counted, so the budget never stops them        |
| Reusing a Delegate across requests           | Create a new Delegate per request                      | The runs share one budget, and the estimate becomes too high       |
| Expecting a new Delegate to know past costs  | Keep your own total for all requests                   | Each new Delegate starts at zero                                   |
| Catching `BudgetExhausted` with `except`     | Check `isinstance(event, BudgetExhausted)` in the loop | It is an event, not an exception                                   |
| Using cost estimates for billing             | Use your provider's billing data                       | Estimates are approximations                                       |

## Exercises

1. Change the scripted adapter to report 10,000 completion tokens. What does one run cost? Check your answer with `consumed_usd`.

2. Write a function that retries a failing run at most three times and then gives up. Test it with `FailingAdapter`.

3. A Claude model uses 1000 prompt tokens and 500 completion tokens per run. If you create a new Delegate for every run, how many runs can you pay for with $1.00?

## Key Takeaways

- `budget_usd` stops new runs after the estimated cost reaches the budget
- It does not stop a run that has started: limit that with `max_turns`
- Failed runs, runs you stop early, and runs without token usage are not counted
- `BudgetExhausted` is an event, not an exception; `run_sync()` raises `RuntimeError`
- Create one Delegate per request, and keep your own total for all requests
- Set a spending limit in your provider's account as well

## Next Chapter

[Chapter 6: Structured Output](06_structured_output.md) -- Define structured output schemas for agent responses using typed Signature fields.
