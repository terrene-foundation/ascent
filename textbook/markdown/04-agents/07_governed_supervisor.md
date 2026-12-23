# Chapter 7: Governed Supervisor

## Overview

The **GovernedSupervisor** orchestrates multi-agent execution under PACT governance. It holds the budget, the data clearance level, the list of allowed tools and the audit trail in one place. It checks the budget before each piece of work starts. Your own code must respect the tool list and limit what one piece of work can spend. This chapter teaches you the three-layer progressive API, constraint envelopes, governance subsystems, and the `SupervisorResult` dataclass.

## Prerequisites

- Python 3.11+ installed
- Kaizen Agents installed (`pip install kaizen-agents`; this also installs Kailash Kaizen)
- Completion of Chapters 1-6 (all individual agent types)
- Familiarity with async/await and `asyncio.run()`

## Concepts

### Concept 1: Progressive Disclosure (Three Layers)

GovernedSupervisor hides its full 20-concept surface area behind three progressive layers. Layer 1 requires only a model and budget. Layer 2 adds tools, clearance, and thresholds. Layer 3 exposes the full governance subsystems. This means beginners can start with two parameters while experts access everything.

- **What**: A three-tier API where each layer reveals more configuration options
- **Why**: Multi-agent governance is inherently complex -- progressive disclosure prevents beginners from drowning in options
- **How**: Layer 1: `GovernedSupervisor(model, budget_usd)`. Layer 2: add `tools`, `data_clearance`, `warning_threshold`. Layer 3: access `.audit`, `.budget`, `.accountability` directly
- **When**: Start at Layer 1, escalate to Layer 2 when you need tool restrictions or clearance, Layer 3 for programmatic governance inspection

### Concept 2: PACT Default-Deny

PACT governance follows a default-deny model: an empty tools list, `PUBLIC` clearance and a $1 budget. You raise a setting only when you need to. This is the opposite of an "allow all, restrict later" approach.

These are settings, not locks. In this version the supervisor does **not** filter sensitive data out of the context you give it: your `execute_node` callback receives all of it, even with `PUBLIC` clearance. Your application must remove sensitive data before it calls `run()`.

- **What**: A governance model where the settings start strict and you loosen them on purpose
- **Why**: A strict starting point makes every extra permission a clear decision in your code
- **How**: Empty `tools=[]`, `ConfidentialityLevel.PUBLIC`, minimal `budget_usd` are the defaults
- **When**: Always -- this is the foundation of PACT governance, not an option

### Concept 3: Constraint Envelope

The constraint envelope holds the configured limits: financial (budget), operational (allowed tools), temporal (working hours, empty by default) and the clearance level. `timeout_seconds` is not part of it. It is returned as a deep copy each time, ensuring consumers cannot mutate the supervisor's internal state.

- **What**: A copy of all constraints governing agent execution
- **Why**: Centralizing constraints in one object makes it possible to inspect, serialize, and audit the full operating envelope
- **How**: `supervisor.envelope` returns a deep copy with sections such as `.financial`, `.operational` and `.temporal`, plus `.confidentiality_clearance`
- **When**: Use for inspection, logging, or passing constraints to child agents

### Concept 4: Governance Subsystems

Layer 3 exposes eight governance subsystems as read-only proxies: audit trail, budget tracker, accountability tracker, cascade manager, clearance enforcer, dereliction detector, bypass manager, and vacancy manager. Each proxy allows query methods but blocks mutation.

- **What**: Read-only views into the internal governance machinery
- **Why**: Observability without risk -- you can inspect any governance state without accidentally modifying it
- **How**: `supervisor.audit`, `supervisor.budget`, `supervisor.accountability`, etc.
- **When**: For monitoring dashboards, compliance reports, post-run analysis

### Concept 5: SupervisorResult

`SupervisorResult` is a frozen dataclass returned by `supervisor.run()`. It contains the execution outcome, per-task results, budget consumption, audit trail, events, and plan. Frozen means that its fields cannot be replaced after execution.

- **What**: A frozen dataclass capturing the complete outcome of a supervised run
- **Why**: A frozen result prevents accidental changes, such as setting `success` by mistake
- **How**: Access fields like `result.success`, `result.budget_consumed`, `result.audit_trail`
- **When**: Always -- every `supervisor.run()` returns a `SupervisorResult`

### Key API

| Class / Method                 | Parameters                                                       | Returns              | Description                                 |
| ------------------------------ | ---------------------------------------------------------------- | -------------------- | ------------------------------------------- |
| `GovernedSupervisor()`         | `model`, `budget_usd`, `tools`, `data_clearance`, ...            | `GovernedSupervisor` | Create a governed supervisor                |
| `supervisor.run()`             | `task: str`, `execute_node: Callable = None`                     | `SupervisorResult`   | Execute a task under governance (async)     |
| `supervisor.envelope`          | --                                                               | `Envelope` (copy)    | Get the constraint envelope (deep copy)     |
| `supervisor.record_tool_use()` | `tool: str`, `params: dict`, `blocked: bool`, `reason: str`      | `None`               | Record a tool invocation in the audit trail |
| `supervisor.record_cost()`     | `amount: float`, `source: str`                                   | `None`               | Record a cost against the session budget    |
| `SupervisorResult()`           | `success`, `results`, `budget_consumed`, `budget_allocated`, ... | `SupervisorResult`   | Frozen execution outcome                    |
| `supervisor.audit`             | --                                                               | Read-only proxy      | Audit trail subsystem                       |
| `supervisor.budget`            | --                                                               | Read-only proxy      | Budget tracker subsystem                    |

## Code Walkthrough

### Imports and Setup

```python
from __future__ import annotations

import asyncio
import math
import os

from dotenv import load_dotenv

load_dotenv()

from kaizen_agents import GovernedSupervisor, SupervisorResult
from kaizen_agents.supervisor import HoldRecord
from kailash.trust import ConfidentialityLevel

# "offline-demo" is only a label for when no model is configured.
model = os.environ.get("DEFAULT_LLM_MODEL", "offline-demo")
```

`GovernedSupervisor` and `SupervisorResult` are top-level exports from `kaizen_agents`. `ConfidentialityLevel` comes from the Kailash trust module and defines PACT data clearance levels.

### Layer 1: Minimal Instantiation

```python
supervisor = GovernedSupervisor(
    model=model,
    budget_usd=10.0,
)

assert isinstance(supervisor, GovernedSupervisor)
assert supervisor.model == model
assert supervisor.tools == [], "Default-deny: no tools allowed"
assert supervisor.clearance_level == ConfidentialityLevel.PUBLIC
```

Two parameters. Everything else gets PACT defaults: no tools (default-deny), PUBLIC clearance, no special thresholds. This is the entry point for beginners.

### Layer 2: Configured Supervisor

```python
configured = GovernedSupervisor(
    model=model,
    budget_usd=25.0,
    tools=["read_file", "grep", "write_report"],
    data_clearance="restricted",
    warning_threshold=0.70,
    timeout_seconds=600.0,
    max_children=15,
    max_depth=3,
    policy_source="governance@example.com",
)

assert configured.tools == ["read_file", "grep", "write_report"]
assert configured.clearance_level == ConfidentialityLevel.RESTRICTED
assert len(configured.tools) == 3
```

Layer 2 adds operational configuration: which tools are allowed, the clearance level, when to warn about budget consumption, how long a held decision may stay open (`timeout_seconds`), and who is responsible for the policy (`policy_source`).

### Budget Validation

```python
try:
    GovernedSupervisor(model=model, budget_usd=-1.0)
    assert False, "Negative budget should raise ValueError"
except ValueError:
    pass

try:
    GovernedSupervisor(model=model, budget_usd=float("inf"))
    assert False, "Infinite budget should raise ValueError"
except ValueError:
    pass

try:
    GovernedSupervisor(model=model, budget_usd=float("nan"))
    assert False, "NaN budget should raise ValueError"
except ValueError:
    pass
```

PACT governance strictly validates financial constraints. Negative, infinite, and NaN budgets are all rejected with `ValueError`. This prevents accidental creation of unconstrained supervisors.

### Timeout Validation

```python
try:
    GovernedSupervisor(model=model, timeout_seconds=0)
    assert False, "Zero timeout should raise ValueError"
except ValueError:
    pass

try:
    GovernedSupervisor(model=model, timeout_seconds=-10)
    assert False, "Negative timeout should raise ValueError"
except ValueError:
    pass
```

Timeouts must be positive. Zero and negative values are rejected -- but this setting does **not** stop a slow run. It sets how long a held decision may stay open, and the supervisor cuts it to 300 seconds, so 600 becomes 300. To limit a run, put `asyncio.timeout()` around it, as shown below.

### Data Clearance Levels

```python
clearance_mapping = {
    "public": ConfidentialityLevel.PUBLIC,
    "internal": ConfidentialityLevel.RESTRICTED,
    "restricted": ConfidentialityLevel.RESTRICTED,
    "confidential": ConfidentialityLevel.CONFIDENTIAL,
    "secret": ConfidentialityLevel.SECRET,
    "top_secret": ConfidentialityLevel.TOP_SECRET,
}

for name, expected_level in clearance_mapping.items():
    s = GovernedSupervisor(model=model, data_clearance=name)
    assert s.clearance_level == expected_level, f"{name} -> {expected_level}"

# Invalid clearance raises ValueError
try:
    GovernedSupervisor(model=model, data_clearance="invalid")
    assert False, "Invalid clearance should raise ValueError"
except ValueError:
    pass
```

The supervisor maps user-friendly string names to PACT `ConfidentialityLevel` enum values. Invalid clearance names are rejected. Note that `"internal"` and `"restricted"` both map to `RESTRICTED`. Setting a level does not filter any data.

### Constraint Envelope

```python
envelope = supervisor.envelope
assert envelope is not None
assert envelope.financial is not None
assert envelope.financial.max_spend_usd == 10.0

# Deep copy: mutations do not affect the supervisor
envelope_copy = supervisor.envelope
assert envelope_copy is not envelope, "Deep copy each time"
```

The envelope is a comprehensive snapshot of all constraints. Each access returns a fresh deep copy -- you can safely modify or serialize it without affecting the supervisor's internal state.

### Layer 3: Governance Subsystems

```python
# Audit trail
audit = supervisor.audit
assert audit is not None

# Budget tracker
budget = supervisor.budget
snapshot = budget.get_snapshot("root")
assert snapshot is not None, "Root budget is always allocated"

# Accountability tracker
accountability = supervisor.accountability
assert accountability is not None

# Cascade manager
cascade = supervisor.cascade
assert cascade is not None

# Clearance enforcer
clearance = supervisor.clearance
assert clearance is not None

# Dereliction detector
dereliction = supervisor.dereliction
assert dereliction is not None

# Bypass manager
bypass = supervisor.bypass_manager
assert bypass is not None

# Vacancy manager
vacancy = supervisor.vacancy
assert vacancy is not None
```

Eight governance subsystems, each exposed as a read-only proxy. Query methods work; mutation methods are blocked. This enables deep inspection without risk.

### SupervisorResult

```python
result = SupervisorResult(
    success=True,
    results={"task-0": "Analysis complete"},
    budget_consumed=2.50,
    budget_allocated=10.0,
)

assert result.success is True
assert result.results["task-0"] == "Analysis complete"
assert result.budget_consumed == 2.50
assert result.budget_allocated == 10.0
assert result.audit_trail == [], "Empty by default"
assert result.events == [], "Empty by default"
assert result.modifications == [], "Empty by default"

# SupervisorResult is frozen (immutable after construction)
try:
    result.success = False  # type: ignore[misc]
    assert False, "Frozen dataclass should not allow mutation"
except AttributeError:
    pass
```

`SupervisorResult` is a frozen dataclass -- after construction, no field can be replaced. The lists and dictionaries inside it can still be changed, so do not treat it as proof against tampering. The result includes per-task outputs, budget tracking, audit trail, events, and modifications.

### Dry Run with Default Executor

```python
async def _dry_run():
    s = GovernedSupervisor(model=model, budget_usd=5.0)
    result = await s.run("Analyze the codebase for security issues")
    assert isinstance(result, SupervisorResult)
    assert result.success is True, "Dry run always succeeds"
    assert result.budget_consumed == 0.0, "No-op executor has zero cost"
    assert len(result.audit_trail) > 0, "Audit trail recorded"
    assert result.plan is not None, "Plan was built"
    return result


dry_result = asyncio.run(_dry_run())
assert dry_result.success is True
```

When no `execute_node` callback is provided, the supervisor uses a default no-op executor. This is useful for plan validation -- you can see what the supervisor would do without actually executing anything. The audit trail is still recorded. `asyncio.run()` works in a script. In a Jupyter notebook, use `await _dry_run()` instead.

### Custom Executor and the Budget

```python
async def costly_executor(spec, inputs):
    # A real callback would call a model here. We only pretend to spend $5.
    assert spec.tool_ids == ["read_file"], "The allowed tools are passed on"
    return {"result": "report", "cost": 5.0}


async def _budget_run():
    s = GovernedSupervisor(model=model, budget_usd=1.0, tools=["read_file"])
    first = await s.run("Analyze and report", execute_node=costly_executor)
    second = await s.run("Analyze again", execute_node=costly_executor)
    return first, second


first_run, second_run = asyncio.run(_budget_run())

# The first run spent $5 of a $1 budget, and still counts as a success
assert first_run.success is True
assert first_run.budget_consumed == 5.0
assert first_run.budget_allocated == 1.0

# Only the next run is held back
assert second_run.success is False
assert second_run.results == {}
```

For real work, pass an async callback as `execute_node`. It receives the task description in `spec.description` and the allowed tools in `spec.tool_ids`. It returns its result and what it cost.

**Important:** the supervisor checks the budget before a node starts. It cannot stop a node that is already running. Here the first run spends $5 of a $1 budget and still counts as a success. Only the next run is held back. The supervisor also does not block tools inside your callback. Your callback must keep to `spec.tool_ids` and limit its own spending.

### Sensitive Data and Time Limits

```python
async def slow_executor(spec, inputs):
    await asyncio.sleep(0.2)
    return {"result": sorted(inputs)}


async def _unprotected_run():
    s = GovernedSupervisor(model=model, data_clearance="public", timeout_seconds=0.01)
    context = {"team": "Sales", "salary": 9000}
    return await s.run("Describe the team", context, slow_executor)


unprotected = asyncio.run(_unprotected_run())
assert unprotected.success is True, "Not stopped after 0.01 seconds"
assert list(unprotected.results.values()) == [
    ["salary", "team"]
], "Salary was passed on"

# So protect the data and the time yourself: pass on only the fields that are
# public, and put asyncio.timeout() around the run.

PUBLIC_FIELDS = {"team"}


async def _protected_run(seconds: float):
    s = GovernedSupervisor(model=model, data_clearance="public")
    context = {"team": "Sales", "salary": 9000}
    public = {key: value for key, value in context.items() if key in PUBLIC_FIELDS}
    async with asyncio.timeout(seconds):
        return await s.run("Describe the team", public, slow_executor)


protected = asyncio.run(_protected_run(seconds=30))
assert list(protected.results.values()) == [["team"]], "Only public data"

try:
    asyncio.run(_protected_run(seconds=0.05))
    assert False, "Should have raised TimeoutError"
except TimeoutError:
    print("The slow run was stopped")
```

The first run shows what the supervisor does not do. It has `PUBLIC` clearance and a timeout of 0.01 seconds, but the callback still receives the salary and runs to the end. The second version protects both: it passes on only the fields that are public, and `asyncio.timeout()` raises `TimeoutError` if the run takes too long. (`asyncio.timeout()` can only stop code while it waits at an `await`. In a Jupyter notebook, use `await` instead of `asyncio.run()`.)

### Tool Use and Cost Recording

```python
supervisor.record_tool_use("read_file", {"path": "/src/main.py"})
supervisor.record_tool_use(
    "grep", {"pattern": "TODO"}, blocked=True, reason="not in allowed tools"
)

audit_entries = supervisor.audit.to_list()
assert len(audit_entries) > 0, "Tool use recorded in audit trail"

supervisor.record_cost(1.50, source="llm_tokens")
budget_snap = supervisor.budget.get_snapshot("root")
assert budget_snap.consumed >= 1.50

# Invalid costs are ignored, with a logged warning (safety guard)
supervisor.record_cost(-1.0, source="invalid")
supervisor.record_cost(float("inf"), source="invalid")
supervisor.record_cost(float("nan"), source="invalid")
assert supervisor.budget.get_snapshot("root").consumed == 1.50
```

External code (CLI, entrypoints) can record tool invocations and costs in the supervisor's audit trail and budget tracker. Blocked tool uses are recorded with a reason. Invalid cost amounts (negative, infinite, NaN) are ignored, with a logged warning, as a safety guard.

## Common Mistakes

| Mistake                                           | Correct Pattern                                         | Why                                                                                           |
| ------------------------------------------------- | ------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| Not setting `budget_usd` (or setting it too high) | Start with a conservative budget and increase as needed | Unconstrained budgets defeat the purpose of governance                                        |
| Forgetting that `tools=[]` is default-deny        | Explicitly list all tools the supervisor needs          | The list is empty by default. It is passed to your callback, which must keep to it      |
| Mutating the envelope object                      | Treat `supervisor.envelope` as read-only                | Each access returns a deep copy, so mutations are lost and give a false sense of state change |
| Expecting the budget to stop a running task | Limit spending inside your `execute_node` callback | The budget is checked before a node starts, so one node can spend more than the whole budget |
| Trusting `data_clearance` to hide data      | Pass only allowed fields to `run()`                | The whole context reaches your callback, whatever the clearance level                       |
| Trusting `timeout_seconds` to end a run     | `async with asyncio.timeout(30):`                  | The setting does not stop a running callback                                                |
| Using `run()` synchronously                       | `asyncio.run(supervisor.run(task))`                     | `run()` is async -- call it with `await` or `asyncio.run()`                                   |

## Exercises

1. Create a `GovernedSupervisor` at Layer 1 (model + budget only). Verify that `tools` is empty and `clearance_level` is `PUBLIC`. Then create a Layer 2 supervisor with three tools and `"confidential"` clearance -- verify the tools list and clearance level.
2. Write a test that attempts to create supervisors with invalid budgets (-1, infinity, NaN) and invalid timeouts (0, -10). Verify that all six raise `ValueError`.
3. Run a dry run with `asyncio.run()` and inspect the returned `SupervisorResult`. What fields are present? Is the audit trail empty or populated?

## Key Takeaways

- `GovernedSupervisor` orchestrates multi-agent execution under PACT governance
- Three progressive layers: minimal (model + budget), configured (tools + clearance), advanced (subsystems)
- PACT default-deny: empty tools, PUBLIC clearance, minimal budget -- but your code must enforce tools, data access and time limits
- Budget, timeout, and clearance are strictly validated -- no negative, infinite, or invalid values
- `SupervisorResult` is frozen, so its fields cannot be replaced by accident
- Eight governance subsystems are exposed as read-only proxies for deep inspection

## Next Chapter

[Chapter 8: Pipeline Composition](08_pipeline.md) -- Compose agents into multi-agent pipelines using sequential, router, parallel, and ensemble patterns.
