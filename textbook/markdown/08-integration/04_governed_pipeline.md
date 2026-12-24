# Chapter 4: PACT-Governed Pipeline

## Overview

In production, AI agents must operate within governance boundaries. **PACT** (the governance framework) wraps Kaizen agents with clearance checks, budget limits, and action restrictions. The pattern is: describe the organization to a GovernanceEngine, set one role's clearance and envelope, and run every tool through a PactGovernedAgent, which asks the engine first. A GovernedSupervisor then runs the work and tracks the budget. This chapter builds a small pipeline that you can run without an API key.

## Prerequisites

- [Chapter 3: Agent with ML Tools](03_agent_with_tools.md)
- Familiarity with PACT concepts from the PACT section (D/T/R addressing, clearance, envelopes)

## Concepts

### Concept 1: The Governance + Agent Pattern

Four parts work together:

```
GovernanceEngine      holds the organization, clearances and envelopes
GovernanceContext     a read-only copy of one role's limits
PactGovernedAgent     checks every tool call with the engine first
GovernedSupervisor    runs the work and tracks the budget
```

- **What**: A pattern that puts an agent inside limits that people set
- **Why**: Without governance, agents can access data above their clearance, exceed budgets, and modify their own constraints
- **How**: Create the engine, set the role's clearance and envelope, and register each tool with a `PactGovernedAgent`
- **When**: Every production agent deployment

> **Not a total budget:** the engine looks at one action at a time, and uses the cost that you declare. Many small actions can together cost more than the limit. So keep your own total.

### Concept 2: GovernanceContext Is Frozen

Agents receive a `GovernanceContext`, **not** a `GovernanceEngine`. The context is a frozen snapshot of the agent's envelope, clearance, and allowed actions. Because it is frozen, agents cannot escalate their own privileges, widen their envelope, or modify organizational structure.

- **What**: An immutable snapshot of governance constraints for a specific role
- **Why**: If agents could access the engine, they could call `grant_clearance()` or `set_role_envelope()` on themselves
- **How**: `engine.get_context(role_address="D1-R1-T1-R1-R1", posture=TrustPosture.SUPERVISED)`
- **When**: Before handing any governance information to an agent

### Concept 3: PactGovernedAgent and GovernedSupervisor

`PactGovernedAgent` asks the engine **before** a tool runs. There are three answers: the tool runs, the action is held for a person (`GovernanceHeldError`), or it is blocked (`GovernanceBlockedError`). A tool that nobody registered is blocked too.

`GovernedSupervisor` runs a piece of work with its own budget, tool list and data clearance, and keeps an audit trail. It does not read the limits in your `GovernanceEngine`. So call the tools through the `PactGovernedAgent`, as Step 7 does.

### Concept 4: D/T/R Addressing

PACT uses Department/Team/Role addressing to locate entities in the organizational hierarchy. Every D and T is followed by the R that heads it. Addresses like `D1-R1-T1-R1` identify specific positions. The `Address` class parses and validates these strings.

### Key API

| Class / Method         | Parameters                                          | Returns              | Description                              |
| ---------------------- | --------------------------------------------------- | -------------------- | ---------------------------------------- |
| `Address.parse()`      | `address_str: str`                                  | `Address`            | Parse a D/T/R address string             |
| `address.depth`        | --                                                  | `int`                | Number of parts (a property, no brackets) |
| `GovernanceEngine()`   | `org_def` or `compiled_org`                         | `GovernanceEngine`   | Create the governance decision engine    |
| `PactGovernedAgent()`  | `engine`, `role_address`, `posture`                 | `PactGovernedAgent`  | Check every tool call before it runs     |
| `agent.register_tool()` | `action_name`, `cost`                               | `None`               | Allow a tool to be checked and run       |
| `agent.execute_tool()` | `action_name`, `_tool_fn`                           | tool result          | Ask the engine, then run the tool        |
| `agent.context`        | --                                                  | `GovernanceContext`  | The agent's frozen limits                |
| `GovernedSupervisor()` | `model`, `budget_usd`, `tools`, `data_clearance`    | `GovernedSupervisor` | Run work with a budget and audit trail   |

## Code Walkthrough

### Step 1: Imports

```python
import asyncio
import os

import polars as pl
from dotenv import load_dotenv

load_dotenv()

from kailash.trust import ConfidentialityLevel, TrustPosture
from kailash.trust.pact import (
    Address,
    GovernanceBlockedError,
    GovernanceEngine,
    GovernanceHeldError,
    KnowledgeItem,
    PactGovernedAgent,
    RoleClearance,
    RoleDefinition,
    RoleEnvelope,
    VettingStatus,
)
from kailash.trust.pact.config import (
    ConstraintEnvelopeConfig,
    DepartmentConfig,
    FinancialConstraintConfig,
    OperationalConstraintConfig,
    OrgDefinition,
    TeamConfig,
)
from kailash_ml import DataExplorer
from kaizen_agents import GovernedSupervisor
```

### Step 2: Describe the Organization

```python
org = OrgDefinition(
    org_id="ml-platform",
    name="ML Platform",
    departments=[DepartmentConfig(department_id="data-science", name="Data Science")],
    teams=[TeamConfig(id="ml-eng", name="ML Engineering", workspace="ws")],
    roles=[
        RoleDefinition(
            role_id="head-ds",
            name="Head of Data Science",
            is_primary_for_unit="data-science",
        ),
        RoleDefinition(
            role_id="ml-agent",
            name="Senior ML Engineer (agent)",
            reports_to_role_id="head-ds",
            is_primary_for_unit="ml-eng",
        ),
    ],
)

engine = GovernanceEngine(org)

AGENT = "D1-R1-T1-R1"  # Department 1, its head, team 1, its head
addr = Address.parse(AGENT)
assert addr.depth == 4
assert engine.get_node(AGENT).name == "Senior ML Engineer (agent)"
```

### Step 3: Set the Agent's Clearance and Envelope

The envelope controls actions and money. Here training costs above 20 USD need a person's approval.

```python
engine.grant_clearance(
    AGENT,
    RoleClearance(
        role_address=AGENT,
        max_clearance=ConfidentialityLevel.CONFIDENTIAL,
        vetting_status=VettingStatus.ACTIVE,
    ),
)
engine.set_role_envelope(
    RoleEnvelope(
        id="re-ml-agent",
        defining_role_address="D1-R1",  # The head of the department decides
        target_role_address=AGENT,
        envelope=ConstraintEnvelopeConfig(
            id="env-ml-agent",
            confidentiality_clearance=ConfidentialityLevel.CONFIDENTIAL,
            financial=FinancialConstraintConfig(
                max_spend_usd=50.0,
                requires_approval_above_usd=20.0,
            ),
            operational=OperationalConstraintConfig(
                allowed_actions=["profile_data", "train_model"],
                blocked_actions=["delete_model"],
            ),
        ),
    )
)
```

### Step 4: Register the Tools

Give each tool its expected cost in USD. The engine compares that cost with the envelope before the tool runs. It does not measure the real cost, and it does not add up the costs of several actions.

> **Set the approval limit below 80% of the spending limit**, as in Step 3. A cost above 80% of `max_spend_usd` is otherwise only `flagged`. The agent then runs the tool, although the engine has not checked the later limits, such as hours and channels.

```python
agent = PactGovernedAgent(engine, AGENT, posture=TrustPosture.SUPERVISED)
agent.register_tool("profile_data", cost=0.10)
agent.register_tool("train_model", cost=30.0)
agent.register_tool("delete_model")

# agent.context is a GovernanceContext. It is frozen: the agent can read
# its limits but cannot change them.
context = agent.context
assert context.allowed_actions == frozenset({"profile_data", "train_model"})
assert context.effective_clearance_level == ConfidentialityLevel.CONFIDENTIAL

try:
    context.posture = TrustPosture.AUTONOMOUS  # type: ignore[misc]
    assert False, "Should raise FrozenInstanceError"
except AttributeError:
    pass  # Expected: an agent cannot raise its own posture
```

### Step 5: Run, Wait or Stop

Each stand-in tool only records its own call. So at the end we can see which tools really ran.

```python
calls: list[str] = []


def tool(name: str):
    """Return a stand-in tool that records its own call."""
    return lambda: calls.append(name)


# Allowed: in the envelope and cheap.
agent.execute_tool("profile_data", _tool_fn=tool("profile_data"))

# Held: allowed, but 30 USD is above the approval limit of 20 USD.
try:
    agent.execute_tool("train_model", _tool_fn=tool("train_model"))
    assert False, "Should raise GovernanceHeldError"
except GovernanceHeldError as e:
    assert e.verdict.level == "held"  # A person must approve this

# Blocked: the envelope forbids it.
try:
    agent.execute_tool("delete_model", _tool_fn=tool("delete_model"))
    assert False, "Should raise GovernanceBlockedError"
except GovernanceBlockedError as e:
    assert e.verdict.level == "blocked"

# Blocked: nobody registered this tool, so the default answer is no.
try:
    agent.execute_tool("send_email", _tool_fn=tool("send_email"))
    assert False, "Should raise GovernanceBlockedError"
except GovernanceBlockedError as e:
    assert "not governance-registered" in e.verdict.reason

assert calls == ["profile_data"], "Held and blocked tools never ran"
```

### Step 6: Check Access to the Data

The envelope controls actions. The clearance controls data, and you must ask for it separately with `check_access()`.

```python
credit_data = KnowledgeItem(
    item_id="credit-applications",
    classification=ConfidentialityLevel.CONFIDENTIAL,
    owning_unit_address="D1",
)
board_plan = KnowledgeItem(
    item_id="board-plan",
    classification=ConfidentialityLevel.SECRET,
    owning_unit_address="D1",
)

assert engine.check_access(AGENT, credit_data, context.posture).allowed is True

denied = engine.check_access(AGENT, board_plan, context.posture)
assert denied.allowed is False
assert denied.step_failed == 2  # SECRET is above the agent's clearance
```

### Step 7: Run the Work and Track the Budget

The supervisor calls `execute_node` to do the work. Ours checks the data, then profiles it with a kailash-ml engine through the governed agent. No model is called, so this needs no API key. In a full agent, a model would choose which tool to use at this point.

```python
applications = pl.DataFrame(
    {
        "income": [52_000.0, 61_000.0, None, 48_000.0],
        "defaulted": [0, 0, 1, 1],
    }
)


async def execute_node(spec, inputs) -> dict:
    if not engine.check_access(AGENT, credit_data, context.posture).allowed:
        raise PermissionError(credit_data.item_id)
    profile = await agent.execute_tool(
        "profile_data", _tool_fn=lambda: DataExplorer().profile(applications)
    )
    return {
        "result": {"rows": profile.n_rows, "missing": profile.columns[0].null_count},
        "cost": 0.10,
    }


supervisor = GovernedSupervisor(
    # Only a label here, because execute_node calls no model.
    model=os.environ.get("DEFAULT_LLM_MODEL") or "offline-demo",
    budget_usd=1.0,
    tools=["profile_data"],
    data_clearance="confidential",
)
result = asyncio.run(
    supervisor.run("Profile the credit applications", execute_node=execute_node)
)

assert result.success is True
assert list(result.results.values()) == [{"rows": 4, "missing": 1}]
assert abs(result.budget_consumed - 0.10) < 1e-9
assert result.budget_allocated == 1.0
assert len(result.audit_trail) > 0  # A record of what happened
```

> **In a notebook:** `asyncio.run()` fails there, because a notebook already runs an event loop. Write `result = await supervisor.run(...)` instead.

### The Full Platform: All Eight Packages

```python
# All 8 packages working together:
#
#   kailash (core)      -> Workflow orchestration
#   kailash-ml          -> ML engines (training, inference, drift)
#   kailash-dataflow    -> Database persistence
#   kailash-nexus       -> HTTP deployment
#   kailash-kaizen      -> Agent framework (signatures, LLM)
#   kaizen-agents       -> Specialized agents (ReAct, RAG, etc.)
#   kailash-pact        -> Governance (D/T/R, clearance, envelopes)
#   kailash-align       -> LLM fine-tuning
```

This is the capstone integration: a governed ML platform where agents train models, serve predictions, and operate within organizational constraints.

## Exercises

1. `Address.parse("D2-T3-R1")` raises an error. Why? Write the correct address for the head of team 3 in department 2, and verify its depth. Which engine method gives you the GovernanceContext for an address?
2. Why do agents receive GovernanceContext instead of GovernanceEngine? List three things an agent could do if it had engine access that the frozen context prevents.
3. Design a governed ML pipeline where: (a) a data analyst agent profiles data, (b) a training agent builds a model, and (c) a deployment agent pushes to production. Each agent should have different clearance levels and budget limits. Describe the org structure and envelopes.

## Key Takeaways

- PACT governance wraps agents with clearance, budget, and action constraints
- Agents receive frozen GovernanceContext, never GovernanceEngine (anti-self-modification)
- PactGovernedAgent asks the engine before each tool runs: run, hold or block
- GovernedSupervisor tracks the budget and keeps an audit trail. It does not read your GovernanceEngine
- D/T/R addressing identifies roles in the organizational hierarchy
- All eight Kailash packages combine into a governed ML platform

## Next Chapter

[Chapter 5: Full Platform](05_full_platform.md) -- Import and validate all eight Kailash packages working together.
