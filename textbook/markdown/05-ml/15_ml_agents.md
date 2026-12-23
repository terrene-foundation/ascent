# Chapter 15: ML Agents and Guardrails

## Overview

Kailash ML includes six agent classes for ML decisions: data scientist, feature engineer, model selector, experiment interpreter, drift analyst, and retraining decision agent. It also includes tools for five guardrails: confidence thresholds, cost budgets, human approval gates, baseline comparison, and audit trails. This chapter covers the agent classes, how an engine accepts an agent, and how to use each guardrail tool in your own code.

> **The six agents do not run in this version.** With kailash-ml 0.9.0 and kailash-kaizen 2.7.3, the classes load, but every agent stops with an `ImportError` before it reaches an LLM. The message tells you to install kailash-kaizen, even when it is already installed. Until this is fixed, build your agent with Kaizen directly, as in the Kaizen and Agents chapters, and add the guardrails from this chapter around it.

## Prerequisites

- Python 3.11+ installed
- Kailash ML installed (`pip install kailash-ml`)
- Completed [Chapter 14: OnnxBridge](14_onnx_bridge.md)
- Understanding of Kaizen Delegate from [Kaizen Chapter 2](../03-kaizen/02_delegate.md)

## Concepts

### Concept 1: The Six ML Agents

Kailash ML provides six agents, each specialized for a phase of the ML lifecycle: `DataScientistAgent` (data analysis), `FeatureEngineerAgent` (feature suggestions), `ModelSelectorAgent` (algorithm selection), `ExperimentInterpreterAgent` (results interpretation), `DriftAnalystAgent` (drift analysis), and `RetrainingDecisionAgent` (retrain/no-retrain decisions). All are lazy-loaded via `kailash_ml.agents`.

- **What**: Six LLM-powered agents specialized for ML lifecycle decisions
- **Why**: ML decisions (which model? which features? retrain now?) benefit from LLM reasoning combined with quantitative analysis
- **How**: `from kailash_ml.agents import ModelSelectorAgent` -- lazy-loaded, requires `kailash-ml[agents]`
- **When**: Not yet -- see the limit at the top of this page

### Concept 2: AgentInfusionProtocol

You can pass your own agent object to two engine methods: `TrainingPipeline.train(..., agent=my_agent)` and `DriftMonitor.check_drift(..., agent=my_agent)`. If you do not pass one, no agent is used and nothing is spent.

In kailash-ml 0.9.0, the engine calls your agent's methods but ignores what they return, and it hides their errors. Save the answers inside your agent. Setting `agent=True` in `AutoMLConfig` does nothing (see Chapter 9).

- **What**: The list of async methods that an engine may call on your agent
- **Why**: Keeps the default path free and predictable; an agent is used only if you pass one
- **How**: `AgentInfusionProtocol` is a Protocol with the methods `suggest_model()`, `suggest_features()`, `interpret_results()`, and `interpret_drift()`
- **When**: When you want an agent to comment on a training run or a drift report

### Concept 3: The Five Guardrail Tools

`AgentGuardrailMixin` gives your class tools for five guardrails.

> **Nothing is checked automatically:** No engine in kailash-ml 0.9.0 uses this mixin. A guardrail works only if your own code calls the method and acts on the answer.

1. **Confidence threshold** -- `_check_confidence()` returns `False` below `min_confidence`. Your code must then ignore the advice. The number is the LLM's own guess about itself, so a high value is no proof
2. **Cost budget** -- Cumulative LLM cost is tracked; exceeding `max_llm_cost_usd` raises `GuardrailBudgetExceededError`. The call that breaks the budget is already paid for. Token counts and prices are not checked: check them yourself before you record
3. **Human approval gate** -- Non-auto-approved recommendations create `ApprovalRequest` objects. Your program does not pause: do not act before `approve()` returns. Nobody checks who calls `approve()`; the name in `approved_by` is only text
4. **Baseline comparison** -- `require_baseline` is only a setting that nothing reads. Train a baseline without the agent yourself, and compare
5. **Audit trail** -- `_log_audit()` creates an `AuditEntry`. Entries stay in memory until you call `await engine.flush_audit(conn)`; without that, they are lost when the program stops

- **What**: Five tools for checking an agent's advice
- **Why**: An LLM can give a different or wrong answer each time; checks limit the harm and the cost
- **How**: `AgentGuardrailMixin` provides `_check_confidence()`, `_record_cost()`, `_request_approval()`, and `_log_audit()`
- **When**: Call them yourself around every piece of agent advice; set the limits with `GuardrailConfig`

### Concept 4: GuardrailConfig

`GuardrailConfig` centralizes guardrail settings: `max_llm_cost_usd` (default 1.0), `auto_approve` (default False), `require_baseline` (default True), `audit_trail` (default True), and `min_confidence` (default 0.5). `max_llm_cost_usd` must be a finite number, 0 or more. `min_confidence` is checked only for NaN and Inf, so choose a value between 0 and 1 yourself.

- **What**: A configuration object for all five guardrails
- **Why**: Centralizes safety parameters in one place, making them reviewable and auditable
- **How**: Pass it to your own class that uses `AgentGuardrailMixin`: `MockEngine(GuardrailConfig(max_llm_cost_usd=0.05))`
- **When**: At engine initialization, before any agent operations

## Key API

| Class / Method           | Parameters                                                                              | Returns           | Description                       |
| ------------------------ | --------------------------------------------------------------------------------------- | ----------------- | --------------------------------- |
| `GuardrailConfig()`      | `max_llm_cost_usd`, `auto_approve`, `require_baseline`, `audit_trail`, `min_confidence` | `GuardrailConfig` | Configure all five guardrails     |
| `CostTracker()`          | `max_budget_usd: float`                                                                 | `CostTracker`     | Track cumulative LLM costs        |
| `tracker.record()`       | `model`, `input_tokens`, `output_tokens`                                                | `float`           | Record a call and return its cost |
| `_check_confidence()`    | `confidence: float`, `agent_name: str`                                                  | `bool`            | Guardrail 1: confidence gate      |
| `_record_cost()`         | `model`, `input_tokens`, `output_tokens`                                                | `None`            | Guardrail 2: cost tracking        |
| `_request_approval()`    | `agent_name`, `recommendation_summary`, `confidence`, ...                               | `ApprovalRequest` | Guardrail 3: human approval gate  |
| `approve()` / `reject()` | `request_id`, `approved_by`, `reason=None`                                              | `ApprovalResult`  | Resolve an approval request       |
| `_log_audit()`           | `agent_name`, `engine_name`, `input_summary`, `output_summary`, ...                     | `AuditEntry`      | Guardrail 5: audit trail          |

## Code Walkthrough

```python
from __future__ import annotations

from kailash_ml.engines._guardrails import (
    AgentGuardrailMixin,
    ApprovalRequest,
    ApprovalResult,
    AuditEntry,
    CostTracker,
    GuardrailBudgetExceededError,
    GuardrailConfig,
)
from kailash_ml.types import AgentInfusionProtocol

# ── 1. The 6 ML agents are lazy-loaded via __getattr__ ─────────────

from kailash_ml import agents

expected_agents = {
    "DataScientistAgent",
    "FeatureEngineerAgent",
    "ModelSelectorAgent",
    "ExperimentInterpreterAgent",
    "DriftAnalystAgent",
    "RetrainingDecisionAgent",
}

assert set(agents.__all__) == expected_agents

# The classes load, but no agent runs in this version.  Every agent method
# starts with this step.  No LLM is contacted.
for agent_name in sorted(expected_agents):
    agent_class = getattr(agents, agent_name)
    try:
        agent_class(model="any-model")._ensure_agent()
        assert False, "This agent now loads: the limit is out of date"
    except ImportError as e:
        assert "kailash-kaizen is required" in str(e)

# Non-existent agent raises AttributeError
try:
    agents.__getattr__("NonExistentAgent")
except AttributeError:
    pass  # Expected
else:
    raise AssertionError("Should raise AttributeError")

# ── 2. AgentInfusionProtocol — what an engine may call ─────────────

assert hasattr(AgentInfusionProtocol, "suggest_model")
assert hasattr(AgentInfusionProtocol, "suggest_features")
assert hasattr(AgentInfusionProtocol, "interpret_results")
assert hasattr(AgentInfusionProtocol, "interpret_drift")

# ── 3. GuardrailConfig — defaults ──────────────────────────────────

config = GuardrailConfig()
assert config.max_llm_cost_usd == 1.0
assert config.auto_approve is False
assert config.require_baseline is True
assert config.audit_trail is True
assert config.min_confidence == 0.5

# ── 4. GuardrailConfig — NaN/Inf rejection ─────────────────────────

try:
    GuardrailConfig(max_llm_cost_usd=float("nan"))
except ValueError:
    pass  # Expected
else:
    raise AssertionError("Should reject NaN")

try:
    GuardrailConfig(max_llm_cost_usd=-5.0)
except ValueError:
    pass  # Expected
else:
    raise AssertionError("Should reject a negative budget")

# ── 5. CostTracker — tracks cumulative LLM costs ───────────────────

tracker = CostTracker(max_budget_usd=0.10)
assert tracker.total_spent == 0.0
assert tracker.remaining == 0.10

cost = tracker.record("test-model", input_tokens=100, output_tokens=50)
assert cost > 0
assert tracker.total_spent == cost
assert len(tracker.calls) == 1

# Exceed budget
try:
    tracker.record("test-model", input_tokens=100000, output_tokens=100000)
except GuardrailBudgetExceededError:
    pass  # Expected
else:
    raise AssertionError("Should go over the budget")

tracker.reset()
assert tracker.total_spent == 0.0

# ── 6. AgentGuardrailMixin — the 5 guardrails ──────────────────────

class MockEngine(AgentGuardrailMixin):
    def __init__(self, config=None):
        self._init_guardrails(config)

# Guardrail 1: Confidence
engine = MockEngine(GuardrailConfig(min_confidence=0.6))
assert engine._check_confidence(0.8, "TestAgent") is True
assert engine._check_confidence(0.3, "TestAgent") is False
assert engine._check_confidence(0.6, "TestAgent") is True

# Guardrail 2: Cost budget
budget_engine = MockEngine(GuardrailConfig(max_llm_cost_usd=0.05))
budget_engine._record_cost("model", 100, 50)
assert budget_engine._budget_remaining < 0.05

try:
    budget_engine._record_cost("model", 100000, 100000)
except GuardrailBudgetExceededError:
    pass  # Expected
else:
    raise AssertionError("Should go over the budget")

# Guardrail 3: Human approval gate
approval_engine = MockEngine(GuardrailConfig(auto_approve=False))
request = approval_engine._request_approval(
    agent_name="ModelSelector",
    recommendation_summary="Use GradientBoosting (confidence 0.85)",
    confidence=0.85,
    baseline_comparison="RF baseline: 0.88 accuracy",
)

assert isinstance(request, ApprovalRequest)
result = approval_engine.approve(request.id, approved_by="human_reviewer")
assert isinstance(result, ApprovalResult)
assert result.approved is True

# auto_approve=True skips approval
auto_engine = MockEngine(GuardrailConfig(auto_approve=True))
no_request = auto_engine._request_approval("Agent", "Summary", 0.9)
assert no_request is None

# Guardrail 4: Baseline comparison (nothing reads this flag: compare yourself)
assert engine._guardrail_config.require_baseline is True

# Guardrail 5: Audit trail
audit_engine = MockEngine(GuardrailConfig(audit_trail=True))
entry = audit_engine._log_audit(
    agent_name="DataScientist",
    engine_name="AutoMLEngine",
    input_summary="200 rows, 5 features, classification",
    output_summary="Recommended GradientBoosting, confidence 0.85",
    confidence=0.85,
    llm_cost_usd=0.003,
    approved_by="human",
    baseline_result="RF accuracy: 0.88",
)

assert isinstance(entry, AuditEntry)
assert entry.agent_name == "DataScientist"
assert len(audit_engine.audit_entries) == 1

# AuditEntry serialization
ae_dict = entry.to_dict()
ae_restored = AuditEntry.from_dict(ae_dict)
assert ae_restored.id == entry.id

# Edge case: approve non-existent request
try:
    approval_engine.approve("nonexistent-id", "reviewer")
except ValueError:
    pass  # Expected
else:
    raise AssertionError("Should not find this request")

print("PASS: 05-ml/15_ml_agents")
```

### Step-by-Step Explanation

1. **Agent discovery**: The `kailash_ml.agents` module exposes six agents via `__all__`. They are lazy-loaded. The loop shows that each agent stops with an `ImportError` in this version. Accessing a non-existent agent raises `AttributeError`.

2. **AgentInfusionProtocol**: A runtime-checkable Protocol that defines the agent interface: `suggest_model()`, `suggest_features()`, `interpret_results()`, `interpret_drift()`. `TrainingPipeline.train()` and `DriftMonitor.check_drift()` accept an object with these methods as `agent=`.

3. **GuardrailConfig defaults**: The default configuration provides conservative safety: $1.00 budget, no auto-approval, baseline required, audit trail enabled, 0.5 minimum confidence.

4. **Config validation**: A budget that is NaN, infinite, or negative is rejected at construction. `min_confidence` may still be negative, and then every answer passes, so check it yourself.

5. **CostTracker**: Tracks cumulative LLM costs across calls. `record()` adds a call and returns its estimated cost. Exceeding the budget raises `GuardrailBudgetExceededError`. `reset()` clears the tracking for reuse. `record()` accepts any token count and any price, and a wrong one makes the total wrong, so the budget may never stop you. Before you record a call, check that token counts are whole numbers, 0 or more, and that prices are finite numbers, 0 or more.

6. **The five guardrails in action**:
   - **Confidence**: `_check_confidence(0.3, "Agent")` returns `False` when below the 0.6 threshold, so your code should ignore the advice.
   - **Cost budget**: `_record_cost()` tracks spending via the mixin; exceeding the budget raises an error.
   - **Approval gate**: `_request_approval()` creates an `ApprovalRequest` that must be explicitly approved or rejected. With `auto_approve=True`, it returns `None` (no approval needed).
   - **Baseline comparison**: Nothing reads the `require_baseline` flag. Train a baseline yourself and compare.
   - **Audit trail**: `_log_audit()` creates an `AuditEntry` with full context: agent name, engine, I/O summaries, confidence, cost, approval, and baseline. Entries are kept in memory in `audit_entries`; save them with `flush_audit(conn)`.

## Common Mistakes

| Mistake                                   | Correct Pattern                                  | Why                                                                          |
| ----------------------------------------- | ------------------------------------------------ | ---------------------------------------------------------------------------- |
| Creating a `GuardrailConfig` and stopping | Call the guardrail methods and act on the answers | The config alone checks nothing                                              |
| Reinstalling Kaizen after the ImportError | Build the agent with Kaizen directly             | The six agents do not run in this version, whatever is installed             |
| Setting `auto_approve=True` in production | Keep `auto_approve=False` for production         | Auto-approval bypasses human review of LLM recommendations                   |
| Ignoring confidence scores                | Check `_check_confidence()` and fall back if low | Low-confidence recommendations are unreliable; algorithmic fallback is safer |
| Not checking audit entries                | Review `audit_entries` periodically              | Audit trail is useless if never reviewed                                     |
| Not saving audit entries                  | Call `flush_audit(conn)`                         | Entries are only in memory and are lost when the program stops               |

## Exercises

1. Create a `MockEngine` with a $0.05 budget. Record three small LLM calls and verify the remaining budget decreases. Then trigger `GuardrailBudgetExceededError` with a large call.

2. Implement an approval workflow: create an approval request, inspect its fields, approve it, and verify the result. Then create another request and reject it with a reason.

3. Design a `GuardrailConfig` for a high-stakes production system (medical ML). What values would you choose for each parameter? Justify each choice.

## Key Takeaways

- Kailash ML has six agent classes, but none of them runs with the versions used here. Build your agent with Kaizen
- An engine uses an agent only if you pass one with `agent=`, and it ignores what the agent returns
- Five guardrail tools: confidence, cost budget, approval gate, baseline comparison, audit trail. They work only when your code calls them
- `GuardrailConfig` keeps all safety settings in one place. It checks the budget, but not every value
- `CostTracker` adds up the costs you record and raises an error when the total goes over the budget
- Approval requests require explicit human approve/reject when `auto_approve=False`
- `AuditEntry` captures the context of one agent decision; save entries with `flush_audit()`

## Next Chapter

[Chapter 16: RLTrainer](16_rl_trainer.md) -- Train reinforcement learning agents using RLTrainer with EnvironmentRegistry and PolicyRegistry.
