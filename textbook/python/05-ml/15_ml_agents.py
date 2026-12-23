# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — ML / ML Agents & AgentGuardrailMixin
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Look at the 6 ML Kaizen agent classes and why they do not run
#            yet, the AgentInfusionProtocol that connects an agent to an
#            engine, and the 5 guardrail tools (confidence, cost budget,
#            approval gate, baseline comparison, audit trail).
# LEVEL: Advanced
# PARITY: Python-only (kailash-ml has no Rust counterpart)
# VALIDATES: DataScientistAgent, FeatureEngineerAgent, ModelSelectorAgent,
#            ExperimentInterpreterAgent, DriftAnalystAgent,
#            RetrainingDecisionAgent, AgentGuardrailMixin, GuardrailConfig,
#            CostTracker, AuditEntry, ApprovalRequest, ApprovalResult,
#            AgentInfusionProtocol
#
# NOTE: This tutorial loads the agent classes and runs the guardrail
#       tools.  It makes no LLM call and needs no API key.
#
# Run: uv run python textbook/python/05-ml/15_ml_agents.py
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import math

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

# ════════════════════════════════════════════════════════════════════════
# Part A: Agent Discovery (lazy imports)
# ════════════════════════════════════════════════════════════════════════

# ── 1. The 6 ML agents are lazy-loaded via __getattr__ ──────────────
# We verify the lazy loading mechanism works by importing the module and
# then each class.

from kailash_ml import agents  # noqa: F401

# The __all__ exposes all 6 agents
expected_agents = {
    "DataScientistAgent",
    "FeatureEngineerAgent",
    "ModelSelectorAgent",
    "ExperimentInterpreterAgent",
    "DriftAnalystAgent",
    "RetrainingDecisionAgent",
}

assert set(agents.__all__) == expected_agents

# LIMIT: the classes load, but none of the six agents runs with kailash-ml
# 0.9.0 and kailash-kaizen 2.7.3.  Each one stops with an ImportError before
# it reaches an LLM.  The message tells you to install kailash-kaizen, even
# when it is already installed, so installing it again does not help.
#
# Until this is fixed, build your agent with Kaizen directly, as in the
# 03-kaizen and 04-agents chapters, and use the guardrail tools below.

for agent_name in sorted(expected_agents):
    agent_class = getattr(agents, agent_name)
    assert agent_class.__name__ == agent_name
    try:
        # Every agent method starts with this step.  No LLM is contacted.
        agent_class(model="any-model")._ensure_agent()
        assert False, "This agent now loads: the limit above is out of date"
    except ImportError as e:
        assert "kailash-kaizen is required" in str(e)

# Attempting to import a non-existent agent raises AttributeError
try:
    agents.__getattr__("NonExistentAgent")
    assert False, "Should raise AttributeError"
except AttributeError:
    pass  # Expected

# ════════════════════════════════════════════════════════════════════════
# Part B: AgentInfusionProtocol (how an engine accepts an agent)
# ════════════════════════════════════════════════════════════════════════

# ── 2. AgentInfusionProtocol is a runtime-checkable Protocol ─────────

assert hasattr(AgentInfusionProtocol, "suggest_model")
assert hasattr(AgentInfusionProtocol, "suggest_features")
assert hasattr(AgentInfusionProtocol, "interpret_results")
assert hasattr(AgentInfusionProtocol, "interpret_drift")

# You can pass your own object with these four async methods to an engine:
#   TrainingPipeline.train(..., agent=my_agent)
#   DriftMonitor.check_drift(..., agent=my_agent)
# If you do not pass one, no agent is used and nothing is spent.
#
# In kailash-ml 0.9.0 the engine calls your methods but ignores what they
# return, and it hides their errors.  Save the answers inside your agent.
# The engine does not apply the guardrails below: your agent must do that.
#
# agent=True in AutoMLConfig does nothing (see 09_automl_engine.py).

# ════════════════════════════════════════════════════════════════════════
# Part C: Guardrail Config & Validation
# ════════════════════════════════════════════════════════════════════════

# ── 3. GuardrailConfig — defaults ────────────────────────────────────

config = GuardrailConfig()
assert config.max_llm_cost_usd == 1.0
assert config.auto_approve is False
assert config.require_baseline is True
assert config.audit_trail is True
assert config.min_confidence == 0.5

# ── 4. GuardrailConfig — NaN/Inf rejection ──────────────────────────

try:
    GuardrailConfig(max_llm_cost_usd=float("nan"))
    assert False, "Should reject NaN"
except ValueError:
    pass  # Expected

try:
    GuardrailConfig(max_llm_cost_usd=float("inf"))
    assert False, "Should reject Inf"
except ValueError:
    pass  # Expected

try:
    GuardrailConfig(max_llm_cost_usd=-5.0)
    assert False, "Should reject negative"
except ValueError:
    pass  # Expected

try:
    GuardrailConfig(min_confidence=float("nan"))
    assert False, "Should reject NaN confidence"
except ValueError:
    pass  # Expected

# min_confidence is checked only for NaN and Inf.  Choose a value between 0
# and 1 yourself: with a negative value, every answer passes.

# ════════════════════════════════════════════════════════════════════════
# Part D: CostTracker (Guardrail 2 — Cost Budget)
# ════════════════════════════════════════════════════════════════════════

# ── 5. CostTracker — tracks cumulative LLM costs ────────────────────

tracker = CostTracker(max_budget_usd=0.10)
assert tracker.total_spent == 0.0
assert tracker.remaining == 0.10
assert len(tracker.calls) == 0

# Record a call
cost = tracker.record("test-model", input_tokens=100, output_tokens=50)
assert cost > 0
assert tracker.total_spent == cost
assert tracker.remaining == 0.10 - cost
assert len(tracker.calls) == 1

call = tracker.calls[0]
assert call["model"] == "test-model"
assert call["input_tokens"] == 100
assert call["output_tokens"] == 50

# Go over the budget.  record() runs after a call, so the call that breaks
# the budget is already paid for.  Costs are estimates: set
# KAILASH_ML_LLM_COST_INPUT_PER_1K and KAILASH_ML_LLM_COST_OUTPUT_PER_1K to
# match your provider.
#
# record() accepts any token count and any price, and a wrong one makes the
# total wrong, so the budget may never stop you.  Before you record a call,
# check that token counts are whole numbers, 0 or more, and that prices are
# finite numbers, 0 or more.
try:
    tracker.record("test-model", input_tokens=100000, output_tokens=100000)
    assert False, "Should raise GuardrailBudgetExceededError"
except GuardrailBudgetExceededError:
    pass  # Expected

# Reset tracker
tracker.reset()
assert tracker.total_spent == 0.0
assert len(tracker.calls) == 0

# ── 6. CostTracker — validation ──────────────────────────────────────

try:
    CostTracker(max_budget_usd=-1.0)
    assert False, "Should reject negative budget"
except ValueError:
    pass

try:
    CostTracker(max_budget_usd=float("nan"))
    assert False, "Should reject NaN budget"
except ValueError:
    pass

# ════════════════════════════════════════════════════════════════════════
# Part E: AgentGuardrailMixin (5 guardrail tools)
# ════════════════════════════════════════════════════════════════════════
# The mixin gives your class the tools.  It does not switch them on: no
# engine in kailash-ml 0.9.0 uses it, and nothing is checked unless your own
# code calls the methods below and acts on the answers.


class MockEngine(AgentGuardrailMixin):
    """Engine that uses the guardrail mixin."""

    def __init__(self, config: GuardrailConfig | None = None) -> None:
        self._init_guardrails(config)


# ── 7. Guardrail 1: Confidence scores ────────────────────────────────

engine = MockEngine(GuardrailConfig(min_confidence=0.6))

# High confidence passes
assert engine._check_confidence(0.8, "TestAgent") is True

# Low confidence returns False.  Nothing is blocked: your code must check the
# answer and ignore the agent.  An LLM's confidence is its own guess about
# itself, so a high number is no proof that the advice is right.
assert engine._check_confidence(0.3, "TestAgent") is False

# Boundary
assert engine._check_confidence(0.6, "TestAgent") is True
assert engine._check_confidence(0.59, "TestAgent") is False

# ── 8. Guardrail 2: Cost budget (via mixin) ──────────────────────────

budget_engine = MockEngine(GuardrailConfig(max_llm_cost_usd=0.05))
assert budget_engine._budget_remaining == 0.05

budget_engine._record_cost("model", 100, 50)
assert budget_engine._budget_remaining < 0.05

try:
    budget_engine._record_cost("model", 100000, 100000)
    assert False, "Should exceed budget"
except GuardrailBudgetExceededError:
    pass

# ── 9. Guardrail 3: Human approval gate ──────────────────────────────

# auto_approve=False (default) — creates approval requests.  The request does
# not pause your program: do not act on the advice until approve() returns.
# The name in approved_by is only text.  Nobody checks who called approve(),
# so your own system must make sure it was a person who is allowed to.
approval_engine = MockEngine(GuardrailConfig(auto_approve=False))
request = approval_engine._request_approval(
    agent_name="ModelSelector",
    recommendation_summary="Use GradientBoosting (confidence 0.85)",
    confidence=0.85,
    baseline_comparison="RF baseline: 0.88 accuracy",
)

assert isinstance(request, ApprovalRequest)
assert request.agent_name == "ModelSelector"
assert request.confidence == 0.85

# Approve it
result = approval_engine.approve(request.id, approved_by="human_reviewer")
assert isinstance(result, ApprovalResult)
assert result.approved is True
assert result.approved_by == "human_reviewer"

# Create another and reject
request2 = approval_engine._request_approval("DriftAnalyst", "Retrain immediately", 0.7)
result2 = approval_engine.reject(request2.id, "reviewer", reason="Not urgent")
assert result2.approved is False

# auto_approve=True — skips approval
auto_engine = MockEngine(GuardrailConfig(auto_approve=True))
no_request = auto_engine._request_approval("Agent", "Summary", 0.9)
assert no_request is None  # No approval needed

# ── 10. Guardrail 4: Baseline comparison ─────────────────────────────
# The require_baseline flag means the engine must run a pure algorithmic
# baseline alongside the agent.  Nothing in kailash-ml 0.9.0 reads this
# flag.  Train the baseline yourself, and record its result in the audit
# entry.

assert engine._guardrail_config.require_baseline is True

# ── 11. Guardrail 5: Audit trail ─────────────────────────────────────
# Entries stay in memory until you save them with
# `await engine.flush_audit(conn)`.  Without that, they are lost when the
# program stops.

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
assert entry.engine_name == "AutoMLEngine"
assert entry.confidence == 0.85
assert entry.llm_cost_usd == 0.003
assert entry.approved_by == "human"
assert entry.baseline_result == "RF accuracy: 0.88"

# Buffered entries
assert len(audit_engine.audit_entries) == 1
assert audit_engine.audit_entries[0].id == entry.id

# ── 12. AuditEntry serialization round-trip ──────────────────────────

ae_dict = entry.to_dict()
ae_restored = AuditEntry.from_dict(ae_dict)
assert ae_restored.id == entry.id
assert ae_restored.agent_name == entry.agent_name
assert ae_restored.confidence == entry.confidence
assert ae_restored.llm_cost_usd == entry.llm_cost_usd

# ── 13. Edge case: approve non-existent request ─────────────────────

try:
    approval_engine.approve("nonexistent-id", "reviewer")
    assert False, "Should raise ValueError"
except ValueError:
    pass  # Expected

try:
    approval_engine.reject("nonexistent-id", "reviewer")
    assert False, "Should raise ValueError"
except ValueError:
    pass  # Expected

print("PASS: 05-ml/15_ml_agents")
