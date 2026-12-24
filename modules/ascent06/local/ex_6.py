# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT06 — Exercise 6: Governed Agents
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Check an agent's tool calls with PactGovernedAgent. Define an operating
#   envelope, run one allowed and one blocked tool call, and show that an agent
#   cannot modify its own governance (frozen GovernanceContext).
#
# TASKS:
#   1. Create GovernanceEngine from a YAML organization
#   2. Create a PactGovernedAgent for the role
#   3. Register tools, then test verify_action and execute_tool
#   4. Demonstrate the frozen context
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path

from dotenv import load_dotenv

from kailash.trust import ConfidentialityLevel
from pact import GovernanceBlockedError, GovernanceEngine, PactGovernedAgent
from pact import compile_org, load_org_yaml
from pact.governance import RoleClearance, RoleEnvelope
from kailash.trust.pact.config import (
    ConstraintEnvelopeConfig,
    OperationalConstraintConfig,
    TemporalConstraintConfig,
    DataAccessConstraintConfig,
    CommunicationConstraintConfig,
)

from shared.kailash_helpers import setup_environment

setup_environment()


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Set up GovernanceEngine
# ══════════════════════════════════════════════════════════════════════

# Minimal org YAML for this exercise
org_yaml = """
org_id: ascent_demo
name: "ASCENT Demo"

departments:
  - id: data_science
    name: "Data Science"

teams:
  - id: modeling
    name: "Modeling"

roles:
  - id: ml_agent
    name: "ML Analysis Agent"
    heads: data_science
    agent: true

clearances:
  - role: ml_agent
    level: confidential
    compartments: [credit_data, feature_store]
"""

org_file = Path(tempfile.mktemp(suffix=".yaml"))
org_file.write_text(org_yaml)

# TODO: These steps are the same as in Exercise 5:
# 1. loaded = load_org_yaml(str(org_file)).
# 2. engine = GovernanceEngine(loaded.org_definition).
# 3. compiled = compile_org(loaded.org_definition). agent_addr = the address in
#    compiled.nodes whose node.node_id is "ml_agent".
# 4. Grant ml_agent a RoleClearance: CONFIDENTIAL, with the compartments in
#    loaded.clearances.
# 5. Set a RoleEnvelope that allows profile_data, describe_column and
#    default_rate_by. There is only one role here, so agent_addr is both the
#    defining and the target address.
# 6. context = engine.get_context(agent_addr).
loaded = ____
engine = ____
compiled = ____
agent_addr = ____
____
____
____
____
____
____
____
context = ____

print(f"=== GovernanceContext ===")
print(f"Address: {agent_addr}")
print(f"Clearance: {context.effective_clearance_level}")
print(f"Compartments: {context.compartments}")
print(f"Allowed actions: {context.allowed_actions}")

org_file.unlink()


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Create a PactGovernedAgent
# ══════════════════════════════════════════════════════════════════════

# TODO: governed = PactGovernedAgent(engine=engine, role_address=agent_addr).
governed = ____

print(f"\n=== PactGovernedAgent ===")
print(f"Role address: {agent_addr}")
print(f"Context (read-only): {governed.context is not None}")
print(f"Context clearance: {governed.context.effective_clearance_level}")
print(f"Context actions: {governed.context.allowed_actions}")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Test governance enforcement
# ══════════════════════════════════════════════════════════════════════

# TODO: Register 3 tools on the governed agent:
# profile_data (cost=0.1, resource="credit_data"),
# describe_column (cost=0.05, resource="credit_data"),
# default_rate_by (cost=0.1, resource="credit_data").
# Use governed.register_tool(name, cost=..., resource=...).
____
____
____

print(f"\n=== Governance Enforcement ===")

# TODO: Run 5 test cases through engine.verify_action(agent_addr, action).
# Actions: profile_data, describe_column, training_pipeline (NOT in envelope),
# deploy_model (NOT in envelope), default_rate_by.
# Print each description and the verdict level + reason.
____
____
____

# TODO: Print the PactGovernedAgent.execute_tool() 6-step flow:
# registered check → verify_action → BLOCKED → HELD → FLAGGED → AUTO_APPROVED.
____
____

# Two practice tools. Each one adds its name to `ran` when it really runs.
ran: list[str] = []


def profile_data() -> str:
    ran.append("profile_data")
    return "practice profile: 3 columns, no missing values"


def deploy_model() -> str:
    ran.append("deploy_model")
    return "deployed"


# TODO: Run profile_data through the governed agent. Pass the function itself:
# governed.execute_tool("profile_data", _tool_fn=profile_data).
result = ____
print(f"\nprofile_data returned: {result}")

# TODO: In a try block, call governed.execute_tool for "deploy_model" with
# _tool_fn=deploy_model. The tool is not registered, so this raises
# GovernanceBlockedError. Catch it and print it.
____
____
____

print(f"Tools that really ran: {ran}")  # deploy_model must not be in this list


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Frozen context demonstration
# ══════════════════════════════════════════════════════════════════════

# TODO: Print the GovernanceContext frozen dataclass definition block
# (fields: role_address, posture, effective_envelope, clearance,
# effective_clearance_level, allowed_actions, compartments, org_id, created_at)
# and why it is frozen: an agent gets a snapshot, so it cannot raise its own
# clearance or widen its own actions.
____

# TODO: Demonstrate immutability — try governed.context.role_address = "hacked".
# Catch AttributeError/TypeError and print the exception type plus
# "Agents RECEIVE governance but CANNOT modify it".
____
____
____

print("\n✓ Exercise 6 complete — governed agents with PACT enforcement")
