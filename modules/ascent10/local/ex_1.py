# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT10 — Exercise 1: Multi-Organisation Governance
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Build cross-organisation governance using PACT — federated
#   GovernanceEngines for a regulator and a bank, with KSP bridges,
#   delegation chaining, and breach simulation.
#
# TASKS:
#   1. Define two PACT organisations (MAS regulator + bank), compile both
#   2. Implement a KSP bridge with permitted/restricted data sharing
#   3. Model regulatory inspection: cross-org access control
#   4. Implement delegation chaining: CEO -> compliance -> AI agent
#   5. Breach simulation: agent exceeds clearance, verify block + audit
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path

import polars as pl

from kailash.trust import ConfidentialityLevel, TrustPosture
from pact import GovernanceEngine, GovernanceContext, PactGovernedAgent
from pact import compile_org, load_org_yaml
from pact.governance import (
    RoleClearance,
    RoleEnvelope,
    KnowledgeItem,
)
from kailash.trust.pact.config import (
    ConstraintEnvelopeConfig,
    OperationalConstraintConfig,
    TemporalConstraintConfig,
    DataAccessConstraintConfig,
    CommunicationConstraintConfig,
)
from kailash.trust.pact.stores import SqliteAuditLog

from shared.kailash_helpers import setup_environment

setup_environment()


def count_audit_entries(db_path: Path) -> int:
    """Number of records in an audit file. 0 means that nothing was recorded."""
    return len(SqliteAuditLog(str(db_path)).get_all_entries())


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Define two PACT organisations — MAS and ASCENT Bank
# ══════════════════════════════════════════════════════════════════════

# MAS is a real regulator, but its departments, roles and clearances here are made up.
# ASCENT Bank does not exist.

# Each org is a YAML text (a triple-quoted string) with this shape:
#   org_id: mas_singapore
#   name: "Monetary Authority of Singapore"
#   departments:
#     - id: ai_supervision
#       name: "AI & Technology Supervision"
#   teams:
#     - id: inspection_team
#       name: "On-Site Inspection"
#   roles:
#     - id: chief_ai_officer
#       name: "Chief AI Officer"
#       heads: ai_supervision                 # the department this role leads
#     - id: lead_inspector
#       name: "Lead Inspector"
#       reports_to: chief_ai_officer
#       heads: inspection_team
#       agent: false                          # true for an AI agent
#   clearances:
#     - role: lead_inspector
#       level: secret
#       compartments: [regulatory_data, model_cards, audit_trails]
# Give every department and team a role that heads it. PACT adds an empty
# ("vacant") head role for any unit without one.

# TODO: Complete the MAS (regulator) YAML. Departments: ai_supervision (headed by
# TODO: chief_ai_officer) and model_risk (headed by model_reviewer). Team:
# TODO: inspection_team (headed by lead_inspector).
# TODO: lead_inspector reports to chief_ai_officer; ai_inspector reports to
# TODO: lead_inspector. Clearances: chief_ai_officer top_secret, lead_inspector
# TODO: and model_reviewer secret, ai_inspector confidential. The two inspectors
# TODO: need the compartments model_cards and audit_trails.
mas_yaml = ____

# TODO: Write the YAML for ASCENT Bank in the same shape. Departments: ai_centre
# TODO: (headed by bank_ceo) and compliance (headed by compliance_officer). Team:
# TODO: ml_ops (headed by ml_lead). compliance_officer and ml_lead report to
# TODO: bank_ceo; credit_agent (agent: true) reports to ml_lead;
# TODO: compliance_agent (agent: true) reports to compliance_officer.
# TODO: Clearances: bank_ceo top_secret, compliance_officer and ml_lead secret,
# TODO: the two agents confidential. Share out the compartments customer_data,
# TODO: model_internals, model_cards and audit_trails.
bank_yaml = ____

# TODO: Write each YAML to a temp file, load_org_yaml, then compile_org.
mas_file = ____
____
bank_file = ____
____

mas_loaded = ____
bank_loaded = ____

mas_compiled = ____
bank_compiled = ____

# TODO: Build role_id -> address lookup dicts for both orgs by walking
# TODO: compiled.nodes and selecting nodes with a non-vacant role_definition.
mas_roles = ____
____

bank_roles = ____
____

print("=== Organisation 1: MAS ===")
print(f"Org ID: {mas_compiled.org_id}")
print(f"Nodes: {len(mas_compiled.nodes)}")
for role_id, addr in mas_roles.items():
    print(f"  {role_id:<25} -> {addr}")

print(f"\n=== Organisation 2: ASCENT Bank ===")
print(f"Org ID: {bank_compiled.org_id}")
print(f"Nodes: {len(bank_compiled.nodes)}")
for role_id, addr in bank_roles.items():
    print(f"  {role_id:<25} -> {addr}")

# By default an engine keeps no audit records, and its integrity check passes
# because there is nothing to check. The sqlite store records them in a file.
audit_dir = Path(tempfile.mkdtemp())
# TODO: Create a GovernanceEngine for each org from its loaded org_definition, with
# TODO: store_backend="sqlite" and store_url=str(audit_dir / "mas.db") for MAS and
# TODO: str(audit_dir / "bank.db") for the bank.
mas_engine = ____
bank_engine = ____

# TODO: Map yaml clearance level strings to ConfidentialityLevel enum values.
level_map = ____

# TODO: For every clearance in each loaded org, build a RoleClearance
# TODO: (role_address, max_clearance, frozenset(compartments), granted_by_role_address)
# TODO: and call engine.grant_clearance(addr, clearance).
____

____

print(f"\nGovernance engines created and clearances granted.")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: KSP bridge — cross-org data sharing rules
# ══════════════════════════════════════════════════════════════════════

# TODO: Define a Knowledge Sharing Policy (KSP) bridge as a dict with
# TODO: bridge_id, source_org, target_org, permitted_compartments
# TODO: (model_cards, audit_trails), restricted_compartments
# TODO: (customer_data, model_internals), and conditions (notice + approval).
ksp_bridge = ____

print(f"\n=== KSP Bridge ===")
print(f"Bridge: {ksp_bridge['bridge_id']}")
print(f"Direction: {ksp_bridge['source_org']} -> {ksp_bridge['target_org']}")
print(f"Permitted compartments: {ksp_bridge['permitted_compartments']}")
print(f"Restricted compartments: {ksp_bridge['restricted_compartments']}")
print(f"Conditions: {ksp_bridge['conditions']}")
print(f"The conditions are only printed, not enforced. The check below looks at the")
print(f"compartments and the clearance. It does not ask about notice or approval.")


def check_cross_org_access(
    requester_org_engine: GovernanceEngine,
    requester_addr: str,
    target_item: KnowledgeItem,
    bridge: dict,
    posture: TrustPosture = TrustPosture.SUPERVISED,
) -> dict:
    """Check if a cross-org access request is permitted under KSP bridge rules."""
    # TODO: Get the requester's GovernanceContext with
    # TODO: requester_org_engine.get_context(requester_addr, posture). The posture
    # TODO: caps the clearance: SUPERVISED at CONFIDENTIAL, DELEGATING at SECRET.
    # TODO: Pull effective_clearance_level from the context
    # TODO: Build sets from bridge permitted/restricted compartments
    # TODO: If item compartments intersect restricted -> deny with reason
    # TODO: If item compartments are not subset of permitted -> deny
    # TODO: If requester clearance < item classification -> deny. Compare the two
    # TODO: levels themselves, not their .value: that is text, and text compares
    # TODO: in alphabetical order.
    # TODO: Otherwise return {"allowed": True, "reason": ...}
    ____


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Regulatory inspection — MAS inspector accesses bank data
# ══════════════════════════════════════════════════════════════════════

# TODO: Build a list of 4 KnowledgeItems (item_id, classification,
# TODO: owning_unit_address, compartments=frozenset([...])) for the bank:
# TODO:   credit_model_card: CONFIDENTIAL, owner ml_lead, model_cards
# TODO:   governance_audit_log: SECRET, owner compliance_officer, audit_trails
# TODO:   customer_loan_records: SECRET, owner credit_agent, customer_data
# TODO:   model_weights_v3: TOP_SECRET, owner ml_lead, model_internals
# TODO: For an owner, use its address from bank_roles.
bank_items = ____

print(f"\n=== Regulatory Inspection Simulation ===")
print(f"MAS inspector requesting access to ASCENT Bank resources:\n")

# TODO: For each bank item, call check_cross_org_access using mas_engine
# TODO: and the ai_inspector address. Print ALLOW/DENY + reason.
____

# A human inspector works at the DELEGATING posture, which allows SECRET.
print(f"\nLead Inspector (SECRET clearance, DELEGATING) requesting same resources:")
# TODO: Re-run for the lead_inspector role with
# TODO: posture=TrustPosture.DELEGATING; print ALLOW/DENY per item.
____


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Delegation chaining — CEO -> compliance -> agent
# ══════════════════════════════════════════════════════════════════════

# TODO: Build a RoleEnvelope where bank_ceo defines an envelope for
# TODO: compliance_officer with operational allowed_actions review_audit_trail,
# TODO: generate_compliance_report, check_regulatory_status, delegate_to_agent.
# TODO: Give the RoleEnvelope an id, defining_role_address, target_role_address
# TODO: and envelope=ConstraintEnvelopeConfig(id=..., operational=
# TODO: OperationalConstraintConfig(allowed_actions=[...]), ...). Use empty
# TODO: TemporalConstraintConfig / DataAccessConstraintConfig / CommunicationConstraintConfig.
ceo_to_compliance_env = ____
# TODO: Apply the envelope via bank_engine.set_role_envelope(...)
____

# TODO: Build a tighter envelope where compliance_officer defines actions
# TODO: for compliance_agent (read-only review_audit_trail, check_regulatory_status).
compliance_to_agent_env = ____
____

print(f"\n=== Delegation Chain ===")
print(f"CEO -> Compliance Officer -> Compliance Agent")
print(f"\nMonotonic tightening in action:")

# TODO: Iterate ["bank_ceo", "compliance_officer", "compliance_agent"],
# TODO: get_context for each, print clearance + sorted allowed_actions.
chain_roles = ["bank_ceo", "compliance_officer", "compliance_agent"]
____

print(f"\nDelegation audit trail:")
print(f"  CEO granted envelope to compliance_officer")
print(f"  compliance_officer granted envelope to compliance_agent")
print(f"  Setting each envelope adds an entry to the engine's audit trail")
# TODO: Call bank_engine.verify_audit_integrity(). It returns two values: True or
# TODO: False, and a message that says what is wrong (None if nothing is).
audit_ok, audit_problem = ____
print(f"  Audit integrity: {'VALID' if audit_ok else audit_problem}")
print(f"  Audit entries: {count_audit_entries(audit_dir / 'bank.db')}")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Breach simulation — agent exceeds clearance
# ══════════════════════════════════════════════════════════════════════

# TODO: Build an envelope for credit_agent with allowed_actions limited to
# TODO: predict_default and query_application; defining role is ml_lead.
credit_agent_env = ____
____

# TODO: Wrap credit_agent as a PactGovernedAgent.
governed_credit = ____

print(f"\n=== Breach Simulation ===")
print(f"Credit Agent envelope: {sorted(governed_credit.context.allowed_actions)}")
print(f"Credit Agent clearance: {governed_credit.context.effective_clearance_level}")

# TODO: Build a list of (action, description) for permitted + breach actions.
breach_tests = ____

print(f"\nAction verification:")
# TODO: For each action, call bank_engine.verify_action(credit_agent_addr, action),
# TODO: classify ALLOW if verdict.level == "auto_approved" else BLOCK, print row.
____

# TODO: Build a TOP_SECRET KnowledgeItem (production_model_weights, model_internals).
classified_item = ____

# TODO: Use bank_engine.check_access with TrustPosture.SUPERVISED to attempt access.
access_result = ____
print(f"\nClassified access attempt (TOP_SECRET model weights):")
print(f"  Agent clearance: {governed_credit.context.effective_clearance_level}")
print(f"  Item classification: {classified_item.classification}")
print(f"  Decision: {'ALLOW' if access_result.allowed else 'DENY'}")
print(f"  Reason: {access_result.reason}")

print(f"\nFrozen context verification:")
# TODO: Try to mutate governed_credit.context.role_address to prove the
# TODO: dataclass is frozen; catch (AttributeError, TypeError).
try:
    ____
    print("  ERROR: Should have raised FrozenInstanceError!")
except (AttributeError, TypeError) as e:
    print(f"  Self-modification blocked: {type(e).__name__}")
    print(f"  Agents cannot escalate their own privileges")

# TODO: Verify final audit integrity.
audit_ok, audit_problem = ____
print(f"\nFinal audit integrity: {'VALID' if audit_ok else audit_problem}")
print(f"Audit entries: {count_audit_entries(audit_dir / 'bank.db')}")
print(f"The bank's engine recorded its own checks: the action checks and the access")
print(f"that it refused in this task. The refusals in Task 3 are missing: they came")
print(f"from our own function check_cross_org_access, which writes nothing down.")

# TODO: Clean up the temporary YAML files.
____
____

print("\n--- Exercise 1 complete: multi-org governance with KSP bridges ---")
