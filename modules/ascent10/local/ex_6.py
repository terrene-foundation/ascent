# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT10 — Exercise 6: Regulatory Compliance Automation with PACT
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Build automated compliance checking -- define regulation
#   schemas as Signatures, write an audit function that checks them with
#   rules, trigger audits from DriftMonitor alerts, and register the check
#   with Nexus.
#
# TASKS:
#   1. Define compliance schema using Signature for EU AI Act, MAS TRM,
#      SG AI Verify, PDPA
#   2. Write run_compliance_audit, a function that checks governance artefacts
#   3. Run audit on governed pipeline, generate remediation recommendations
#   4. Continuous compliance: a DriftMonitor alert triggers the audit
#   5. Deploy compliance checker as Nexus endpoint
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from kaizen import Signature, InputField, OutputField
from kailash.db.connection import ConnectionManager
from kailash_ml.engines.drift_monitor import DriftMonitor
from kailash.trust import ConfidentialityLevel, TrustPosture
from pact import GovernanceEngine, PactGovernedAgent, compile_org, load_org_yaml
from pact.governance import RoleClearance, RoleEnvelope
from kailash.trust.pact.config import (
    ConstraintEnvelopeConfig,
    OperationalConstraintConfig,
    TemporalConstraintConfig,
    DataAccessConstraintConfig,
    CommunicationConstraintConfig,
)
from kailash.trust.pact.stores import SqliteAuditLog
from nexus import Nexus

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()


def count_audit_entries(db_path: Path) -> int:
    """Number of records in an audit file. 0 means that nothing was recorded."""
    return len(SqliteAuditLog(str(db_path)).get_all_entries())


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Define compliance schemas using Signature
# ══════════════════════════════════════════════════════════════════════

print("=== Compliance Schemas (Regulation -> Assertion Predicates) ===\n")

# Not all four are laws. The PDPA and the EU AI Act are, and the articles used here are
# the Act's duties for high-risk systems. For uses such as credit scoring they apply
# from 2 December 2027. The MAS TRM Guidelines are supervisory guidance, and AI Verify
# is voluntary.

# The four Signatures below are schemas only: they list what each check reads and
# returns. The audit in Task 2 uses plain rules and never runs a language model.


class EUAIActComplianceSignature(Signature):
    """EU AI Act compliance check for high-risk AI systems."""

    # TODO: One field looks like this:
    # TODO:   model_card_exists: bool = InputField(desc="Whether a model card exists")
    # TODO: Every input below is a bool unless marked; every output is a str.
    # TODO: InputFields for model_card_exists, bias_audit_conducted,
    # TODO: human_oversight_defined, risk_category (str), audit_trail_active,
    # TODO: drift_monitoring_active.
    # TODO: OutputFields for overall_status, article_verdicts, remediation_actions.
    ____


class MASTRMComplianceSignature(Signature):
    """MAS Technology Risk Management compliance check."""

    # TODO: InputFields for governance_framework_active, audit_trail_integrity,
    # TODO: model_risk_documented, change_management_logged, incident_response_defined.
    # TODO: OutputFields overall_status, section_verdicts, remediation_actions.
    ____


class SGAIVerifySignature(Signature):
    """Singapore AI Verify framework compliance check."""

    # TODO: InputFields for accountability_chain, fairness_audit, transparency_docs,
    # TODO: explainability_available, data_governance.
    # TODO: OutputFields overall_status, pillar_verdicts, remediation_actions.
    ____


class PDPAComplianceSignature(Signature):
    """Singapore PDPA (Personal Data Protection Act) compliance check."""

    # TODO: InputFields for consent_documented, data_minimisation, access_controls,
    # TODO: retention_policy, breach_notification.
    # TODO: OutputFields overall_status, obligation_verdicts, remediation_actions.
    ____


# TODO: Build REGULATION_SCHEMAS, a dict that maps each regulation name to
# TODO:   {"assertions": [(assertion_name, predicate), ...]}
# TODO: A predicate is a string of artefact names joined by " AND ", for example
# TODO:   ("Art 9 - Risk Management", "model_card_exists AND drift_monitoring_active")
# TODO: Use the artefact names declared in the four classes above. Cover:
# TODO:   "EU AI Act": Art 9 risk management, Art 10 data governance
# TODO:     (bias_audit_conducted), Art 12 record-keeping, Art 13 transparency,
# TODO:     Art 14 human oversight
# TODO:   "MAS TRM": risk management framework, audit records, system
# TODO:     availability (drift_monitoring_active), incident management
# TODO:     (incident_response_defined)
# TODO:   "SG AI Verify": accountability, fairness, transparency,
# TODO:     explainability (explainability_available)
# TODO:   "PDPA": consent, purpose limitation (data_minimisation), protection
# TODO:     (access_controls), retention limitation (retention_policy)
REGULATION_SCHEMAS = ____

for reg_name, schema in REGULATION_SCHEMAS.items():
    print(f"{reg_name}:")
    for assertion_name, predicate in schema["assertions"]:
        print(f"  {assertion_name}: {predicate}")
    print()


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Implement the compliance audit (rules only, no language model)
# ══════════════════════════════════════════════════════════════════════

print(f"{'=' * 70}")
print(f"=== Compliance Audit ===")
print(f"{'=' * 70}\n")


def run_compliance_audit(artefacts: dict) -> dict:
    """Run compliance audit against all regulation schemas."""
    # TODO: Return a report dict with these keys:
    # TODO:   audit_id (such as f"audit-{uuid.uuid4().hex[:8]}"),
    # TODO:   timestamp (datetime.now().isoformat()), overall_status, and
    # TODO:   regulations, which maps each regulation name to
    # TODO:     {"status": ..., "assertions": [...], "remediation": [...]}
    # TODO: Split each predicate on " AND ". The assertion passes only if every
    # TODO: term is True in artefacts (treat a missing term as False).
    # TODO: Append {"name", "predicate", "status"} to assertions, where status is
    # TODO: "PASS" or "FAIL".
    # TODO: For a FAIL, append f"{assertion_name}: missing ..." to remediation and
    # TODO: set the regulation's status and overall_status to "NON_COMPLIANT".
    # TODO: Both start as "COMPLIANT".
    ____


# TODO: Build a pipeline_artefacts dict holding every artefact name used in your
# TODO: predicates. Set incident_response_defined, explainability_available and
# TODO: retention_policy to False, so that the audit finds three gaps. Set the
# TODO: others to True.
pipeline_artefacts = ____


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Run audit on governed pipeline, generate remediation
# ══════════════════════════════════════════════════════════════════════

# TODO: Run run_compliance_audit on pipeline_artefacts.
audit_report = ____

print(f"Audit ID: {audit_report['audit_id']}")
print(f"Timestamp: {audit_report['timestamp']}")
print(f"Overall Status: {audit_report['overall_status']}\n")

# TODO: For each regulation print status, per-assertion PASS/FAIL, and
# TODO: any remediation strings.
____

print(f"=== Remediation Plan ===")
# TODO: Aggregate every regulation's remediation entries into a single list
# TODO: and print as a numbered plan; print "No remediation actions" if empty.
all_remediation = []
____


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Continuous compliance — DriftMonitor triggers audit
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"=== Continuous Compliance Monitoring ===")
print(f"{'=' * 70}\n")

rng = np.random.default_rng(42)
reference_data = rng.normal(0, 1, (1000, 10))
feature_names = [f"feature_{i}" for i in range(10)]


def on_drift_detected(drift_report, pipeline_artefacts: dict) -> dict:
    """Callback: when drift is flagged, invalidate stale artefacts and audit."""
    # TODO: Copy pipeline_artefacts. If drift_report.overall_drift_detected is
    # TODO: True, set bias_audit_conducted=False in the copy: the old bias audit
    # TODO: no longer describes the new data.
    # TODO: Return run_compliance_audit(copy).
    ____


async def _run_continuous_compliance():
    """Set up DriftMonitor, run drift checks, trigger compliance audits."""
    # TODO: conn = ConnectionManager("sqlite:///:memory:"), then await
    # TODO: conn.initialize().
    conn = ____
    ____
    try:
        # Ten features means ten tests. A strict ks_threshold avoids false alarms.
        # TODO: monitor = DriftMonitor(conn, psi_threshold=0.2, ks_threshold=0.001).
        monitor = ____
        # TODO: ref_df = reference_data as a polars DataFrame with
        # TODO: schema=feature_names. Then await monitor.set_reference_data(
        # TODO: model_name="compliance_monitor", reference_data=ref_df,
        # TODO: feature_columns=feature_names).
        ref_df = ____
        ____

        # TODO: Stable week: 1,000 rows from rng.normal(0, 1, ...), as a polars
        # TODO: DataFrame. Then await monitor.check_drift("compliance_monitor", ...).
        stable_df = ____
        stable_report = ____
        print(f"Week 1 (stable): drift={stable_report.overall_drift_detected}")
        if not stable_report.overall_drift_detected:
            print(f"  No compliance audit triggered.\n")

        # TODO: Drifted week: the same, from rng.normal(0.8, 1.5, ...).
        drifted_df = ____
        drift_report = ____
        print(f"Week 2 (drift): drift={drift_report.overall_drift_detected}")

        if drift_report.overall_drift_detected:
            print(f"  Drift detected -> triggering compliance audit...\n")
            # TODO: drift_audit = on_drift_detected(...) for this report.
            drift_audit = ____
            print(f"  Audit Status: {drift_audit['overall_status']}")
            for reg_name, reg_result in drift_audit["regulations"].items():
                if reg_result["status"] != "COMPLIANT":
                    print(f"  {reg_name}: {reg_result['status']}")
                    for action in reg_result["remediation"]:
                        print(f"    - {action}")
    finally:
        await conn.close()


asyncio.run(_run_continuous_compliance())

print(f"\nContinuous compliance loop:")
print(f"  DriftMonitor (PSI > 0.2) -> compliance audit -> Remediation Plan")
print(f"  A person still reviews the plan and approves each fix.")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Deploy compliance checker as Nexus endpoint
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"=== Nexus Compliance Endpoint ===")
print(f"{'=' * 70}\n")

# TODO: Create the app with Nexus(). You register the handler on it below.
app = ____


async def compliance_check_handler(model_id: str) -> dict:
    """Nexus endpoint: submit model_id, receive compliance report."""
    # TODO: Run run_compliance_audit on pipeline_artefacts, set
    # TODO: report["model_id"] = model_id, and return the report.
    ____


# TODO: Register the handler with app.register_handler(name, function,
# TODO: description=...). Use the name "compliance_check".
____

# The server is not started here. We call the same function directly instead.
print(f"Registered handler: compliance_check")
print(f"  Route once app.start() runs: POST /workflows/compliance_check/execute")
print(f"  Input: {{'model_id': 'credit_fraud_detector_v1'}}")

# TODO: Call compliance_check_handler("credit_fraud_detector_v1") with asyncio.run(...).
# In a notebook, write await before the call instead of asyncio.run(...).
demo_report = ____

print(f"  Output:")
print(f"    audit_id: {demo_report['audit_id']}")
print(f"    model_id: {demo_report['model_id']}")
print(f"    overall_status: {demo_report['overall_status']}")
print(f"    regulations checked: {list(demo_report['regulations'].keys())}")

# TODO: Define a YAML org for the compliance service: org_id, name, one
# TODO: department (id: audit), and two roles. audit_admin has
# TODO: heads: audit. audit_agent has reports_to: audit_admin and
# TODO: agent: true. Under clearances, give audit_admin level secret and
# TODO: audit_agent level confidential, each with a compartments list.
compliance_org_yaml = ____

# TODO: Write the YAML to a temp file, load it with load_org_yaml, and build
# TODO: GovernanceEngine(comp_loaded.org_definition, store_backend="sqlite",
# TODO: store_url=str(audit_db)). The sqlite store keeps an audit trail. By
# TODO: default an engine keeps none.
audit_db = Path(tempfile.mkdtemp()) / "audit.db"
comp_file = ____
____
comp_loaded = ____
comp_engine = ____

# TODO: comp_compiled = compile_org(comp_loaded.org_definition). Then build
# TODO: comp_roles, a dict of node.node_id -> address, from comp_compiled.nodes,
# TODO: keeping nodes that have a role_definition and are not vacant.
comp_compiled = ____
comp_roles = ____
____

# TODO: level_map maps "confidential" and "secret" to ConfidentialityLevel values.
level_map = ____
# TODO: Grant clearances on the engine for both roles.
____

# TODO: Set an envelope for audit_agent with allowed actions
# TODO: [run_audit, read_model_card, read_drift_status, generate_report].
audit_env = ____
____

# TODO: Wrap audit_agent in PactGovernedAgent.
governed_audit = ____

print(f"\nCompliance agent governance:")
print(f"  Clearance: {governed_audit.context.effective_clearance_level}")
print(f"  Actions: {sorted(governed_audit.context.allowed_actions)}")

# TODO: Verify each action via comp_engine.verify_action and print ALLOW/BLOCK.
____

# TODO: Call comp_engine.verify_audit_integrity(), which returns two values: True
# TODO: or False, and a message (None if all is well). Then delete the YAML file.
audit_ok, audit_problem = ____
print(f"\nAudit integrity: {'VALID' if audit_ok else audit_problem}")
print(f"Audit entries: {count_audit_entries(audit_db)}")

____

print(
    "\n--- Exercise 6 complete: regulatory compliance automation with PACT + Nexus ---"
)
