# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT10 — Exercise 7: Enterprise ML Governance at Scale
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Build large-scale ML governance infrastructure -- model
#   governance registry via DataFlow, policy engine, automated retirement,
#   multi-tenancy isolation, and governance incident simulation.
#
# TASKS:
#   1. Design model governance registry using DataFlow (@db.model + db.express)
#   2. Implement governance policy engine with structured verdicts
#   3. Model retirement automation: DriftMonitor -> PACT clearance downgrade
#   4. Multi-tenancy isolation: one governance engine for each organisation
#   5. Governance incident simulation: bias -> alert -> audit -> remediation
# ════════════════════════════════════════════════════════════════════════
"""
# Do not add "from __future__ import annotations" to this file. It turns the type
# hints into text, and DataFlow needs the real types to build its tables.
import asyncio
import hashlib
import json
import os
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from dataflow import DataFlow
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
# TASK 1: Model governance registry using DataFlow
# ══════════════════════════════════════════════════════════════════════

print("=== Model Governance Registry ===\n")

# The registry lives in a temporary SQLite file, deleted at the end.
_db_tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_db_tmp.close()
_db_path = _db_tmp.name
# When you use db, the log can print "Database connection validation failed". Here you
# can ignore that line: the models are still saved.
# TODO: Create db = DataFlow(...) with the URL f"sqlite:///{_db_path}".
db = ____


@db.model
class GovernedModel:
    """Registry entry for a governed ML model."""

    # TODO: Declare one field per line, as in: model_id: str
    # TODO: Fields: id (int), then model_id, model_name, version,
    # TODO: training_data_hash, adapter_history and clearance_requirement (str),
    # TODO: drift_psi_latest: float = 0.0, drift_check_count: int = 0, and these
    # TODO: str fields with defaults: compliance_status="PENDING",
    # TODO: retirement_status="ACTIVE", registered_at="", last_audit_at="".
    ____


@db.model
class GovernanceEvent:
    """Audit log entry for governance actions."""

    # TODO: id (int), then event_type, model_id, actor, details (JSON text) and
    # TODO: timestamp, all str.
    ____


async def setup_registry():
    """Initialise DataFlow and create governance tables."""
    # TODO: await db.initialize().
    # TODO: Build a list of 3 dicts, for fraud_detector_v1 and fraud_detector_v2
    # TODO: (compliance_status="COMPLIANT") and icu_predictor_v1 ("PENDING").
    # TODO: Give each one model_id, model_name, version, training_data_hash (any
    # TODO: made-up text through hashlib.sha256), adapter_history (json.dumps of a
    # TODO: list), clearance_requirement ("CONFIDENTIAL" or "SECRET"),
    # TODO: compliance_status and registered_at.
    # TODO: For each dict, called model_data:
    # TODO: row = await db.express.create("GovernedModel", model_data).
    # TODO: Append {**model_data, "id": row.get("id")} to created_models; Task 3
    # TODO: needs the id to update the row.
    # TODO: Print one line per model, then return db, created_models.
    ____


dataflow, registered_models = asyncio.run(setup_registry())


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Governance policy engine with structured verdicts
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"=== Governance Policy Engine ===")
print(f"{'=' * 70}\n")


def audited_recently(last_audit_at: str, max_days: int = 90) -> bool:
    """True if the audit date is not empty and is at most max_days old."""
    if not last_audit_at:
        return False
    return (datetime.now() - datetime.fromisoformat(last_audit_at)).days <= max_days


# TODO: Define GOVERNANCE_POLICIES as a list of dicts with keys policy_id,
# TODO: name, description, check (lambda m -> bool), severity (BLOCKING/WARNING).
# TODO: BLOCKING: compliance_status is "COMPLIANT"; drift_psi_latest (0.0 if
# TODO: missing) is below 0.25; training_data_hash is not empty;
# TODO: retirement_status is not "RETIRED".
# TODO: WARNING: audited_recently(m.get("last_audit_at", "")).
GOVERNANCE_POLICIES = ____


def apply_policies(model_metadata: dict) -> dict:
    """Apply all governance policies and produce a structured verdict."""
    # TODO: Return a verdict dict with the keys model_id, timestamp, policies
    # TODO: (a list), overall (starts as "APPROVED"), blocking_violations (a list)
    # TODO: and warnings (a list).
    # TODO: Walk every policy. Append its policy_id, name, severity and status
    # TODO: ("PASS" or "FAIL") to policies.
    # TODO: BLOCKING fail: add the name to blocking_violations, overall="BLOCKED".
    # TODO: WARNING fail: add the name to warnings, and set overall to
    # TODO: "APPROVED_WITH_WARNINGS" unless it is already "BLOCKED".
    ____


# TODO: For each registered model run apply_policies and print verdict block.
____


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Model retirement automation — DriftMonitor -> clearance downgrade
# ══════════════════════════════════════════════════════════════════════

print(f"{'=' * 70}")
print(f"=== Automated Model Retirement ===")
print(f"{'=' * 70}\n")

rng = np.random.default_rng(42)
reference_data = rng.normal(0, 1, (1000, 10))
feature_names = [f"v{i}" for i in range(10)]

# TODO: Define a YAML org: org_id, name, one department (id: ml_ops), and two
# TODO: roles. ops_lead has heads: ml_ops. model_agent has
# TODO: reports_to: ops_lead and agent: true. Under clearances, give ops_lead
# TODO: level secret and model_agent level confidential. model_agent's
# TODO: compartments are [model_weights, production_logs].
retire_org_yaml = ____

# TODO: Write to temp, load, compile, build GovernanceEngine.
retire_file = ____
____
retire_loaded = ____
retire_engine = ____
retire_compiled = ____

# TODO: retire_roles maps node.node_id -> address for each entry of
# TODO: retire_compiled.nodes that has a role_definition and is not vacant.
retire_roles = ____
____

# TODO: level_map maps "restricted", "confidential" and "secret" to
# TODO: ConfidentialityLevel values.
level_map = ____

# TODO: Grant clearances for ops_lead and model_agent.
____


async def simulate_retirement_automation():
    """Simulate consecutive drift -> clearance downgrade + retirement event."""
    # TODO: drift_conn = ConnectionManager("sqlite:///:memory:"), then await
    # TODO: drift_conn.initialize(). Close it at the end (try / finally).
    # TODO: monitor = DriftMonitor(drift_conn, psi_threshold=0.25,
    # TODO: ks_threshold=0.001). Ten features means ten tests, so the strict
    # TODO: ks_threshold avoids false alarms.
    # TODO: await monitor.set_reference_data(model_name="fraud_detector_v1",
    # TODO: reference_data=<reference_data as a polars DataFrame>,
    # TODO: feature_columns=feature_names).
    # TODO: Make three batches of 200 rows with rng.normal(mean, std, (200, 10)):
    # TODO: stable (0, 1), drifted (0.6, 1.3), more drifted (0.8, 1.5). For each,
    # TODO: report = await monitor.check_drift("fraud_detector_v1", <DataFrame>).
    # TODO: Print report.overall_drift_detected and the largest f.psi in
    # TODO: report.feature_results.
    # TODO: If the second and third checks both found drift:
    # TODO:   1. Grant model_agent a new RoleClearance at RESTRICTED, with only the
    # TODO:      production_logs compartment.
    # TODO:   2. await db.express.update("GovernedModel", str(model_record["id"]),
    # TODO:      {...}) for model_record = registered_models[0]. Set
    # TODO:      retirement_status="RETIRING", drift_psi_latest=<largest PSI> and
    # TODO:      compliance_status="NON_COMPLIANT".
    # TODO:   3. await db.express.create("GovernanceEvent", {...}) with
    # TODO:      event_type="RETIREMENT", model_id, actor, details, timestamp.
    # TODO:   4. Read retire_engine.get_context(retire_roles["model_agent"]) and
    # TODO:      print its effective_clearance_level and compartments.
    # TODO:   5. Run apply_policies on a copy of model_record that has the new
    # TODO:      values, and print the verdict.
    ____


asyncio.run(simulate_retirement_automation())
retire_file.unlink()


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Multi-tenancy isolation — one governance engine per organisation
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"=== Multi-Tenancy Isolation ===")
print(f"{'=' * 70}\n")

# TODO: Define two YAML orgs, bank_alpha and bank_beta. Each has one department
# TODO: (ml_team) and one role with heads: ml_team and agent: true.
# TODO: Call the roles alpha_agent and beta_agent. Give each confidential
# TODO: clearance on its own compartments: [alpha_models, alpha_logs] and
# TODO: [beta_models, beta_logs].
org_a_yaml = ____

org_b_yaml = ____

# TODO: For each, write to temp file, load_org_yaml, compile_org, build engine.
file_a = ____
____
file_b = ____
____

loaded_a = ____
loaded_b = ____

# The sqlite store keeps an audit trail. By default an engine keeps none.
audit_dir = Path(tempfile.mkdtemp())
# TODO: Build one GovernanceEngine per bank from its org_definition, with
# TODO: store_backend="sqlite" and store_url=str(audit_dir / "alpha.db") for one,
# TODO: str(audit_dir / "beta.db") for the other.
engine_a = ____
engine_b = ____

compiled_a = ____
compiled_b = ____

roles_a = ____
____

roles_b = ____
____

# TODO: Grant CONFIDENTIAL clearances to each org's agent on its own compartments.
____

____

# TODO: Build two CONFIDENTIAL KnowledgeItems: alpha_fraud_model, owned by
# TODO: roles_a["alpha_agent"] with compartment alpha_models, and
# TODO: beta_fraud_model, owned by roles_b["beta_agent"] with compartment
# TODO: beta_models.
# TODO: For each engine, call check_access(role address, item,
# TODO: TrustPosture.SUPERVISED).
from pact.governance import KnowledgeItem

alpha_model = ____

beta_model = ____

banks = {"alpha": (engine_a, roles_a), "beta": (engine_b, roles_b)}


def request_access(role_id: str, bank: str, item: KnowledgeItem) -> tuple[bool, str]:
    """Ask the bank that owns the item. The role must belong to that bank."""
    engine, roles = banks[bank]
    # TODO: If role_id is not in roles, return False and a reason.
    ____
    # TODO: decision = engine.check_access(roles[role_id], item,
    # TODO: TrustPosture.SUPERVISED). Return decision.allowed and decision.reason.
    ____
    ____


print(f"Bank Alpha agent accessing Alpha model:")
result_a = ____
print(f"  {'ALLOW' if result_a.allowed else 'DENY'}: {result_a.reason}")

print(f"\nBank Beta agent accessing Beta model:")
result_b = ____
print(f"  {'ALLOW' if result_b.allowed else 'DENY'}: {result_b.reason}")

print(f"\nBank Alpha agent asking Bank Beta for the Beta model:")
cross_allowed, cross_reason = request_access("alpha_agent", "beta", beta_model)
print(f"  {'ALLOW' if cross_allowed else 'DENY'}: {cross_reason}")

print(f"\nHow the two banks are kept apart:")
print(f"  Each bank has its own GovernanceEngine, roles and audit trail.")
print(f"  Our function request_access refuses a role that the bank does not have.")
print(f"  It must look the role up by name, because both banks' agents have the same")
print(f"  address here: {roles_a['alpha_agent']} and {roles_b['beta_agent']}.")
print()

# TODO: Call verify_audit_integrity() on each engine. It returns two values: True
# TODO: or False, and a message. Then delete the two YAML files.
integrity_a, _ = ____
integrity_b, _ = ____
for bank, db_file, intact in [
    ("Alpha", "alpha.db", integrity_a),
    ("Beta", "beta.db", integrity_b),
]:
    entries = count_audit_entries(audit_dir / db_file)
    print(f"  Bank {bank} audit: {'VALID' if intact else 'BROKEN'}, {entries} entries")

____
____


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Governance incident simulation
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"=== Governance Incident Simulation ===")
print(f"{'=' * 70}\n")

loader = ASCENTDataLoader()
fraud_data = loader.load("ascent04", "credit_card_fraud.parquet")

# TODO: Build feature matrix + target as in earlier exercises and stratified split.
feature_cols = ____
X = ____
y = ____

X_train, X_test, y_train, y_test = ____

# TODO: Train an incident_model = GradientBoostingClassifier (n_estimators=30,
# TODO: max_depth=4, random_state=42).
incident_model = ____
____

# TODO: Identify high_value (>75th pct) and low_value (<=25th pct) masks
# TODO: on the test set's amount column (the last column of X_test).
amount_test = ____
high_value_mask = ____
low_value_mask = ____

# The simulated fault: a rushed rule flags every transaction above the 90th
# percentile of amount, whatever the model says.
# TODO: y_pred = the model's predictions, set to 1 wherever amount_test is above
# TODO: its 90th percentile.
y_pred = ____
____

# TODO: The false positive rate (FPR) is the share of genuine transactions
# TODO: (y_test == 0) that are flagged. Compute it inside each mask, then the gap.
high_value_fpr = ____
low_value_fpr = ____
fpr_gap = ____

print(f"Incident check: false alarms by transaction amount")
print(f"  High-value transaction FPR: {high_value_fpr:.4f}")
print(f"  Low-value transaction FPR: {low_value_fpr:.4f}")
print(f"  FPR gap: {fpr_gap:.4f} ({'ALERT' if fpr_gap > 0.05 else 'OK'})")

if fpr_gap > 0.05:
    # TODO: Print the five steps of the response: alert (the gap), audit (what is
    # TODO: now out of date), root cause (the amount rule), remediation, and who is
    # TODO: accountable.
    ____

    # TODO: Inside log_incident(), await db.express.create("GovernanceEvent",
    # TODO: {...}) with event_type="POLICY_VIOLATION", model_id, actor, details
    # TODO: (json.dumps of both FPRs, the gap and the remediation), timestamp.
    async def log_incident():
        ____

    asyncio.run(log_incident())

# TODO: Close the registry with asyncio.run(dataflow.close_async()).
# In a notebook, write await dataflow.close_async() instead.
____

# Remove the temporary database
Path(_db_path).unlink(missing_ok=True)

print("\n--- Exercise 7 complete: enterprise ML governance at scale ---")
