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

_db_tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_db_tmp.close()
_db_path = _db_tmp.name
# When you use db, the log can print "Database connection validation failed". Here you
# can ignore that line: the models are still saved.
db = DataFlow(f"sqlite:///{_db_path}")


@db.model
class GovernedModel:
    """Registry entry for a governed ML model."""

    id: int
    model_id: str
    model_name: str
    version: str
    training_data_hash: str
    adapter_history: str  # JSON list of adapter versions
    clearance_requirement: str  # ConfidentialityLevel name
    drift_psi_latest: float = 0.0
    drift_check_count: int = 0
    compliance_status: str = "PENDING"
    retirement_status: str = "ACTIVE"
    registered_at: str = ""
    last_audit_at: str = ""


@db.model
class GovernanceEvent:
    """Audit log entry for governance actions."""

    id: int
    event_type: str  # REGISTRATION, DRIFT_CHECK, POLICY_VIOLATION, RETIREMENT
    model_id: str
    actor: str  # D/T/R address of the actor
    details: str  # JSON details
    timestamp: str


async def setup_registry():
    """Initialise DataFlow and create governance tables."""
    await db.initialize()

    # Register models in the governance registry. The hashes are of made-up text;
    # a real registry would hash the training files themselves.
    models_to_register = [
        {
            "model_id": "fraud_detector_v1",
            "model_name": "Credit Card Fraud Detector",
            "version": "1.0.0",
            "training_data_hash": hashlib.sha256(b"fraud_training_data_v1").hexdigest()[
                :16
            ],
            "adapter_history": json.dumps([]),
            "clearance_requirement": "CONFIDENTIAL",
            "compliance_status": "COMPLIANT",
            "registered_at": datetime.now().isoformat(),
        },
        {
            "model_id": "fraud_detector_v2",
            "model_name": "Credit Card Fraud Detector (DP)",
            "version": "2.0.0",
            "training_data_hash": hashlib.sha256(
                b"fraud_training_data_v2_dp"
            ).hexdigest()[:16],
            "adapter_history": json.dumps(["lora_r16_sft_v1"]),
            "clearance_requirement": "SECRET",
            "compliance_status": "COMPLIANT",
            "registered_at": datetime.now().isoformat(),
        },
        {
            "model_id": "icu_predictor_v1",
            "model_name": "ICU Outcome Predictor (Federated)",
            "version": "1.0.0",
            "training_data_hash": hashlib.sha256(b"federated_icu_data").hexdigest()[
                :16
            ],
            "adapter_history": json.dumps([]),
            "clearance_requirement": "SECRET",
            "compliance_status": "PENDING",
            "registered_at": datetime.now().isoformat(),
        },
    ]

    created_models = []
    for model_data in models_to_register:
        create_result = await db.express.create("GovernedModel", model_data)
        # Capture the auto-assigned id alongside the original payload
        enriched = {**model_data, "id": create_result.get("id")}
        created_models.append(enriched)

    print(f"Registered {len(created_models)} models in governance registry:\n")
    print(f"{'Model ID':<25} {'Version':<10} {'Clearance':<15} {'Status':<12}")
    print("-" * 65)
    for m in created_models:
        print(
            f"{m['model_id']:<25} {m['version']:<10} "
            f"{m['clearance_requirement']:<15} {m['compliance_status']:<12}"
        )

    return db, created_models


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


# Define policies as structured rules
GOVERNANCE_POLICIES = [
    {
        "policy_id": "POL-001",
        "name": "Compliance status required",
        "description": "Model must have COMPLIANT status before production deployment",
        "check": lambda m: m.get("compliance_status") == "COMPLIANT",
        "severity": "BLOCKING",
    },
    {
        "policy_id": "POL-002",
        "name": "Drift threshold",
        "description": "Model PSI must be below 0.25 for continued production use",
        "check": lambda m: m.get("drift_psi_latest", 0.0) < 0.25,
        "severity": "BLOCKING",
    },
    {
        "policy_id": "POL-003",
        "name": "Training data provenance",
        "description": "Training data hash must be non-empty (provenance tracked)",
        "check": lambda m: bool(m.get("training_data_hash")),
        "severity": "BLOCKING",
    },
    {
        "policy_id": "POL-004",
        "name": "Retirement status",
        "description": "Model must not be in RETIRED status",
        "check": lambda m: m.get("retirement_status") != "RETIRED",
        "severity": "BLOCKING",
    },
    {
        "policy_id": "POL-005",
        "name": "Audit recency",
        "description": "Model should have been audited within the last 90 days",
        "check": lambda m: audited_recently(m.get("last_audit_at", "")),
        "severity": "WARNING",
    },
]


def apply_policies(model_metadata: dict) -> dict:
    """Apply all governance policies to a model and produce a structured verdict."""
    verdict = {
        "model_id": model_metadata.get("model_id", "unknown"),
        "timestamp": datetime.now().isoformat(),
        "policies": [],
        "overall": "APPROVED",
        "blocking_violations": [],
        "warnings": [],
    }

    for policy in GOVERNANCE_POLICIES:
        passed = policy["check"](model_metadata)
        result = {
            "policy_id": policy["policy_id"],
            "name": policy["name"],
            "severity": policy["severity"],
            "status": "PASS" if passed else "FAIL",
        }
        verdict["policies"].append(result)

        if not passed:
            if policy["severity"] == "BLOCKING":
                verdict["blocking_violations"].append(policy["name"])
                verdict["overall"] = "BLOCKED"
            else:
                verdict["warnings"].append(policy["name"])
                if verdict["overall"] != "BLOCKED":
                    verdict["overall"] = "APPROVED_WITH_WARNINGS"

    return verdict


# Apply policies to each registered model
for model_data in registered_models:
    verdict = apply_policies(model_data)
    print(f"Model: {verdict['model_id']}")
    print(f"  Overall: {verdict['overall']}")
    for p in verdict["policies"]:
        marker = "PASS" if p["status"] == "PASS" else "FAIL"
        print(f"  [{marker}] {p['policy_id']}: {p['name']} ({p['severity']})")
    if verdict["blocking_violations"]:
        print(f"  BLOCKED by: {verdict['blocking_violations']}")
    if verdict["warnings"]:
        print(f"  Warnings: {verdict['warnings']}")
    print()


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Model retirement automation — DriftMonitor -> clearance downgrade
# ══════════════════════════════════════════════════════════════════════

print(f"{'=' * 70}")
print(f"=== Automated Model Retirement ===")
print(f"{'=' * 70}\n")

# Set up drift monitoring
rng = np.random.default_rng(42)
reference_data = rng.normal(0, 1, (1000, 10))
feature_names = [f"v{i}" for i in range(10)]

# Set up PACT governance for retirement
retire_org_yaml = """
org_id: model_lifecycle
name: "Model Lifecycle Management"

departments:
  - id: ml_ops
    name: "ML Operations"

roles:
  - id: ops_lead
    name: "ML Operations Lead"
    heads: ml_ops

  - id: model_agent
    name: "Model Serving Agent"
    reports_to: ops_lead
    agent: true

clearances:
  - role: ops_lead
    level: secret
    compartments: [model_weights, production_logs, drift_metrics]
  - role: model_agent
    level: confidential
    compartments: [model_weights, production_logs]
"""

retire_file = Path(tempfile.mktemp(suffix=".yaml"))
retire_file.write_text(retire_org_yaml)
retire_loaded = load_org_yaml(str(retire_file))
retire_engine = GovernanceEngine(retire_loaded.org_definition)
retire_compiled = compile_org(retire_loaded.org_definition)

retire_roles = {}
for addr, node in retire_compiled.nodes.items():
    if node.role_definition is not None and not node.is_vacant:
        retire_roles[node.node_id] = addr

level_map = {
    "confidential": ConfidentialityLevel.CONFIDENTIAL,
    "secret": ConfidentialityLevel.SECRET,
    "restricted": ConfidentialityLevel.RESTRICTED,
}

for cs in retire_loaded.clearances:
    if cs.role_id in retire_roles:
        clearance = RoleClearance(
            role_address=retire_roles[cs.role_id],
            max_clearance=level_map[cs.level],
            compartments=frozenset(cs.compartments),
            granted_by_role_address="system_init",
        )
        retire_engine.grant_clearance(retire_roles[cs.role_id], clearance)


async def simulate_retirement_automation():
    """Simulate: drift on two checks in a row -> downgrade + start retirement."""
    drift_conn = ConnectionManager("sqlite:///:memory:")
    await drift_conn.initialize()
    try:
        monitor = DriftMonitor(
            drift_conn,
            psi_threshold=0.25,
            ks_threshold=0.001,  # Ten features, ten tests: avoid false alarms
        )
        ref_df = pl.DataFrame(reference_data, schema=feature_names)
        await monitor.set_reference_data(
            model_name="fraud_detector_v1",
            reference_data=ref_df,
            feature_columns=feature_names,
        )

        def _max_psi(report) -> float:
            if not report.feature_results:
                return 0.0
            return max(f.psi for f in report.feature_results)

        # Week 1: stable
        stable_data = rng.normal(0, 1, (200, 10))
        stable_df = pl.DataFrame(stable_data, schema=feature_names)
        report_1 = await monitor.check_drift("fraud_detector_v1", stable_df)
        print(f"Check 1 (stable): drift={report_1.overall_drift_detected}")

        # Week 2: drift begins
        drifted_data_1 = rng.normal(0.6, 1.3, (200, 10))
        drifted_df_1 = pl.DataFrame(drifted_data_1, schema=feature_names)
        report_2 = await monitor.check_drift("fraud_detector_v1", drifted_df_1)
        psi_2 = _max_psi(report_2)
        print(
            f"Check 2 (mild drift): drift={report_2.overall_drift_detected}, "
            f"max_PSI={psi_2:.4f}"
        )

        # Week 3: drift persists
        drifted_data_2 = rng.normal(0.8, 1.5, (200, 10))
        drifted_df_2 = pl.DataFrame(drifted_data_2, schema=feature_names)
        report_3 = await monitor.check_drift("fraud_detector_v1", drifted_df_2)
        psi_3 = _max_psi(report_3)
        print(
            f"Check 3 (persistent drift): drift={report_3.overall_drift_detected}, "
            f"max_PSI={psi_3:.4f}"
        )

        consecutive_drift = (
            report_2.overall_drift_detected and report_3.overall_drift_detected
        )

        if consecutive_drift:
            print(f"\nTwo consecutive drift alerts -> triggering retirement protocol:")

            # Step 1: Downgrade PACT clearance to RESTRICTED
            restricted_clearance = RoleClearance(
                role_address=retire_roles["model_agent"],
                max_clearance=ConfidentialityLevel.RESTRICTED,
                compartments=frozenset(
                    ["production_logs"]
                ),  # Remove model_weights access
                granted_by_role_address=retire_roles["ops_lead"],
            )
            retire_engine.grant_clearance(
                retire_roles["model_agent"], restricted_clearance
            )
            print(f"  1. Clearance downgraded to RESTRICTED")

            # Step 2: Update registry
            model_record = registered_models[0]
            await db.express.update(
                "GovernedModel",
                str(model_record["id"]),
                {
                    "retirement_status": "RETIRING",
                    "drift_psi_latest": float(psi_3),
                    "compliance_status": "NON_COMPLIANT",
                },
            )
            print(f"  2. Registry updated: status=RETIRING, PSI={psi_3:.4f}")

            # Step 3: Log governance event
            await db.express.create(
                "GovernanceEvent",
                {
                    "event_type": "RETIREMENT",
                    "model_id": model_record["model_id"],
                    "actor": retire_roles["ops_lead"],
                    "details": json.dumps(
                        {
                            "reason": "Consecutive drift alerts",
                            "psi_values": [psi_2, psi_3],
                            "new_clearance": "RESTRICTED",
                        }
                    ),
                    "timestamp": datetime.now().isoformat(),
                },
            )
            print(f"  3. Governance event logged")

            # Step 4: Verify restricted agent cannot access model weights
            ctx = retire_engine.get_context(retire_roles["model_agent"])
            print(f"  4. Agent clearance now: {ctx.effective_clearance_level}")
            print(f"     Compartments: {sorted(ctx.compartments)}")

            # Re-apply policies using the in-memory record updated with new state
            updated_model = {
                **model_record,
                "retirement_status": "RETIRING",
                "drift_psi_latest": float(psi_3),
                "compliance_status": "NON_COMPLIANT",
            }
            verdict = apply_policies(updated_model)
            print(f"  5. Policy verdict: {verdict['overall']}")
            for v in verdict["blocking_violations"]:
                print(f"     BLOCKED: {v}")

        else:
            print(f"\nNo consecutive drift -- model remains active.")
    finally:
        await drift_conn.close()


asyncio.run(simulate_retirement_automation())
retire_file.unlink()


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Multi-tenancy isolation — one governance engine per organisation
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"=== Multi-Tenancy Isolation ===")
print(f"{'=' * 70}\n")

# Two organisations sharing the same infrastructure
org_a_yaml = """
org_id: bank_alpha
name: "Bank Alpha"
departments:
  - id: ml_team
    name: "ML Team"
roles:
  - id: alpha_agent
    name: "Alpha ML Agent"
    heads: ml_team
    agent: true
clearances:
  - role: alpha_agent
    level: confidential
    compartments: [alpha_models, alpha_logs]
"""

org_b_yaml = """
org_id: bank_beta
name: "Bank Beta"
departments:
  - id: ml_team
    name: "ML Team"
roles:
  - id: beta_agent
    name: "Beta ML Agent"
    heads: ml_team
    agent: true
clearances:
  - role: beta_agent
    level: confidential
    compartments: [beta_models, beta_logs]
"""

file_a = Path(tempfile.mktemp(suffix=".yaml"))
file_a.write_text(org_a_yaml)
file_b = Path(tempfile.mktemp(suffix=".yaml"))
file_b.write_text(org_b_yaml)

loaded_a = load_org_yaml(str(file_a))
loaded_b = load_org_yaml(str(file_b))

# The sqlite store keeps an audit trail. By default an engine keeps none.
audit_dir = Path(tempfile.mkdtemp())
engine_a = GovernanceEngine(
    loaded_a.org_definition,
    store_backend="sqlite",
    store_url=str(audit_dir / "alpha.db"),
)
engine_b = GovernanceEngine(
    loaded_b.org_definition,
    store_backend="sqlite",
    store_url=str(audit_dir / "beta.db"),
)

compiled_a = compile_org(loaded_a.org_definition)
compiled_b = compile_org(loaded_b.org_definition)

roles_a = {}
for addr, node in compiled_a.nodes.items():
    if node.role_definition is not None and not node.is_vacant:
        roles_a[node.node_id] = addr

roles_b = {}
for addr, node in compiled_b.nodes.items():
    if node.role_definition is not None and not node.is_vacant:
        roles_b[node.node_id] = addr

# Grant clearances
for cs in loaded_a.clearances:
    if cs.role_id in roles_a:
        engine_a.grant_clearance(
            roles_a[cs.role_id],
            RoleClearance(
                role_address=roles_a[cs.role_id],
                max_clearance=ConfidentialityLevel.CONFIDENTIAL,
                compartments=frozenset(cs.compartments),
                granted_by_role_address="system_init",
            ),
        )

for cs in loaded_b.clearances:
    if cs.role_id in roles_b:
        engine_b.grant_clearance(
            roles_b[cs.role_id],
            RoleClearance(
                role_address=roles_b[cs.role_id],
                max_clearance=ConfidentialityLevel.CONFIDENTIAL,
                compartments=frozenset(cs.compartments),
                granted_by_role_address="system_init",
            ),
        )

# One model for each bank, to test that the banks are kept apart
from pact.governance import KnowledgeItem

alpha_model = KnowledgeItem(
    item_id="alpha_fraud_model",
    classification=ConfidentialityLevel.CONFIDENTIAL,
    owning_unit_address=roles_a.get("alpha_agent", "R1"),
    compartments=frozenset(["alpha_models"]),
)

beta_model = KnowledgeItem(
    item_id="beta_fraud_model",
    classification=ConfidentialityLevel.CONFIDENTIAL,
    owning_unit_address=roles_b.get("beta_agent", "R1"),
    compartments=frozenset(["beta_models"]),
)

banks = {"alpha": (engine_a, roles_a), "beta": (engine_b, roles_b)}


def request_access(role_id: str, bank: str, item: KnowledgeItem) -> tuple[bool, str]:
    """Ask the bank that owns the item. The role must belong to that bank."""
    engine, roles = banks[bank]
    if role_id not in roles:
        return False, f"{role_id} is not a role of bank {bank}"
    decision = engine.check_access(roles[role_id], item, TrustPosture.SUPERVISED)
    return decision.allowed, decision.reason


print(f"Bank Alpha agent accessing Alpha model:")
result_a = engine_a.check_access(
    roles_a["alpha_agent"], alpha_model, TrustPosture.SUPERVISED
)
print(f"  {'ALLOW' if result_a.allowed else 'DENY'}: {result_a.reason}")

print(f"\nBank Beta agent accessing Beta model:")
result_b = engine_b.check_access(
    roles_b["beta_agent"], beta_model, TrustPosture.SUPERVISED
)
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

integrity_a, _ = engine_a.verify_audit_integrity()
integrity_b, _ = engine_b.verify_audit_integrity()
for bank, db_file, intact in [
    ("Alpha", "alpha.db", integrity_a),
    ("Beta", "beta.db", integrity_b),
]:
    entries = count_audit_entries(audit_dir / db_file)
    print(f"  Bank {bank} audit: {'VALID' if intact else 'BROKEN'}, {entries} entries")

file_a.unlink()
file_b.unlink()


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Governance incident simulation
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"=== Governance Incident Simulation ===")
print(f"{'=' * 70}\n")

# Load fraud data for bias detection
loader = ASCENTDataLoader()
fraud_data = loader.load("ascent04", "credit_card_fraud.parquet")

feature_cols = [c for c in fraud_data.columns if c.startswith("v")]
X = fraud_data.select(feature_cols + ["amount"]).to_numpy()
y = fraud_data["is_fraud"].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

incident_model = GradientBoostingClassifier(
    n_estimators=30, max_depth=4, random_state=42
)
incident_model.fit(X_train, y_train)

amount_test = X_test[:, -1]
high_value_mask = amount_test > np.percentile(amount_test, 75)
low_value_mask = amount_test <= np.percentile(amount_test, 25)

# The simulated fault: a rushed rule flags every transaction above the 90th
# percentile of amount, whatever the model says.
y_pred = incident_model.predict(X_test)
y_pred[amount_test > np.percentile(amount_test, 90)] = 1

# False positive rate: the share of genuine transactions that are flagged
genuine = y_test == 0
high_value_fpr = (y_pred[high_value_mask & genuine] == 1).mean()
low_value_fpr = (y_pred[low_value_mask & genuine] == 1).mean()
fpr_gap = abs(high_value_fpr - low_value_fpr)

print(f"Incident check: false alarms by transaction amount")
print(f"  High-value transaction FPR: {high_value_fpr:.4f}")
print(f"  Low-value transaction FPR: {low_value_fpr:.4f}")
print(f"  FPR gap: {fpr_gap:.4f} ({'ALERT' if fpr_gap > 0.05 else 'OK'})")

if fpr_gap > 0.05:
    print(f"\nIncident response (an example plan):")
    print(f"  1. ALERT: the FPR gap of {fpr_gap:.4f} is above 0.05")
    print(f"  2. AUDIT: the last bias audit no longer describes this system,")
    print(f"     so its model card and fairness check are out of date")
    print(f"  3. ROOT CAUSE: the new amount rule, not the model")
    model_only = incident_model.predict(X_test)
    print(
        f"     Without the rule: high-value FPR="
        f"{model_only[high_value_mask & genuine].mean():.4f}, "
        f"low-value FPR={model_only[low_value_mask & genuine].mean():.4f}"
    )
    print(f"  4. REMEDIATION:")
    print(f"     a. Remove the rule")
    print(f"     b. Repeat the bias audit and update the model card")
    print(f"     c. Require a bias audit before any new rule goes live")
    print(f"  5. ACCOUNTABILITY: the ML Operations Lead approves the fix;")
    print(f"     the event is written to the GovernanceEvent table below")

    # Log the incident
    async def log_incident():
        await db.express.create(
            "GovernanceEvent",
            {
                "event_type": "POLICY_VIOLATION",
                "model_id": "fraud_detector_v1",
                "actor": "bias_check",
                "details": json.dumps(
                    {
                        "type": "bias_alert",
                        "high_value_fpr": float(high_value_fpr),
                        "low_value_fpr": float(low_value_fpr),
                        "fpr_gap": float(fpr_gap),
                        "remediation": "remove_amount_rule",
                    }
                ),
                "timestamp": datetime.now().isoformat(),
            },
        )
        print(f"\n  Incident logged to GovernanceEvent registry.")

    asyncio.run(log_incident())

# Clean up DataFlow
asyncio.run(dataflow.close_async())

# Remove temporary database
Path(_db_path).unlink(missing_ok=True)

print("\n--- Exercise 7 complete: enterprise ML governance at scale ---")
