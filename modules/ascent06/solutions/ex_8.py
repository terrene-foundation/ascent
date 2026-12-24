# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT06 — Exercise 8: Capstone — Full Platform
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Deploy a governed ML system combining the full Kailash
#   platform: trained model (M3) → InferenceServer → PACT governance
#   → Nexus multi-channel deployment.
#
# This is the capstone exercise. It joins the ML, governance and deployment parts
# of the Kailash platform.
#
# TASKS:
#   1. Train and register a real model in ModelRegistry
#   2. Deploy via InferenceServer
#   3. Apply PACT governance (operating envelopes)
#   4. Register the governed prediction with Nexus (API + CLI)
#   5. End-to-end governed prediction through all layers
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import os
import pickle
import tempfile
import uuid
from pathlib import Path

from dotenv import load_dotenv
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from kailash.db.connection import ConnectionManager
from kailash_ml.engines.model_registry import ModelRegistry
from kailash_ml.engines.inference_server import InferenceServer
from kailash_ml.types import FeatureSchema, FeatureField, ModelSignature, MetricSpec

from kailash.trust import ConfidentialityLevel
from pact import GovernanceEngine, GovernanceContext, PactGovernedAgent
from pact import compile_org, load_org_yaml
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

from shared.kailash_helpers import setup_environment

setup_environment()


def count_audit_entries(db_path: Path) -> int:
    """Number of records in an audit file. 0 means that nothing was recorded."""
    return len(SqliteAuditLog(str(db_path)).get_all_entries())


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Train and register a real model in ModelRegistry
# ══════════════════════════════════════════════════════════════════════


async def setup_model():
    conn = ConnectionManager("sqlite:///:memory:")
    await conn.initialize()

    registry = ModelRegistry(conn)

    # Train a real sklearn model for credit default prediction
    rng = np.random.default_rng(42)
    n_samples = 1000

    # Synthetic credit data
    annual_income = rng.normal(70000, 25000, n_samples).clip(20000, 200000)
    total_debt = rng.normal(20000, 15000, n_samples).clip(0, 100000)
    credit_util = rng.beta(2, 5, n_samples)
    late_payments = rng.poisson(1, n_samples).clip(0, 10)
    account_age = rng.integers(6, 120, n_samples)

    # Target: default probability increases with debt ratio and late payments
    debt_ratio = total_debt / annual_income
    default_prob = 1 / (
        1 + np.exp(-(debt_ratio * 3 + late_payments * 0.5 - credit_util - 1.5))
    )
    default = (rng.random(n_samples) < default_prob).astype(int)

    X = np.column_stack(
        [annual_income, total_debt, credit_util, late_payments, account_age]
    )
    model = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, default, test_size=0.2, random_state=42, stratify=default
    )
    model.fit(X_train, y_train)
    # Area under the precision-recall curve, on rows the model has not seen
    auc_pr = average_precision_score(y_test, model.predict_proba(X_test)[:, 1])

    # Serialize model as pickle bytes
    model_bytes = pickle.dumps(model)

    signature = ModelSignature(
        input_schema=FeatureSchema(
            name="credit_input",
            features=[
                FeatureField(name="annual_income", dtype="float64"),
                FeatureField(name="total_debt", dtype="float64"),
                FeatureField(name="credit_utilisation", dtype="float64"),
                FeatureField(name="late_payments_12m", dtype="int64"),
                FeatureField(name="account_age_months", dtype="int64"),
            ],
            entity_id_column="application_id",
        ),
        output_columns=["default"],
        output_dtypes=["int64"],
        model_type="classifier",
    )

    model_version = await registry.register_model(
        name="credit_default_production",
        artifact=model_bytes,
        metrics=[MetricSpec(name="auc_pr", value=float(auc_pr))],
        signature=signature,
    )

    await registry.promote_model(
        name="credit_default_production",
        version=model_version.version,
        target_stage="production",
        reason="Capstone deployment",
    )

    print(f"=== Model Registered ===")
    print(f"Name: {model_version.name} v{model_version.version}")
    print(f"Stage: production")
    print(f"Artifact size: {len(model_bytes):,} bytes")
    print(f"Model type: GradientBoostingClassifier")
    print(f"AUC-PR on held-out data: {auc_pr:.3f} (guessing: {y_test.mean():.3f})")

    return conn, registry, signature


conn, registry, signature = asyncio.run(setup_model())


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Deploy via InferenceServer
# ══════════════════════════════════════════════════════════════════════


async def setup_inference():
    server = InferenceServer(registry, cache_size=5)
    await server.warm_cache(["credit_default_production"])

    print(f"\n=== InferenceServer ===")
    info = await server.get_model_info("credit_default_production")
    print(f"Model: {info['name']} v{info['versions'][0]}")  # newest version first
    print(f"Stage: {info.get('stage')}")

    # Test prediction
    result = await server.predict(
        model_name="credit_default_production",
        features={
            "annual_income": 85000,
            "total_debt": 25000,
            "credit_utilisation": 0.45,
            "late_payments_12m": 1,
            "account_age_months": 36,
            "application_id": "test_001",
        },
    )
    print(f"Test prediction: {result.prediction}")
    print(
        f"Inference time: {result.inference_time_ms:.1f}ms via {result.inference_path}"
    )

    return server


server = asyncio.run(setup_inference())


# ══════════════════════════════════════════════════════════════════════
# TASK 3: PACT governance
# ══════════════════════════════════════════════════════════════════════

org_yaml = """
org_id: ascent_bank
name: "ASCENT Bank"

departments:
  - id: lending
    name: "Lending"

teams:
  - id: auto_underwriting
    name: "Auto Underwriting"

roles:
  - id: credit_agent
    name: "Credit Underwriting Agent"
    heads: lending
    agent: true

clearances:
  - role: credit_agent
    level: confidential
    compartments: [credit_applications, model_predictions]
"""

org_file = Path(tempfile.mktemp(suffix=".yaml"))
org_file.write_text(org_yaml)

loaded = load_org_yaml(str(org_file))
# The sqlite store keeps an audit trail. By default an engine keeps none.
audit_db = Path(tempfile.mkdtemp()) / "audit.db"
gov_engine = GovernanceEngine(
    loaded.org_definition,
    store_backend="sqlite",
    store_url=str(audit_db),
)

# Find agent address
compiled = compile_org(loaded.org_definition)
agent_addr = None
for addr, node in compiled.nodes.items():
    if node.node_id == "credit_agent":
        agent_addr = addr
        break

# Grant clearance
for cs in loaded.clearances:
    if cs.role_id == "credit_agent" and agent_addr:
        clearance = RoleClearance(
            role_address=agent_addr,
            max_clearance=ConfidentialityLevel.CONFIDENTIAL,
            compartments=frozenset(cs.compartments),
            granted_by_role_address="system_init",
        )
        gov_engine.grant_clearance(agent_addr, clearance)

# Set operating envelope
envelope = RoleEnvelope(
    id=f"env-{uuid.uuid4().hex[:8]}",
    defining_role_address=agent_addr,
    target_role_address=agent_addr,
    envelope=ConstraintEnvelopeConfig(
        id="credit-agent-envelope",
        operational=OperationalConstraintConfig(
            allowed_actions=["predict_default", "query_application"],
        ),
        temporal=TemporalConstraintConfig(),
        data_access=DataAccessConstraintConfig(),
        communication=CommunicationConstraintConfig(),
    ),
)
gov_engine.set_role_envelope(envelope)

gov_context = gov_engine.get_context(agent_addr)

print(f"\n=== PACT Governance ===")
print(f"Agent address: {agent_addr}")
print(f"Clearance: {gov_context.effective_clearance_level}")
print(f"Compartments: {gov_context.compartments}")
print(f"Allowed actions: {gov_context.allowed_actions}")

org_file.unlink()


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Nexus multi-channel registration
# ══════════════════════════════════════════════════════════════════════


async def score_application(application_id: str) -> dict:
    """Ask PACT first, then score one application."""
    verdict = gov_engine.verify_action(agent_addr, "predict_default")
    if verdict.level != "auto_approved":
        return {"allowed": False, "reason": verdict.reason}
    result = await server.predict(
        model_name="credit_default_production",
        features={
            # A real service would look these up by application_id
            "annual_income": 85000,
            "total_debt": 25000,
            "credit_utilisation": 0.45,
            "late_payments_12m": 1,
            "account_age_months": 36,
            "application_id": application_id,
        },
    )
    return {
        "allowed": True,
        "reason": verdict.reason,
        "prediction": result.prediction,
        "model": f"{result.model_name} v{result.model_version}",
        "milliseconds": result.inference_time_ms,
    }


app = Nexus()
app.register_handler(
    "score_application", score_application, description="Score a credit application"
)

print(f"\n=== Nexus Multi-Channel ===")
print(f"Registered handler: score_application")
print(f"After app.start(), you can call the same function in two ways:")
print(f"  - API: POST /workflows/score_application/execute")
print(f"  - CLI: the command line")
print(f"Nexus 2.0.1 does not offer it to AI agents over MCP, although its log prints")
print(f"'MCP Tool'. For agents, use the MCPServer from Module 5.")
print(f"This exercise does not start the server. Task 5 calls the function directly.")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: End-to-end governed prediction
# ══════════════════════════════════════════════════════════════════════


async def end_to_end():
    """Full stack: Application → Governance Check → Model → Decision."""

    application = """
    Credit Application #CAP-2026-001:
    - Applicant: Working professional, age 35
    - Annual income: $85,000 SGD
    - Total debt: $25,000 (car loan + credit card)
    - Credit utilisation: 45%
    - Late payments (12m): 1
    - Account age: 36 months
    - Purpose: Home renovation loan, $50,000
    """

    print(f"\n{'=' * 70}")
    print(f"   CAPSTONE: END-TO-END GOVERNED CREDIT DECISION")
    print(f"{'=' * 70}")

    print(f"\n1. Application received")
    print(application)

    print(f"2. Governance check, then model prediction")
    answer = await score_application("CAP-2026-001")
    if not answer["allowed"]:
        print(f"   → Blocked: {answer['reason']}")
        return
    print(f"   → Allowed: {answer['reason']}")
    print(f"   → Prediction: {answer['prediction']} (1 = default expected, 0 = not)")
    print(f"   → Model time: {answer['milliseconds']:.1f}ms")

    print(f"\n3. An action outside the envelope is refused")
    refused = gov_engine.verify_action(agent_addr, "approve_loan")
    print(f"   → approve_loan: {refused.level}. A person decides on the loan.")

    print(f"\n4. Audit trail")
    print(f"   → Application: CAP-2026-001")
    print(f"   → Model: {answer['model']}")
    print(f"   → Agent: {agent_addr} (credit_agent)")
    print(f"   → Governance: actions={sorted(gov_context.allowed_actions)}")
    print(f"   → Clearance: {gov_context.effective_clearance_level}")
    audit_ok, audit_problem = gov_engine.verify_audit_integrity()
    print(f"   → Audit integrity: {'VALID' if audit_ok else audit_problem}")
    print(f"   → Audit entries: {count_audit_entries(audit_db)}")

    print(f"\n{'=' * 70}")
    print(f"   PLATFORM STACK")
    print(f"{'=' * 70}")
    print(
        """
    Used here:
      Nexus    — one function registered for API and CLI
      PACT     — envelope, clearance and audit trail
      ML       — ModelRegistry and InferenceServer
    Used in other exercises:
      Kaizen   — AI agents
      DataFlow — databases
      Core SDK — workflows
    """
    )


asyncio.run(end_to_end())

# Clean up
asyncio.run(conn.close())

print("✓ Exercise 8 (CAPSTONE) complete — a governed prediction service")
print("  Module 6 complete: alignment, governance, RL, and governed deployment")
print("  Module 6 capstone complete")
