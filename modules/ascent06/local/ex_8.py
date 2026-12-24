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
    # TODO: Implement setup_model.
    # 1. conn = ConnectionManager("sqlite:///:memory:"), then await conn.initialize().
    # 2. registry = ModelRegistry(conn).
    # 3. Make 1,000 rows of synthetic data with rng = np.random.default_rng(42), in
    #    this order:
    #      annual_income = rng.normal(70000, 25000, 1000).clip(20000, 200000)
    #      total_debt = rng.normal(20000, 15000, 1000).clip(0, 100000)
    #      credit_util = rng.beta(2, 5, 1000)
    #      late_payments = rng.poisson(1, 1000).clip(0, 10)
    #      account_age = rng.integers(6, 120, 1000)
    #    Chance of default = sigmoid(3 * total_debt / annual_income
    #      + 0.5 * late_payments - credit_util - 1.5).
    #    default = 1 where rng.random(1000) is below that chance, else 0.
    # 4. Hold out 20% (train_test_split, stratify=default, random_state=42). Train
    #    GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42),
    #    and compute auc_pr = average_precision_score on the held-out rows.
    # 5. Pickle the model. signature = ModelSignature(input_schema=FeatureSchema(
    #    name=..., features=[FeatureField(name=..., dtype=...)], for annual_income,
    #    total_debt, credit_utilisation ("float64"), late_payments_12m and
    #    account_age_months ("int64"), entity_id_column="application_id"),
    #    output_columns=["default"], output_dtypes=["int64"],
    #    model_type="classifier").
    # 6. model_version = await registry.register_model(
    #    name="credit_default_production", artifact=<pickled bytes>,
    #    metrics=[MetricSpec(name="auc_pr", value=float(auc_pr))],
    #    signature=signature). Then await registry.promote_model(name=...,
    #    version=model_version.version, target_stage="production", reason="...").
    # 7. Print name and version, artifact size, and auc_pr.
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____

    return conn, registry, signature


conn, registry, signature = asyncio.run(setup_model())


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Deploy via InferenceServer
# ══════════════════════════════════════════════════════════════════════


async def setup_inference():
    # TODO: Implement setup_inference.
    # 1. server = InferenceServer(registry, cache_size=5).
    # 2. await server.warm_cache(["credit_default_production"]).
    # 3. info = await server.get_model_info("credit_default_production") (a dict).
    #    Print its "name", its newest version (info["versions"][0]) and its "stage".
    # 4. result = await server.predict(model_name=..., features={...}), a sample application (annual_income=85000,
    #    total_debt=25000, credit_utilisation=0.45, late_payments_12m=1,
    #    account_age_months=36, application_id="test_001").
    # 5. Print result.prediction (1 = default expected, 0 = not),
    #    result.inference_time_ms and result.inference_path.
    ____
    ____
    ____
    ____
    ____

    return server


server = asyncio.run(setup_inference())


# ══════════════════════════════════════════════════════════════════════
# TASK 3: PACT governance
# ══════════════════════════════════════════════════════════════════════

# TODO: org_yaml is the text for "ASCENT Bank" with 1 department (lending),
# 1 team (auto_underwriting), 1 role (credit_agent, heads: lending, agent: true),
# clearance: confidential[credit_applications, model_predictions].
# Then follow the steps of Exercise 6, with these names:
#   org_file: the temporary YAML file (Path(tempfile.mktemp(suffix=".yaml")))
#   gov_engine: GovernanceEngine(..., store_backend="sqlite",
#     store_url=str(audit_db)). The sqlite store keeps an audit trail. By
#     default an engine keeps none.
#   agent_addr: the address of credit_agent, which gets a CONFIDENTIAL clearance
#     and an envelope that allows predict_default and query_application
#   gov_context: gov_engine.get_context(agent_addr)
audit_db = Path(tempfile.mkdtemp()) / "audit.db"
org_yaml = ____
org_file = ____
____
____
____
gov_engine = ____
____
agent_addr = ____
____
____
____
____
____
____
gov_context = ____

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
    # TODO: verdict = gov_engine.verify_action(agent_addr, "predict_default").
    # If verdict.level is not "auto_approved", return {"allowed": False,
    # "reason": verdict.reason} without calling the model.
    # Otherwise result = await server.predict(...) with the sample values from
    # Task 2 and this application_id. Return a dict with the keys allowed (True),
    # reason, prediction, model (result.model_name and result.model_version) and
    # milliseconds (result.inference_time_ms).
    ____
    ____
    ____


# TODO: app = Nexus(), then app.register_handler("score_application",
# score_application, description="..."). After app.start(), you could call this
# function through the API and the command line. We do not start the server.
# Nexus 2.0.1 does not offer it to AI agents over MCP, although its log prints
# "MCP Tool". For agents, use the MCPServer from Module 5.
____
____


# ══════════════════════════════════════════════════════════════════════
# TASK 5: End-to-end governed prediction
# ══════════════════════════════════════════════════════════════════════


async def end_to_end():
    """Full stack: Application → Governance Check → Model → Decision."""
    # TODO: Implement end_to_end.
    # 1. Define a sample credit application string (income=85k, debt=25k,
    #    util=45%, late_payments=1, account_age=36m, purpose=home renovation).
    # 2. Print the "CAPSTONE: END-TO-END GOVERNED CREDIT DECISION" banner.
    # 3. answer = await score_application("CAP-2026-001"). If it was not allowed,
    #    print the reason and return. Otherwise print the prediction and the time.
    # 4. Show a refusal: verify_action(agent_addr, "approve_loan") is outside the
    #    envelope, so its level is "blocked".
    # 5. Print the audit details: application ID, model name and version, agent
    #    address, allowed actions, clearance level. Then audit_ok, audit_problem =
    #    gov_engine.verify_audit_integrity(): print VALID or the problem, and
    #    count_audit_entries(audit_db). With 0 entries, VALID means nothing.
    # 6. Print which platform parts this exercise used: ModelRegistry,
    #    InferenceServer, PACT and Nexus.
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____


asyncio.run(end_to_end())

# Clean up
asyncio.run(conn.close())

print("✓ Exercise 8 (CAPSTONE) complete — a governed prediction service")
print("  Module 6 complete: alignment, governance, RL, and governed deployment")
print("  Module 6 capstone complete")
