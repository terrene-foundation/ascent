# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT05 — Exercise 8: Production Deployment with Nexus
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Offer a credit model and an agent that explains its scores as a
#   web API with Nexus. Protect the API with tokens, roles and a request limit,
#   and watch the incoming data for drift.
#
# TASKS:
#   1. Train and register a model, and serve it with InferenceServer
#   2. Create a Nexus app with a prediction endpoint
#   3. Add tokens (JWT), roles (RBAC), a rate limit and an audit log
#   4. Add an endpoint where an agent explains the score
#   5. Add an endpoint that checks for drift with DriftMonitor
#   6. Register the model's facts as a Nexus handler, and open a session
#   7. Test the API: who gets in, and what comes back
# ════════════════════════════════════════════════════════════════════════
"""
# NOTE: Do NOT use `from __future__ import annotations` with Nexus. It turns type
# hints into text, and Nexus needs the real types to read a request.

import asyncio
import os
import secrets

import polars as pl
# Reason for using FastAPI directly: Nexus is built on it and has no Depends of its own.
from fastapi import Depends, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel

from kailash.db.connection import ConnectionManager
from kailash.trust.auth.jwt import JWTValidator
from kailash_ml.engines.drift_monitor import DriftMonitor
from kailash_ml.engines.inference_server import InferenceServer
from kailash_ml.engines.model_registry import ModelRegistry
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec, TrainingPipeline
from kailash_ml.types import FeatureField, FeatureSchema

from kaizen_agents import Delegate
from kaizen_agents.delegate import BudgetExhausted, ErrorEvent, TextDelta

from nexus import Nexus
from nexus.auth import AuditConfig, JWTConfig, RateLimitConfig
from nexus.auth.plugin import NexusAuthPlugin
from nexus.auth.rbac import require_permission_dep

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()

model_name_llm = os.environ.get(
    "DEFAULT_LLM_MODEL", os.environ.get("OPENAI_PROD_MODEL")
)
if not model_name_llm or not os.environ.get("OPENAI_API_KEY"):
    print("Set OPENAI_API_KEY and DEFAULT_LLM_MODEL in .env to run this exercise")
    raise SystemExit(0)

# The secret signs the tokens, so anyone who knows it can make a valid token. Never
# write it in the code. Without NEXUS_JWT_SECRET we make a new random one for this run.
jwt_secret = os.environ.get("NEXUS_JWT_SECRET") or secrets.token_urlsafe(32)


# ── Data Loading ──────────────────────────────────────────────────────

loader = ASCENTDataLoader()
credit = loader.load("ascent03", "sg_credit_scoring.parquet")

MODEL_NAME = "credit_default_v2"
FEATURES = [
    "age",
    "credit_utilization",
    "payment_history_score",
    "debt_to_income",
    "num_late_payments",
]


class CreditApplication(BaseModel):
    """The JSON a caller must send: the five FEATURES, each a number.

    When a field is missing or is not a number, the caller gets status 422 and a
    message that names the field. Your function does not run.
    """

    age: float
    credit_utilization: float
    payment_history_score: float
    debt_to_income: float
    num_late_payments: float


# Data for drift monitoring: what the model knows, a normal batch, and a batch in
# which we raise credit_utilization by 0.15 to imitate a change in the customers.
reference_data = credit.sample(n=5000, seed=0)
normal_batch = credit.sample(n=1000, seed=42)
shifted_batch = normal_batch.with_columns(
    (pl.col("credit_utilization") + 0.15).clip(0, 1)
)

# The five inputs as decimal numbers, and the column to predict
model_data = credit.select(pl.col(FEATURES).cast(pl.Float64), "default")

print(f"=== Production Deployment Exercise ===")
print(f"Reference data: {reference_data.shape}")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Set up ML model (ModelRegistry + InferenceServer)
# ══════════════════════════════════════════════════════════════════════


async def setup_ml_stack():
    """Train and register the model, and return an InferenceServer that has loaded it."""
    # TODO: Implement setup_ml_stack():
    #   1. ConnectionManager("sqlite:///ascent05_nexus_demo.db") → await conn.initialize() → ModelRegistry(conn)
    #   2. Create TrainingPipeline(feature_store=None, registry=registry)
    #   3. As in Module 4 Exercise 8: training = await pipeline.train(data=model_data,
    #      schema=FeatureSchema(name="credit_input", entity_id_column="application_id",
    #        features=[one FeatureField(name=..., dtype="float64") for each name in FEATURES]),
    #      model_spec=ModelSpec(model_class="lightgbm.LGBMClassifier", framework="lightgbm",
    #        hyperparameters={"n_estimators": 100, "random_state": 42, "verbose": -1}),
    #      eval_spec=EvalSpec(metrics=["auc"], split_strategy="holdout", test_size=0.2),
    #      experiment_name=MODEL_NAME)
    #   4. await registry.promote_model(name=MODEL_NAME, version=training.model_version.version,
    #      target_stage="production", reason="Exercise 8 deployment")
    #   5. Create InferenceServer(registry, cache_size=5); await server.warm_cache([MODEL_NAME])
    #      loads the model before the first request
    #   6. Print the model name, the version and training.metrics["auc"]; return (conn, server)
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


conn, inference_server = asyncio.run(setup_ml_stack())


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Create Nexus app and register the prediction endpoint
# ══════════════════════════════════════════════════════════════════════
#
# @app.endpoint(path, methods=[...]) turns a function into a web address.
# A parameter "payload: CreditApplication" receives the JSON that the caller sends,
# already checked. payload.model_dump() turns it into a dictionary.
#
# dependencies=[Depends(require_permission_dep("predict:credit"))] checks the
# caller before your function runs. The caller's role must hold the permission
# predict:credit. Task 3 defines the roles. Without this line, every caller with
# a valid token could use the endpoint, whatever their role.


def build_nexus_app(server: InferenceServer) -> Nexus:
    # TODO: Implement build_nexus_app():
    #   1. Create Nexus()
    #   2. Register an async function predict_credit(payload: CreditApplication) -> dict with
    #      @app.endpoint("/credit/predict", methods=["POST"], dependencies=[...as above...])
    #   3. In it, await server.predict(model_name=MODEL_NAME, features=payload.model_dump())
    #   4. Return {"default_probability": ..., "model_version": result.model_version}.
    #      result.probabilities holds [no default, default], so use float(result.probabilities[1]).
    #   5. Print confirmation; return app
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


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Tokens, roles, rate limit and audit log
# ══════════════════════════════════════════════════════════════════════
#
# NexusAuthPlugin adds four checks to the web API:
#   JWT        — a signed token says who the caller is and which role they have.
#                A request without a valid token gets status 401.
#   RBAC       — role-based access control: each role has a list of permissions.
#                "predict:*" covers every permission that starts with "predict:".
#                A request without the endpoint's permission gets status 403.
#   Rate limit — a caller who sends too many requests in a minute gets status 429.
#   Audit      — every request is written to the log.
#
# Roles for this deployment:
#   admin        -> everything
#   analyst      -> predictions, and read the drift report
#   external_api -> predictions only (for other companies' systems)

jwt_config = JWTConfig(
    secret=jwt_secret,  # At least 32 characters for HS256
    algorithm="HS256",
    exempt_paths=["/health", "/docs", "/openapi.json"],  # No token needed here
)


def configure_auth(app: Nexus) -> Nexus:
    # TODO: Implement configure_auth():
    #   1. Define rbac_roles dict: admin→["*"], analyst→["read:*","predict:*"], external_api→["predict:*"]
    #   2. Create NexusAuthPlugin(jwt=jwt_config, rbac=rbac_roles,
    #        rate_limit=RateLimitConfig(requests_per_minute=60, burst_size=10),
    #        audit=AuditConfig(backend="logging", log_level="INFO", log_request_body=False))
    #      Requests hold personal data, so the audit log must not contain their bodies.
    #   3. app.add_plugin(auth)
    #   4. Print auth.enabled_components and each role's permissions; return app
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


# ══════════════════════════════════════════════════════════════════════
# TASK 4: An endpoint where an agent explains the score
# ══════════════════════════════════════════════════════════════════════
#
# The model gives the number. The agent only puts it into words: it must not
# decide about the loan, because its text can be wrong. A person decides.


def build_agent_endpoint(app: Nexus, server: InferenceServer) -> None:
    """Register POST /credit/explain, which adds an agent's explanation."""

    # TODO: Implement build_agent_endpoint():
    #   1. Register an async function explain_credit(payload: CreditApplication) -> dict with
    #      @app.endpoint("/credit/explain", methods=["POST"], dependencies=[...as in Task 2...])
    #   2. In it, features = payload.model_dump(), and await server.predict(...) as in Task 2
    #   3. Create Delegate(model=model_name_llm, budget_usd=0.10) INSIDE the function. A Delegate
    #      remembers its conversation, so a shared one could mix up two applicants' data.
    #   4. Build a prompt with the probability and the features. Ask for a short explanation for
    #      a loan officer, and tell the agent not to decide about the loan.
    #   5. Stream agent.run(prompt). When the event is an ErrorEvent or BudgetExhausted, raise
    #      HTTPException(status_code=502, detail="The explanation is not available"), so that
    #      the caller sees an error and not an empty text. Add event.text when
    #      isinstance(event, TextDelta)
    #   6. Return a dict with default_probability, model_version, explanation
    #   7. After the function, print a confirmation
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
    ____
    ____


# ══════════════════════════════════════════════════════════════════════
# TASK 5: DriftMonitor integration
# ══════════════════════════════════════════════════════════════════════
#
# DriftMonitor compares new data with the reference data, feature by feature.
# PSI (Population Stability Index) measures how far a distribution has moved:
# above 0.1 is moderate drift, and above 0.25 DriftMonitor calls it severe.
# It also runs a KS test, which asks whether two samples could come from the
# same distribution. A small p-value means probably not.


async def setup_drift_monitoring(app: Nexus) -> DriftMonitor:
    """Check two batches for drift, and register GET /monitor/drift."""
    # TODO: Implement setup_drift_monitoring():
    #   1. Create DriftMonitor(conn, psi_threshold=0.1, ks_threshold=0.01)
    #   2. await monitor.set_reference_data(MODEL_NAME, reference_data, FEATURES)
    #   3. For normal_batch and for shifted_batch: await monitor.check_drift(MODEL_NAME, batch).
    #      Print report.overall_severity. Then, for each result in report.feature_results, print
    #      result.feature_name and result.psi, with an ALERT mark when result.drift_detected.
    #   4. Register an async function monitor_drift() -> dict with
    #      @app.endpoint("/monitor/drift", methods=["GET"],
    #      dependencies=[Depends(require_permission_dep("read:drift"))]).
    #      It checks shifted_batch again and returns {"overall_severity": ...,
    #      "drifted_features": report.drifted_features}.
    #   5. Print a confirmation; return monitor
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
    ____


# ══════════════════════════════════════════════════════════════════════
# TASK 6: A Nexus handler, and a session
# ══════════════════════════════════════════════════════════════════════
#
# @app.endpoint belongs to the web API only. @app.handler(name, description=...), which
# you met in Exercise 8 of Module 4, also offers a function on the command line, but
# only in an app without token checks: the nexus.cli program cannot send a token. This
# handler returns facts about the model and no customer data.
#
# When you register it, the log also prints "MCP Tool: workflow_credit_model_info". In
# this version of Nexus that is not true: AI agents cannot reach it. To offer a tool to
# agents, use MCPServer, as in Exercise 5.
#
# A session is a place for shared notes: one id that every channel can use. Nexus keeps
# it in memory, so it is lost when the program stops. Nexus does not fill it by itself:
# your code decides what goes in.


def add_model_info(app: Nexus) -> None:
    """Register credit_model_info as a handler, and keep notes in a session."""
    # TODO: Implement add_model_info():
    #   1. Register an async function credit_model_info(show_inputs: bool = True) -> dict
    #      with @app.handler("credit_model_info", description="Which credit model is in use").
    #      Nexus refuses a handler that has no parameter. It returns {"model": MODEL_NAME,
    #      "inputs": ...}: FEATURES if show_inputs is true, else an empty list.
    #   2. session_id = app.create_session(channel="api")
    #   3. app.sync_session(session_id, "api") returns the session, a dictionary. Store
    #      MODEL_NAME in its "data" dictionary under the key "model".
    #   4. Call app.sync_session(session_id, "cli"): this adds the name "cli" to the same session.
    #      Print its "channels" and its "data".
    ____
    ____
    ____
    ____
    ____
    ____
    ____


# ══════════════════════════════════════════════════════════════════════
# TASK 7: Assemble the app and test it
# ══════════════════════════════════════════════════════════════════════


async def assemble() -> Nexus:
    """Put the pieces from Tasks 2 to 6 together."""
    # TODO: Build the app, add the auth plugin, the agent endpoint, the drift endpoint and the
    #   model's facts
    app = ____  # Hint: build_nexus_app(inference_server)
    ____  # Hint: app = configure_auth(app)
    ____  # Hint: build_agent_endpoint(app, inference_server)
    ____  # Hint: await setup_drift_monitoring(app)
    ____  # Hint: add_model_info(app)
    return app


app = asyncio.run(assemble())

# TestClient sends requests to the app inside this program, so no server has to run
client = TestClient(app.fastapi_app)
tokens = JWTValidator(jwt_config)
application = model_data.select(FEATURES).row(0, named=True)
incomplete = {name: value for name, value in application.items() if name != "age"}


def headers_for(role: str) -> dict:
    """Make a token for a test user with this role."""
    token = tokens.create_access_token(user_id=f"test-{role}", roles=[role])
    return {"Authorization": f"Bearer {token}"}


print(f"\n=== API Test ===")
print(f"Application: {application}")

# TODO: Send seven requests and store each reply as answer. Print answer.status_code for
#   each, and answer.json() for the ones that should succeed. Expected status codes are in brackets.
#   1. client.post("/credit/predict", json=application) without headers (401)
#   2. The same request with headers=headers_for("external_api") (200)
#   3. client.get("/monitor/drift", headers=headers_for("external_api")) (403)
#   4. The same request with headers=headers_for("analyst") (200)
#   5. client.post("/credit/explain", json=application, headers=headers_for("analyst")) (200)
#   6. client.post("/credit/predict", json=incomplete, headers=headers_for("analyst")) (422:
#      the age is missing)
#   7. client.post("/workflows/credit_model_info/execute", json={"inputs": {}},
#      headers=headers_for("analyst")) (200). This address has no permission check of its own,
#      so every valid token opens it. answer.json()["outputs"] holds what your handler returned.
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


# ══════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"   DEPLOYMENT ARCHITECTURE")
print(f"{'=' * 70}")
print(
    """
  Request --> audit log --> rate limit --> token (JWT) --> role (RBAC)
                                                              |
              POST /credit/predict  --- InferenceServer <-----+
              POST /credit/explain  --- InferenceServer + Delegate
              GET  /monitor/drift   --- DriftMonitor

  - To serve these endpoints to others, you would call app.start(). We do not do
    that here, because it keeps running until you stop it.
  - app.start() listens on every network interface of your computer, so other
    computers on the same network can reach it, not only your own. Use a firewall,
    or start it only on a network you trust.
  - Agents cannot call these functions through Nexus in this version. If you offer
    them a tool with MCPServer, plan who may reach it: the token checks here protect
    only this web API.
  - A model for real credit decisions also needs a person who decides, a way for
    customers to object, and a record of every decision. Module 6 covers this.
"""
)

# Clean up
asyncio.run(conn.close())

print("✓ Exercise 8 complete — protected credit API with an agent and drift checks")
