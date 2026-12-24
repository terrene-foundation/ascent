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
    conn = ConnectionManager("sqlite:///ascent05_nexus_demo.db")
    await conn.initialize()

    registry = ModelRegistry(conn)

    pipeline = TrainingPipeline(feature_store=None, registry=registry)

    # The schema says which inputs the model needs
    schema = FeatureSchema(
        name="credit_input",
        features=[FeatureField(name=f, dtype="float64") for f in FEATURES],
        entity_id_column="application_id",
    )

    # As in Module 4 Exercise 8: train, score on 20% test rows, and register
    training = await pipeline.train(
        data=model_data,
        schema=schema,
        model_spec=ModelSpec(
            model_class="lightgbm.LGBMClassifier",
            hyperparameters={"n_estimators": 100, "random_state": 42, "verbose": -1},
            framework="lightgbm",
        ),
        eval_spec=EvalSpec(metrics=["auc"], split_strategy="holdout", test_size=0.2),
        experiment_name=MODEL_NAME,
    )
    model_version = training.model_version

    await registry.promote_model(
        name=MODEL_NAME,
        version=model_version.version,
        target_stage="production",
        reason="Exercise 8 deployment",
    )

    # cache_size is the number of models the server keeps in memory
    server = InferenceServer(registry, cache_size=5)
    await server.warm_cache([MODEL_NAME])  # Load the model before the first request

    print(f"\n=== ML Stack ===")
    print(f"Model: {MODEL_NAME} v{model_version.version} (production)")
    print(f"AUC-ROC on test data: {training.metrics['auc']:.3f}")

    return conn, server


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
    app = Nexus()

    @app.endpoint(
        "/credit/predict",
        methods=["POST"],
        dependencies=[Depends(require_permission_dep("predict:credit"))],
    )
    async def predict_credit(payload: CreditApplication) -> dict:
        """Return the model's default probability for one application."""
        result = await server.predict(
            model_name=MODEL_NAME,
            features=payload.model_dump(),
        )
        return {
            "default_probability": float(result.probabilities[1]),
            "model_version": result.model_version,
        }

    print(f"\n=== Nexus App ===")
    print(f"Prediction endpoint registered: POST /credit/predict")

    return app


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
    rbac_roles = {
        "admin": ["*"],
        "analyst": ["read:*", "predict:*"],
        "external_api": ["predict:*"],
    }

    auth = NexusAuthPlugin(
        jwt=jwt_config,
        rbac=rbac_roles,
        rate_limit=RateLimitConfig(requests_per_minute=60, burst_size=10),
        audit=AuditConfig(
            backend="logging",
            log_level="INFO",
            log_request_body=False,  # Requests hold personal data, so do not log them
        ),
    )
    app.add_plugin(auth)

    print(f"\n=== Auth ===")
    print(f"Active checks: {auth.enabled_components}")
    for role, permissions in rbac_roles.items():
        print(f"  {role}: {permissions}")

    return app


# ══════════════════════════════════════════════════════════════════════
# TASK 4: An endpoint where an agent explains the score
# ══════════════════════════════════════════════════════════════════════
#
# The model gives the number. The agent only puts it into words: it must not
# decide about the loan, because its text can be wrong. A person decides.


def build_agent_endpoint(app: Nexus, server: InferenceServer) -> None:
    """Register POST /credit/explain, which adds an agent's explanation."""

    @app.endpoint(
        "/credit/explain",
        methods=["POST"],
        dependencies=[Depends(require_permission_dep("predict:credit"))],
    )
    async def explain_credit(payload: CreditApplication) -> dict:
        """Return the default probability and an explanation in plain language."""
        features = payload.model_dump()
        result = await server.predict(model_name=MODEL_NAME, features=features)
        probability = float(result.probabilities[1])

        # A Delegate remembers its conversation, so each request gets a new one.
        # Otherwise one applicant's data could appear in another's explanation.
        agent = Delegate(model=model_name_llm, budget_usd=0.10)
        prompt = (
            f"A credit model gave this application a default probability of "
            f"{probability:.1%}. The average is {credit['default'].mean():.1%}.\n"
            f"Application: {features}\n\n"
            f"Explain the score to a loan officer in at most four short sentences. "
            f"Do not decide about the loan. Say what the officer should check."
        )

        explanation = ""
        async for event in agent.run(prompt):
            # The caller should see an error, not an empty explanation
            if isinstance(event, (ErrorEvent, BudgetExhausted)):
                raise HTTPException(
                    status_code=502, detail="The explanation is not available"
                )
            if isinstance(event, TextDelta):
                explanation += event.text

        return {
            "default_probability": probability,
            "model_version": result.model_version,
            "explanation": explanation,
        }

    print(f"\n=== Agent Endpoint ===")
    print(f"  POST /credit/explain — model score + agent explanation")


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
    monitor = DriftMonitor(
        conn,
        psi_threshold=0.1,  # PSI above 0.1 is reported as drift
        ks_threshold=0.01,  # So is a KS p-value below 0.01
    )
    await monitor.set_reference_data(MODEL_NAME, reference_data, FEATURES)

    print(f"\n=== DriftMonitor ===")
    for label, batch in [("Normal", normal_batch), ("Shifted", shifted_batch)]:
        report = await monitor.check_drift(MODEL_NAME, batch)
        print(f"\n{label} batch: severity {report.overall_severity}")
        for result in report.feature_results:
            flag = " <- ALERT" if result.drift_detected else ""
            print(f"  {result.feature_name}: PSI={result.psi:.4f}{flag}")

    # In a real system the newest requests would be checked here
    @app.endpoint(
        "/monitor/drift",
        methods=["GET"],
        dependencies=[Depends(require_permission_dep("read:drift"))],
    )
    async def monitor_drift() -> dict:
        """Compare the latest batch with the reference data."""
        report = await monitor.check_drift(MODEL_NAME, shifted_batch)
        return {
            "overall_severity": report.overall_severity,
            "drifted_features": report.drifted_features,
        }

    print(f"\nDrift endpoint registered: GET /monitor/drift")

    return monitor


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

    @app.handler("credit_model_info", description="Which credit model is in use")
    async def credit_model_info(show_inputs: bool = True) -> dict:
        # Nexus refuses a handler that has no parameter
        return {"model": MODEL_NAME, "inputs": FEATURES if show_inputs else []}

    # The web API opens the session and leaves a note in it
    session_id = app.create_session(channel="api")
    app.sync_session(session_id, "api")["data"]["model"] = MODEL_NAME

    # Add the name "cli" to the session. Your code does this: nexus.cli does not read it
    session = app.sync_session(session_id, "cli")

    print(f"\n=== A Handler and a Session ===")
    print(f"  Web API:      POST /workflows/credit_model_info/execute")
    print(f"  Command line: refused here (401), because nexus.cli cannot send a token")
    print(f"Session shared by {session['channels']}: {session['data']}")


# ══════════════════════════════════════════════════════════════════════
# TASK 7: Assemble the app and test it
# ══════════════════════════════════════════════════════════════════════


async def assemble() -> Nexus:
    """Put the pieces from Tasks 2 to 6 together."""
    app = build_nexus_app(inference_server)
    app = configure_auth(app)
    build_agent_endpoint(app, inference_server)
    await setup_drift_monitoring(app)
    add_model_info(app)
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

answer = client.post("/credit/predict", json=application)
print(f"No token:                       {answer.status_code}")

answer = client.post(
    "/credit/predict", json=application, headers=headers_for("external_api")
)
print(f"external_api, /credit/predict:  {answer.status_code} {answer.json()}")

answer = client.get("/monitor/drift", headers=headers_for("external_api"))
print(f"external_api, /monitor/drift:   {answer.status_code}")

answer = client.get("/monitor/drift", headers=headers_for("analyst"))
print(f"analyst, /monitor/drift:        {answer.status_code} {answer.json()}")

answer = client.post(
    "/credit/explain", json=application, headers=headers_for("analyst")
)
print(f"analyst, /credit/explain:       {answer.status_code}")
print(answer.json().get("explanation"))

answer = client.post(
    "/credit/predict", json=incomplete, headers=headers_for("analyst")
)
print(f"analyst, age is missing:        {answer.status_code}")

# This address has no permission check of its own, so every valid token opens it
answer = client.post(
    "/workflows/credit_model_info/execute",
    json={"inputs": {}},
    headers=headers_for("analyst"),
)
print(f"analyst, credit_model_info:     {answer.status_code} {answer.json()['outputs']}")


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
