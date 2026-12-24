# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT04 — Exercise 8: M4 Capstone — Put a Model into Service
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Train a small credit model, register it, serve predictions with
#   InferenceServer, and offer them through Nexus as a web API and as a tool
#   for AI agents. The model's signature checks the inputs.
#
# TASKS:
#   1. Train a small model with TrainingPipeline, which also registers it
#   2. Configure InferenceServer
#   3. Test inference through InferenceServer
#   4. Register a prediction handler with Nexus
#   5. Test the handler
#   6. Access control discussion (primes PACT in M6)
#
# WHY NOT THE CNN FROM EXERCISE 7? InferenceServer in this version of kailash-ml
#   takes one row of numbers at a time. The CNN needs a whole image, so it would
#   need its own server. Here we serve a model that fits.
# ════════════════════════════════════════════════════════════════════════
"""
# (There is no "from __future__ import annotations" in this file, because Nexus
#  reads the real types, such as float, from the handler function in Task 4.)
import asyncio

import numpy as np
import polars as pl
from kailash.db.connection import ConnectionManager
from kailash_ml.engines.inference_server import InferenceServer
from kailash_ml.engines.model_registry import ModelRegistry
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec, TrainingPipeline
from kailash_ml.types import FeatureField, FeatureSchema
from nexus import Nexus

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()


# ── Data Loading ──────────────────────────────────────────────────────

loader = ASCENTDataLoader()
credit = loader.load("ascent03", "sg_credit_scoring.parquet")

MODEL_NAME = "credit_default_small"
FEATURES = [
    "age",
    "credit_utilization",
    "payment_history_score",
    "debt_to_income",
    "num_late_payments",
]

# The five inputs as decimal numbers, and the column to predict
model_data = credit.select(pl.col(FEATURES).cast(pl.Float64), "default")
print(f"=== Credit Data ===")
print(f"Rows: {model_data.height:,}, inputs: {len(FEATURES)}")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Train a small model and register it
# ══════════════════════════════════════════════════════════════════════

# TrainingPipeline keeps 20% of the rows for testing, trains the model on the rest,
# scores it on the test rows, and saves it in the ModelRegistry.
async def train_and_register():
    conn = ConnectionManager("sqlite:///ascent04_deployment.db")
    await conn.initialize()

    # TODO: Build ModelRegistry on the connection
    registry = ____
    pipeline = TrainingPipeline(feature_store=None, registry=registry)

    # The schema says which inputs the model needs. It becomes part of the model's
    # signature, and InferenceServer uses that to reject requests with missing inputs.
    # TODO: Build a FeatureSchema with name="credit_input", features=[one
    #   FeatureField(name=f, dtype="float64") for each f in FEATURES], and
    #   entity_id_column="customer_id"
    schema = ____

    # TODO: Train with pipeline.train, giving data=model_data, schema=schema,
    #   model_spec=ModelSpec(model_class="lightgbm.LGBMClassifier", framework="lightgbm",
    #     hyperparameters={"n_estimators": 100, "random_state": 42, "verbose": -1}),
    #   eval_spec=EvalSpec(metrics=["auc"], split_strategy="holdout", test_size=0.2),
    #   and experiment_name=MODEL_NAME. It is async, so start with await
    training = ____
    test_auc = training.metrics["auc"]
    model_version = training.model_version
    print(f"AUC-ROC on test data: {test_auc:.4f}")

    print(f"\n=== Model Registered ===")
    print(f"Name: {model_version.name}")
    print(f"Version: {model_version.version}")
    print(f"Stage: {model_version.stage}")
    # The registry also tries to convert the model to ONNX, the format from Exercise 7
    print(f"ONNX status: {model_version.onnx_status}")

    # Promote to production
    # TODO: await registry.promote_model with name=MODEL_NAME,
    #   version=model_version.version, target_stage="production",
    #   and reason="..." saying in your own words why it is ready
    model_version = ____
    print(f"Promoted to: {model_version.stage}")

    return conn, registry


conn, registry = asyncio.run(train_and_register())


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Configure InferenceServer
# ══════════════════════════════════════════════════════════════════════


async def setup_inference():
    # TODO: Build InferenceServer(registry, cache_size=5)
    server = ____

    # Load the model now, so the first request does not have to wait for it
    # TODO: await server.warm_cache with a list holding MODEL_NAME
    ____

    # Check model info
    info = await server.get_model_info(MODEL_NAME)
    print(f"\n=== InferenceServer ===")
    print(f"Model: {info['name']}, stage: {info['stage']}")
    print(f"Inputs: {[f['name'] for f in info['signature']['input_schema']['features']]}")

    return server


server = asyncio.run(setup_inference())


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Test inference
# ══════════════════════════════════════════════════════════════════════

# Eleven customers as dicts such as {"age": 41.0, ...}, the form of a request
test_rows = model_data.select(FEATURES).sample(n=11, seed=1).to_dicts()


async def test_inference():
    # Single prediction
    # TODO: await server.predict with model_name=MODEL_NAME, features=test_rows[0]
    result = ____

    print(f"\n=== Single Prediction ===")
    print(f"Input: {test_rows[0]}")
    print(f"Prediction: {result.prediction} (1 = default, 0 = no default)")
    print(f"Probabilities [no default, default]: {result.probabilities}")
    print(f"Model: {result.model_name} v{result.model_version}")
    print(f"Inference time: {result.inference_time_ms:.2f}ms")
    print(f"Inference path: {result.inference_path}")

    # Batch prediction
    # TODO: await server.predict_batch with model_name=MODEL_NAME, records=test_rows[1:]
    batch_results = ____

    print(f"\n=== Batch Prediction ({len(batch_results)} samples) ===")
    avg_time = np.mean([r.inference_time_ms for r in batch_results])
    print(f"Average inference time: {avg_time:.2f}ms")

    # The signature protects the model: a request with a missing input is refused
    try:
        await server.predict(model_name=MODEL_NAME, features={"age": 41.0})
    except ValueError as exc:
        print(f"\nRequest with missing inputs refused: {exc}")

    return result, batch_results


single_result, batch_results = asyncio.run(test_inference())


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Register a prediction handler with Nexus
# ══════════════════════════════════════════════════════════════════════
# A handler is an ordinary function that Nexus offers to the outside world.
# You register it once, and Nexus makes it available in several ways.

# TODO: Create a Nexus app (no arguments)
app = ____


@app.handler("predict_credit_default", description="Predict credit default risk")
async def predict_credit_default(
    age: float,
    credit_utilization: float,
    payment_history_score: float,
    debt_to_income: float,
    num_late_payments: float,
) -> dict:
    features = {
        "age": age,
        "credit_utilization": credit_utilization,
        "payment_history_score": payment_history_score,
        "debt_to_income": debt_to_income,
        "num_late_payments": num_late_payments,
    }
    # TODO: Ask the server for a prediction, as in Task 3, with features=features
    result = ____
    return {"prediction": result.prediction, "probabilities": result.probabilities}


print(f"\n=== Nexus ===")
print("When app.start() runs, the handler can be reached as:")
print("  - Web API:  POST /workflows/predict_credit_default/execute")
print("  - CLI:      python -m nexus.cli run predict_credit_default --param age=35 ...")
print("  - AI agents: not through Nexus in this version (Module 5 shows MCPServer)")
print("(We do not start the server here, because it would keep running.)")

# A session keeps track of one user's conversation across these channels
# TODO: Create a session with app.create_session()
session = ____
print(f"\nNexus session created: {session}")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Test the handler
# ══════════════════════════════════════════════════════════════════════


async def test_handler():
    """Call the same function that Nexus calls when a request comes in."""
    # TODO: Call your handler. ** hands over the dict as separate named inputs
    answer = ____  # Hint: await predict_credit_default(**test_rows[0])

    print(f"\n=== Handler Test ===")
    print(f"Answer: {answer}")
    print(f"Same as Task 3: {answer['prediction'] == single_result.prediction}")

    # Look up the scores stored with the model
    # TODO: await server.get_metrics for MODEL_NAME
    metrics = ____
    print(f"\nStored model metrics: {metrics}")

    return answer


handler_answer = asyncio.run(test_handler())


# ══════════════════════════════════════════════════════════════════════
# TASK 6: Access control discussion (primes PACT in M6)
# ══════════════════════════════════════════════════════════════════════

print(
    f"""
=== Access Control: Who Can Access This API? ===

Current state: NO access control. Anyone who can reach the server
can call predict(). For a model used in credit decisions, this is dangerous.

Questions to consider:
1. Who should be able to request predictions? (loan officers? marketing? the customer?)
2. How sensitive is a customer's credit data? (likely: Restricted)
3. Should predictions be logged for audit? (yes — regulatory requirement)
4. What happens if the model is wrong? (liability, appeal mechanism)

In Module 6, you'll wrap this with PACT GovernanceEngine:
  - PactGovernedAgent: agents receive frozen GovernanceContext
  - Operating envelopes: cost budgets, tool restrictions, data access
  - D/T/R addressing: Department/Team/Role-based access control
  - AuditChain: tamper-evident logging of every prediction

This is NOT a compliance checkbox. This is competitive advantage:
companies that can PROVE their AI is governed win regulated markets.
"""
)

# Clean up
asyncio.run(conn.close())

print("✓ Exercise 8 complete — InferenceServer + Nexus deployment")
print(
    "  Module 4 complete: 8 exercises covering unsupervised ML, NLP, DL, and deployment"
)
